#!/usr/bin/env python3
"""
Bit-exact OCP MXFP4 v1.0 specification implementation, closed-form optimal
block-32 E8M0/UE4M3 scale selection, and structured fast orthogonal transforms
(Block-32/64/128 FWHT + deterministic Rademacher sign flips, QuaRot global
Hadamard, and SmoothQuant channel scaling).
"""

import math
import torch

E2M1_POS_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
E2M1_MAX_NORM = 6.0
E8M0_BIAS = 127
BLOCK_SIZE = 32


def e2m1_quantize_rne_codes(y: torch.Tensor) -> torch.Tensor:
    """Bit-exact IEEE/OCP MXFP4 E2M1 round-to-nearest-even (RNE) with overflow clamping."""
    sign = (torch.signbit(y)).to(torch.uint8) << 3
    ay = torch.abs(y)
    code = (
        (ay > 0.25).to(torch.uint8)
        + (ay >= 0.75).to(torch.uint8)
        + (ay > 1.25).to(torch.uint8)
        + (ay >= 1.75).to(torch.uint8)
        + (ay > 2.50).to(torch.uint8)
        + (ay >= 3.50).to(torch.uint8)
        + (ay > 5.00).to(torch.uint8)
    )
    return sign | code


def e2m1_dequantize_codes(codes: torch.Tensor) -> torch.Tensor:
    lut = E2M1_POS_VALUES.to(codes.device)
    mag = lut[(codes & 0x07).long()]
    sign = torch.where((codes & 0x08) != 0, -1.0, 1.0)
    return sign * mag


def e2m1_quantize_rne(y: torch.Tensor) -> torch.Tensor:
    return e2m1_dequantize_codes(e2m1_quantize_rne_codes(y))


def e2m1_quantize_sr(y: torch.Tensor, generator: torch.Generator = None) -> torch.Tensor:
    """Unbiased stochastic rounding (SR) onto E2M1 grid for backward-pass gradient stability."""
    sign = torch.sign(y)
    ay = torch.abs(y).clamp(max=6.0)
    grid = E2M1_POS_VALUES.to(y.device)
    idx = (torch.searchsorted(grid, ay, right=True) - 1).clamp(0, 6)
    lo = grid[idx]
    hi = grid[idx + 1]
    prob_hi = (ay - lo) / (hi - lo)
    u = torch.rand(ay.shape, device=y.device, dtype=torch.float32, generator=generator)
    return sign * torch.where(u < prob_hi, hi, lo)


def pack_mxfp4_block32(x: torch.Tensor, scale_mode: str = "opt_clip"):
    orig_shape = x.shape
    assert orig_shape[-1] % BLOCK_SIZE == 0
    xb = x.float().reshape(-1, BLOCK_SIZE)
    ax = torch.abs(xb)
    amax = ax.max(dim=-1).values
    nonzero = amax > 0.0
    safe_amax = torch.where(nonzero, amax, torch.ones_like(amax))

    if scale_mode == "rtn_ocp":
        exp = torch.floor(torch.log2(safe_amax)).to(torch.int32) - 2
    elif scale_mode == "rtn_ceil":
        exp = torch.ceil(torch.log2(safe_amax / 6.0)).to(torch.int32)
    elif scale_mode in ("opt_clip", "opt_clip_fast"):
        e_plus = torch.ceil(torch.log2(safe_amax / 6.0)).to(torch.int32)
        s_plus = torch.ldexp(torch.ones_like(safe_amax), e_plus).unsqueeze(-1)
        u = ax / s_plus
        clip_loss = torch.where(
            u > 5.0, 6.0 * u - 27.0,
            torch.where(u > 3.5, 2.0 * u - 7.0, torch.zeros_like(u)),
        ).sum(dim=-1)
        if scale_mode == "opt_clip_fast":
            sub_gain = (u < 1.0).float().sum(dim=-1) * (1.0 / 64.0)
        else:
            in_sub = u < 1.0
            u_sub = torch.where(in_sub, u, torch.zeros_like(u))
            qp = torch.where(u_sub <= 0.25, 0.0, torch.where(u_sub < 0.75, 0.5, 1.0))
            qm = torch.round(u_sub * 4.0) * 0.25
            sub_gain = torch.where(in_sub, (qp - u_sub) ** 2 - (qm - u_sub) ** 2, torch.zeros_like(u)).sum(dim=-1)
        exp = torch.where(clip_loss < sub_gain, e_plus - 1, e_plus)
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    exp = torch.where(nonzero, exp.clamp(-127, 127), torch.full_like(exp, -127))
    scales_e8m0 = (exp + E8M0_BIAS).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(safe_amax), exp).unsqueeze(-1)
    y = torch.where(nonzero.unsqueeze(-1), xb / scale, torch.zeros_like(xb))
    codes = e2m1_quantize_rne_codes(y)
    packed = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
    return scales_e8m0.reshape(orig_shape[:-1] + (orig_shape[-1] // 32,)), packed.reshape(orig_shape[:-1] + (orig_shape[-1] // 2,))


def unpack_mxfp4_block32(scales_e8m0: torch.Tensor, packed_fp4: torch.Tensor) -> torch.Tensor:
    orig_prefix = scales_e8m0.shape[:-1]
    n_blocks = scales_e8m0.shape[-1]
    s_u8 = scales_e8m0.reshape(-1)
    exp = s_u8.to(torch.int32) - E8M0_BIAS
    scale = torch.ldexp(torch.ones(s_u8.shape, dtype=torch.float32, device=scales_e8m0.device), exp).unsqueeze(-1)
    p = packed_fp4.reshape(-1, 16)
    codes = torch.stack([p & 0x0F, (p >> 4) & 0x0F], dim=-1).reshape(-1, 32)
    return (e2m1_dequantize_codes(codes) * scale).reshape(orig_prefix + (n_blocks * 32,))


_HADAMARD_CACHE = {}

def get_hadamard_matrix(n: int, device="cpu", dtype=torch.float32) -> torch.Tensor:
    key = (n, str(device), dtype)
    if key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[key]
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = (H / math.sqrt(n)).to(device=device, dtype=dtype)
    _HADAMARD_CACHE[key] = H
    return H


def get_rademacher_signs(dim: int, seed: int = 42, device="cpu", dtype=torch.float32) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed + dim * 1009)
    s = torch.randint(0, 2, (dim,), generator=g, dtype=torch.int8)
    return torch.where(s == 0, -1.0, 1.0).to(device=device, dtype=dtype)


def apply_block_fwht(x: torch.Tensor, block_size: int = 32, signs: torch.Tensor = None) -> torch.Tensor:
    orig_shape = x.shape
    D = orig_shape[-1]
    H = get_hadamard_matrix(block_size, device=x.device, dtype=torch.float32)
    xf = x.float()
    if signs is not None:
        xf = xf * signs
    return torch.matmul(xf.reshape(-1, D // block_size, block_size), H).reshape(orig_shape).to(x.dtype)


def apply_global_hadamard_quarot(x: torch.Tensor, signs: torch.Tensor = None) -> torch.Tensor:
    orig_shape = x.shape
    D = orig_shape[-1]
    pow2 = 1
    while (D % (pow2 * 2)) == 0:
        pow2 *= 2
    odd = D // pow2
    xf = x.float()
    if signs is not None:
        xf = xf * signs
    if odd == 1:
        return torch.matmul(xf, get_hadamard_matrix(pow2, device=x.device)).reshape(orig_shape).to(x.dtype)
    key = ("odd_ortho", odd, str(x.device))
    if key not in _HADAMARD_CACHE:
        k = torch.arange(odd, dtype=torch.float32).unsqueeze(1)
        n = torch.arange(odd, dtype=torch.float32).unsqueeze(0)
        C = torch.cos(math.pi / odd * (n + 0.5) * k)
        C[0, :] *= math.sqrt(1.0 / odd)
        C[1:, :] *= math.sqrt(2.0 / odd)
        _HADAMARD_CACHE[key] = C.to(x.device)
    yb = torch.matmul(xf.reshape(-1, odd, pow2), get_hadamard_matrix(pow2, device=x.device))
    yb = torch.matmul(_HADAMARD_CACHE[key], yb)
    return yb.reshape(orig_shape).to(x.dtype)
