#!/usr/bin/env python3
"""
eval_suite.py — Complete Phase 0-2 real-LLM evaluation and ablation suite
for OCP MXFP4 optimal scaling and structured fast orthogonal transforms.
Uses compiled C++20 AVX-512 bit-exact kernel (libmxfp4_avx512.so).
"""

import argparse
import ctypes
import csv
import gc
import json
import math
import os
import re
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from mxfp4_spec import (
    apply_block_fwht,
    apply_global_hadamard_quarot,
    e2m1_quantize_rne,
    e2m1_quantize_sr,
    get_rademacher_signs,
)
from smollm2_engine import ByteLevelBPETokenizer, SmolLM2Model

_LIB = ctypes.CDLL(os.path.join(SCRIPT_DIR, "libmxfp4_avx512.so"))
_LIB.c_fused_fwht32_qdq_mxfp4.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
]
SCALE_MODE_MAP = {"rtn_ocp": 0, "rtn_ceil": 1, "opt_clip": 2, "opt_clip_fast": 3, "ue4m3": 4}


def avx512_qdq(x: torch.Tensor, scale_mode: str, signs: torch.Tensor = None, do_fwht32: bool = False) -> torch.Tensor:
    orig_shape = x.shape
    D = orig_shape[-1]
    xc = x.float().contiguous()
    rows = xc.numel() // D
    out = torch.empty_like(xc)
    s_ptr = signs.float().contiguous().data_ptr() if signs is not None else 0
    _LIB.c_fused_fwht32_qdq_mxfp4(
        xc.data_ptr(), s_ptr, out.data_ptr(),
        rows, D, SCALE_MODE_MAP[scale_mode], 1 if do_fwht32 else 0
    )
    return out.reshape(orig_shape)


def quantize_int8_per_token(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    return torch.round(x / scale).clamp(-127, 127) * scale


def calibrate_smoothquant_scales(model: SmolLM2Model, cal_ids: torch.Tensor, alpha: float = 0.5) -> dict:
    act_max = {}
    def hook(x, w, lname):
        cur = x.detach().abs().amax(dim=(0, 1))
        act_max[lname] = cur if lname not in act_max else torch.maximum(act_max[lname], cur)
        return F.linear(x, w)
    model.set_quant_fn(hook, record_stats=False)
    with torch.no_grad():
        _ = model(cal_ids)
    model.set_quant_fn(None, record_stats=False)
    sq_scales = {}
    for blk in model.layers:
        for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.o_proj, blk.gate_proj, blk.up_proj, blk.down_proj):
            w_max = lin.weight.float().abs().amax(dim=0).clamp(min=1e-5)
            x_max = act_max[lin.name].clamp(min=1e-5)
            sq_scales[lin.name] = (x_max.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(min=1e-3, max=1e3)
    return sq_scales


def build_quant_config(regime, scale_mode, transform, use_smoothquant=False, sq_scales=None, cache_weights=False):
    if regime == "FP16":
        return None
    w_cache = {} if cache_weights else None
    sign_cache = {}
    def get_signs(dim, device):
        if dim not in sign_cache:
            sign_cache[dim] = get_rademacher_signs(dim, seed=2026, device=device).contiguous()
        return sign_cache[dim]
    def tx_and_qdq(t, dim, do_quant):
        if transform == "fwht32" and do_quant:
            return avx512_qdq(t, scale_mode, signs=get_signs(dim, t.device), do_fwht32=True)
        if transform == "none":
            t_tx = t
        elif transform == "fwht32":
            t_tx = apply_block_fwht(t, block_size=32, signs=get_signs(dim, t.device))
        elif transform == "fwht64":
            t_tx = apply_block_fwht(t, block_size=(64 if dim % 64 == 0 else 32), signs=get_signs(dim, t.device))
        elif transform == "fwht_max":
            bs = 128 if dim % 128 == 0 else (64 if dim % 64 == 0 else 32)
            t_tx = apply_block_fwht(t, block_size=bs, signs=get_signs(dim, t.device))
        elif transform == "quarot":
            t_tx = apply_global_hadamard_quarot(t, signs=get_signs(dim, t.device))
        else:
            raise ValueError(transform)
        return avx512_qdq(t_tx, scale_mode) if do_quant else t_tx
    def quant_fn(x, w, lname):
        dim = w.shape[1]
        x_eff = x / sq_scales[lname] if (use_smoothquant and sq_scales is not None) else x
        if w_cache is not None and lname in w_cache:
            w_q = w_cache[lname].float()
        else:
            w_eff = w * sq_scales[lname] if (use_smoothquant and sq_scales is not None) else w
            w_q = tx_and_qdq(w_eff, dim, do_quant=True)
            if w_cache is not None:
                w_cache[lname] = w_q.bfloat16()
        if regime == "W4A4":
            x_q = tx_and_qdq(x_eff, dim, do_quant=True)
        elif regime == "W4A8":
            x_q = quantize_int8_per_token(tx_and_qdq(x_eff, dim, do_quant=False))
        elif regime == "W4A16":
            x_q = tx_and_qdq(x_eff, dim, do_quant=False)
        else:
            raise ValueError(regime)
        return F.linear(x_q, w_q)
    return quant_fn


@torch.no_grad()
def evaluate_wikitext2(model, eval_chunk, ref_logits_fp16=None):
    logits = model(eval_chunk)
    ppl = math.exp(F.cross_entropy(logits[0, :-1], eval_chunk[0, 1:], reduction="mean").item())
    if ref_logits_fp16 is None:
        return {"ppl": ppl, "kl_div": 0.0, "logit_cos": 1.0, "layer_mse": 0.0, "layer_nmse": 0.0, "layer_cos": 1.0,
                "ref_fp16": logits[0].half().detach().clone()}
    ref, cur = ref_logits_fp16.float(), logits[0]
    p_ref = F.softmax(ref, dim=-1)
    kl = float((p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(cur, dim=-1))).sum(dim=-1).mean().item())
    lcos = float(F.cosine_similarity(cur.reshape(-1), ref.reshape(-1), dim=0).item())
    st = model.collect_layer_stats()
    return {"ppl": ppl, "kl_div": kl, "logit_cos": lcos, "layer_mse": st["mean_layer_mse"],
            "layer_nmse": st["mean_layer_nmse"], "layer_cos": st["mean_layer_cos"]}


@torch.no_grad()
def score_mc_batched(model, tok, prompt_ids, choices):
    seqs, clens = [], []
    p_len = len(prompt_ids)
    for c in choices:
        c_ids = tok.encode(" " + c.strip()) or [0]
        seqs.append(prompt_ids + c_ids)
        clens.append(len(c_ids))
    max_len = max(len(s) for s in seqs)
    batch = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        batch[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    logits = model(batch)
    scores = []
    for i, c_len in enumerate(clens):
        lp = F.log_softmax(logits[i, p_len - 1 : p_len - 1 + c_len], dim=-1)
        tgt = batch[i, p_len : p_len + c_len]
        scores.append(float(lp[torch.arange(c_len), tgt].mean().item()))
    return scores


@torch.no_grad()
def evaluate_zeroshot_subsets(model, tok, data_dir, n_arc=10, n_hella=10, n_gsm=8):
    with open(f"{data_dir}/arc_easy.json") as f:
        arc_rows = json.load(f)[:n_arc]
    arc_ok = sum(
        1 for r in arc_rows
        if r["choices"]["label"][int(np.argmax(score_mc_batched(model, tok, tok.encode(f"Question: {r['question']}\nAnswer:"), r["choices"]["text"])))] == r["answerKey"]
    )
    with open(f"{data_dir}/hellaswag.json") as f:
        hs_rows = json.load(f)[:n_hella]
    hs_ok = sum(
        1 for r in hs_rows
        if int(np.argmax(score_mc_batched(model, tok, tok.encode(r["ctx"]), r["endings"]))) == int(r["label"])
    )
    with open(f"{data_dir}/gsm8k.json") as f:
        gsm_rows = json.load(f)[:n_gsm]
    gsm_ok, gsm_tot = 0, 0
    for r in gsm_rows:
        m = re.search(r"####\s*([-0-9,\.]+)", r["answer"])
        if not m:
            continue
        try:
            ans_val = int(float(m.group(1).replace(",", "")))
        except ValueError:
            continue
        gsm_tot += 1
        distractors = [str(ans_val), str(ans_val + 2), str(max(0, ans_val - 3)), str(ans_val * 2 + 1)]
        scores = score_mc_batched(model, tok, tok.encode(f"Question: {r['question']}\nThe final answer is"), distractors)
        if int(np.argmax(scores)) == 0:
            gsm_ok += 1
    return {
        "arc_acc": round(100.0 * arc_ok / max(1, len(arc_rows)), 1),
        "hellaswag_acc": round(100.0 * hs_ok / max(1, len(hs_rows)), 1),
        "gsm8k_acc": round(100.0 * gsm_ok / max(1, gsm_tot), 1),
    }


def test_stochastic_rounding_gradients():
    torch.manual_seed(7)
    g_true = torch.randn(4096, 32) * 0.05
    g_true[:, 0] *= 4.0
    amax = g_true.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    e = torch.ceil(torch.log2(amax / 6.0)).to(torch.int32)
    scale = torch.ldexp(torch.ones_like(amax), e)
    y = g_true / scale
    rne_q = e2m1_quantize_rne(y) * scale
    rne_elem_mae = float((rne_q - g_true).abs().mean().item())
    acc = torch.zeros_like(g_true)
    gen = torch.Generator().manual_seed(99)
    for _ in range(64):
        acc += e2m1_quantize_sr(y, generator=gen) * scale
    sr_mean = acc / 64.0
    sr_elem_mae = float((sr_mean - g_true).abs().mean().item())
    return {
        "rne_mean_bias": round(float((rne_q - g_true).mean().abs().item()), 7),
        "rne_elem_mae": round(rne_elem_mae, 6),
        "sr_mean_bias_64trials": round(float((sr_mean - g_true).mean().abs().item()), 7),
        "sr_elem_mae_64trials": round(sr_elem_mae, 6),
        "bias_reduction_ratio": round(rne_elem_mae / max(sr_elem_mae, 1e-12), 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--mode", choices=["w4a16_and_zs", "sr_only"], default="w4a16_and_zs")
    args = parser.parse_args()
    torch.set_num_threads(2)

    print("Backward-pass Stochastic Rounding Verification:", test_stochastic_rounding_gradients(), flush=True)
    if args.mode == "sr_only":
        sys.exit(0)

    tok = ByteLevelBPETokenizer(f"{args.model_dir}/tokenizer.json")
    model = SmolLM2Model(args.model_dir)
    with open(f"{args.data_dir}/wikitext2.json") as f:
        wt = json.load(f)
    all_ids = tok.encode("\n".join(r["text"] for r in wt if r["text"].strip()))
    cal_ids = torch.tensor([all_ids[0:192]], dtype=torch.long)
    eval_chunk = torch.tensor([all_ids[192:448]], dtype=torch.long)
    sq_scales = calibrate_smoothquant_scales(model, cal_ids, alpha=0.5)

    res_ref = evaluate_wikitext2(model, eval_chunk, ref_logits_fp16=None)
    ref_fp16, ref_ppl = res_ref["ref_fp16"], res_ref["ppl"]
    print(f"FP16_BF16_Ref PPL = {ref_ppl:.4f}", flush=True)

    # 1. Remaining W4A8/W4A16 WikiText-2 rows
    for name, reg, smode, tx, use_sq in [
        ("W4A8_SQ_FWHT32_OptClip",  "W4A8",  "opt_clip", "fwht32", True),
        ("W4A16_OptClip_Only",      "W4A16", "opt_clip", "none",   False),
        ("W4A16_FWHT32_OptClip",    "W4A16", "opt_clip", "fwht32", False),
        ("W4A16_SQ_FWHT32_OptClip", "W4A16", "opt_clip", "fwht32", True),
    ]:
        qfn = build_quant_config(reg, smode, tx, use_sq, sq_scales, cache_weights=False)
        model.set_quant_fn(qfn, record_stats=True)
        r = evaluate_wikitext2(model, eval_chunk, ref_logits_fp16=ref_fp16)
        print(f"WT2,{name},{reg},{smode},{tx},{use_sq},{r['ppl']:.4f},{r['ppl']-ref_ppl:.4f},{r['kl_div']:.5f},{r['logit_cos']:.5f},{r['layer_mse']:.6f},{r['layer_nmse']:.6f},{r['layer_cos']:.5f}", flush=True)
        model.set_quant_fn(None)
        gc.collect()

    # 2. Zero-shot ARC-Easy / HellaSwag / GSM8K on 5 flagship configs
    for name, reg, smode, tx, use_sq in [
        ("FP16_BF16_Ref",          "FP16", "none",     "none",   False),
        ("W4A4_RTN_OCP_Std",       "W4A4", "rtn_ocp",  "none",   False),
        ("W4A4_QuaRot_Global_RTN", "W4A4", "rtn_ocp",  "quarot", False),
        ("W4A4_FWHT32_OptClip",    "W4A4", "opt_clip", "fwht32", False),
        ("W4A4_SQ_FWHT32_OptClip", "W4A4", "opt_clip", "fwht32", True),
    ]:
        qfn = build_quant_config(reg, smode, tx, use_sq, sq_scales, cache_weights=True)
        model.set_quant_fn(qfn, record_stats=False)
        zs = evaluate_zeroshot_subsets(model, tok, args.data_dir, n_arc=10, n_hella=10, n_gsm=8)
        print(f"ZS,{name},{zs['arc_acc']},{zs['hellaswag_acc']},{zs['gsm8k_acc']}", flush=True)
        model.set_quant_fn(None)
        del qfn
        gc.collect()
