# MX-OptRot-32: Optimal Block-32 Scale Selection & Fast Orthogonal Transforms for OCP MXFP4

Closed-form **Exact Binary Grid-Difference Theorem** + block-32 matched Walsh-Hadamard transform (`FWHT32`) for **OCP MXFP4** (`E2M1` + `E8M0` block-32 scaling), cutting W4A4 quantization perplexity degradation by **-89.1% vs standard OCP RTN** (`118.15 → 32.51` on `SmolLM2-135M` WikiText-2) and cutting W4A4 matmul NMSE on real **`Qwen/Qwen2.5-7B`** BF16 weight matrices by **-41.3% to -67.6%**.

## Key Results
- **Exact Binary Grid-Difference Theorem:** Proves the two adjacent E8M0 grids $G(S_+)$ and $G(S_-)$ are identical on $[S_+, 3.5 S_+]$, reducing exact MSE-optimal E8M0 scale selection to a zero-sort $O(1)$ branchless SIMD rule.
- **Real `Qwen/Qwen2.5-7B` BF16 Weight Matrices (W4A4 Matmul NMSE, Heavy-Tailed Activations, Zero Calibration):**
  - `L0.self_attn.q_proj`: `0.04260 → 0.02226` (**-47.7%**)
  - `L0.self_attn.o_proj`: `0.04164 → 0.02443` (**-41.3%**)
  - `L0.mlp.gate_proj`: `0.05326 → 0.01727` (**-67.6%**)
  - `L0.mlp.down_proj`: `0.04247 → 0.02474` (**-41.7%**)
- **Real-LLM Ablation (`SmolLM2-135M`, 210 Quantized Linear Layers, WikiText-2 PPL):** FP16 `22.025` · OCP RTN `118.152` (`+96.13`) · QuaRot `67.433` (`+45.41`) · **MX-OptRot-32 `32.509` (`+10.48`, -89.1% vs OCP, -76.9% vs QuaRot)**, matching fine-grained UE4M3 (`32.523`) with strict 8-bit E8M0.
- **Bit-Exact C++20 AVX-512 Verification:** `0` mismatches across **1,000,000 blocks (128M element encodings)**, `0` NaN/Inf, `< 2.83%` overhead on Llama-3-8B and `0.19%–0.52%` on Llama-3-70B shapes; backward stochastic rounding cuts gradient bias by `6.37×`.
- **Honest Hardware Note:** All C++20 AVX-512 and PyTorch/CPU evaluations ran on a CPU-only Sapphire Rapids VM (`7.8 GiB` RAM); `mxfp4_opt_kernel_triton.py` is provided as a drop-in CUDA/Triton reference implementation not yet benchmarked on GPU hardware.

## Reproduce
```bash
bash reproduce.sh
```

---
**Witness Research** · https://witnessresearch.vercel.app · Founded by Aarav Shah
