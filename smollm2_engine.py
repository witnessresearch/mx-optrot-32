#!/usr/bin/env python3
"""
Memory-efficient pure-PyTorch LlamaForCausalLM + ByteLevel BPE tokenizer
for HuggingFaceTB/SmolLM2-135M (mmap + bfloat16 storage).
"""

import json
import math
import mmap
import re
import struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class ByteLevelBPETokenizer:
    def __init__(self, tokenizer_json_path: str):
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = data["model"]["vocab"]
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        self.bpe_ranks = {
            (tuple(m.split(" ")) if isinstance(m, str) else tuple(m)): i
            for i, m in enumerate(data["model"]["merges"])
        }
        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.pat = re.compile(
            r"""'(?:[sdmt]|ll|ve|re)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
        )
        self.cache = {}

    def _bpe(self, token: str):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        if len(word) <= 1:
            return word
        pairs = set(zip(word[:-1], word[1:]))
        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word, i = [], 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = set(zip(word[:-1], word[1:]))
        self.cache[token] = word
        return word

    def encode(self, text: str) -> list:
        ids = []
        for tok in self.pat.findall(text):
            encoded = "".join(self.byte_encoder[b] for b in tok.encode("utf-8"))
            for bpe_tok in self._bpe(encoded):
                tid = self.vocab.get(bpe_tok)
                if tid is not None:
                    ids.append(tid)
        return ids


class QuantLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, name: str):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.name = name
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.bfloat16), requires_grad=False
        )
        self.quant_fn = None
        self.record_stats = False
        self.last_stats = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.float()
        if self.quant_fn is None:
            return F.linear(x, w)
        y_q = self.quant_fn(x, w, self.name)
        if self.record_stats:
            with torch.no_grad():
                y_ref = F.linear(x, w)
                mse = float(((y_q - y_ref) ** 2).mean().item())
                ref_var = float((y_ref ** 2).mean().item()) + 1e-12
                cos = float(F.cosine_similarity(y_q.reshape(-1), y_ref.reshape(-1), dim=0).item())
                self.last_stats = {"mse": mse, "nmse": mse / ref_var, "cos": cos}
        return y_q


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def apply_rope(q, k, cos, sin):
    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class LlamaBlock(nn.Module):
    def __init__(self, cfg: dict, layer_idx: int):
        super().__init__()
        h, inter = cfg["hidden_size"], cfg["intermediate_size"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.head_dim = h // self.n_heads
        self.n_rep = self.n_heads // self.n_kv
        self.input_layernorm = RMSNorm(h, cfg["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(h, cfg["rms_norm_eps"])
        p = f"layers.{layer_idx}"
        self.q_proj = QuantLinear(h, self.n_heads * self.head_dim, f"{p}.q_proj")
        self.k_proj = QuantLinear(h, self.n_kv * self.head_dim, f"{p}.k_proj")
        self.v_proj = QuantLinear(h, self.n_kv * self.head_dim, f"{p}.v_proj")
        self.o_proj = QuantLinear(self.n_heads * self.head_dim, h, f"{p}.o_proj")
        self.gate_proj = QuantLinear(h, inter, f"{p}.gate_proj")
        self.up_proj = QuantLinear(h, inter, f"{p}.up_proj")
        self.down_proj = QuantLinear(inter, h, f"{p}.down_proj")

    def forward(self, x, cos, sin, causal_mask):
        B, T, C = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        att = F.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) + causal_mask, dim=-1)
        out = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.o_proj(out)
        h2 = self.post_attention_layernorm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


class SmolLM2Model(nn.Module):
    def __init__(self, model_dir: str):
        super().__init__()
        with open(f"{model_dir}/config.json") as f:
            self.cfg = json.load(f)
        h = self.cfg["hidden_size"]
        self.embed_tokens = nn.Embedding(self.cfg["vocab_size"], h, dtype=torch.bfloat16)
        self.layers = nn.ModuleList([LlamaBlock(self.cfg, i) for i in range(self.cfg["num_hidden_layers"])])
        self.norm = RMSNorm(h, self.cfg["rms_norm_eps"])
        head_dim = h // self.cfg["num_attention_heads"]
        inv_freq = 1.0 / (float(self.cfg["rope_theta"]) ** (torch.arange(0, head_dim, 2).float() / head_dim))
        freqs = torch.outer(torch.arange(1024).float(), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("rope_cos", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", emb.sin()[None, None, :, :], persistent=False)
        self._load_weights_mmap(f"{model_dir}/model.safetensors")

    def _load_weights_mmap(self, path: str):
        dtype_map = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
        with open(path, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            hlen = struct.unpack("<Q", mm[:8])[0]
            header = json.loads(mm[8 : 8 + hlen].decode("utf-8"))
            base = 8 + hlen
            def get_t(key, td):
                m = header[key]
                s, e = m["data_offsets"]
                return torch.frombuffer(bytearray(mm[base + s : base + e]), dtype=dtype_map[m["dtype"]]).reshape(m["shape"]).to(td)
            self.embed_tokens.weight.data.copy_(get_t("model.embed_tokens.weight", torch.bfloat16))
            self.norm.weight.data.copy_(get_t("model.norm.weight", torch.float32))
            for i, blk in enumerate(self.layers):
                p = f"model.layers.{i}"
                blk.input_layernorm.weight.data.copy_(get_t(f"{p}.input_layernorm.weight", torch.float32))
                blk.post_attention_layernorm.weight.data.copy_(get_t(f"{p}.post_attention_layernorm.weight", torch.float32))
                blk.q_proj.weight.data.copy_(get_t(f"{p}.self_attn.q_proj.weight", torch.bfloat16))
                blk.k_proj.weight.data.copy_(get_t(f"{p}.self_attn.k_proj.weight", torch.bfloat16))
                blk.v_proj.weight.data.copy_(get_t(f"{p}.self_attn.v_proj.weight", torch.bfloat16))
                blk.o_proj.weight.data.copy_(get_t(f"{p}.self_attn.o_proj.weight", torch.bfloat16))
                blk.gate_proj.weight.data.copy_(get_t(f"{p}.mlp.gate_proj.weight", torch.bfloat16))
                blk.up_proj.weight.data.copy_(get_t(f"{p}.mlp.up_proj.weight", torch.bfloat16))
                blk.down_proj.weight.data.copy_(get_t(f"{p}.mlp.down_proj.weight", torch.bfloat16))
            mm.close()

    def set_quant_fn(self, fn, record_stats: bool = False):
        for blk in self.layers:
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.o_proj, blk.gate_proj, blk.up_proj, blk.down_proj):
                lin.quant_fn = fn
                lin.record_stats = record_stats
                lin.last_stats = {}

    def collect_layer_stats(self) -> dict:
        mses, nmses, coss = [], [], []
        for blk in self.layers:
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.o_proj, blk.gate_proj, blk.up_proj, blk.down_proj):
                if lin.last_stats:
                    mses.append(lin.last_stats["mse"])
                    nmses.append(lin.last_stats["nmse"])
                    coss.append(lin.last_stats["cos"])
        return {
            "mean_layer_mse": float(np.mean(mses)) if mses else 0.0,
            "mean_layer_nmse": float(np.mean(nmses)) if nmses else 0.0,
            "mean_layer_cos": float(np.mean(coss)) if coss else 1.0,
        }

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        x = self.embed_tokens(input_ids).float()
        cos, sin = self.rope_cos[:, :, :T, :], self.rope_sin[:, :, :T, :]
        causal_mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)[None, None, :, :]
        for blk in self.layers:
            x = blk(x, cos, sin, causal_mask)
        return F.linear(self.norm(x), self.embed_tokens.weight.float())
