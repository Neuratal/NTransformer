# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Gated DeltaNet attention (Eq. 10, arXiv:2412.06464, ICLR 2025).

Implements both:
* O(1)-memory single-token recurrent update (``seq_len == 1`` decode)
* Exact WY-representation chunkwise parallel form (``seq_len > 1`` prefill/training),
  replacing the O(L) Python token loop with batched chunk triangular solves + GEMMs.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from neuratal.config import NeuratalConfig
from neuratal.kernels.gdn_chunk import (
    can_use_triton_gdn_decode,
    triton_gdn_chunk_scan,
    triton_gdn_decode_step,
)
from neuratal.kernels.gdn_wy import (
    can_use_triton_gdn_wy,
    triton_gdn_out_norm_gate,
    triton_gdn_wy_prep,
)
from neuratal.kernels.rmsnorm import triton_rmsnorm

_GDN_MASK_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_chunk_masks(C: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (C, str(device))
    cached = _GDN_MASK_CACHE.get(key)
    if cached is None:
        eye = torch.eye(C, device=device, dtype=torch.float32)
        tril = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=0)
        strict_tril = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=-1)
        cached = (eye, tril, strict_tril)
        if len(_GDN_MASK_CACHE) > 16:
            _GDN_MASK_CACHE.clear()
        _GDN_MASK_CACHE[key] = cached
    return cached


class DeltaNetCache:
    """Recurrent-state cache; interface-compatible with KVCache for NeuratalModel."""

    def __init__(self, config: NeuratalConfig):
        self.num_layers = config.num_hidden_layers
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.max_position_embeddings = config.max_position_embeddings
        self._states: list[torch.Tensor] = []
        self._length = 0
        self._pending = 0
        self.batch_size = None
        self.device = None
        self.dtype = None

    @property
    def is_initialized(self) -> bool:
        return bool(self._states)

    def get_seq_length(self) -> int:
        return self._length

    def initialize(self, batch_size: int, device, dtype) -> None:
        if self.is_initialized:
            raise RuntimeError("DeltaNetCache already initialized; call reset() instead")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        shape = (batch_size, self.num_heads, self.head_dim, self.head_dim)
        self._states = [torch.zeros(shape, device=device, dtype=torch.float32) for _ in range(self.num_layers)]
        self.batch_size, self.device, self.dtype = batch_size, torch.device(device), dtype

    def layer_state(self, layer_idx: int) -> torch.Tensor:
        return self._states[layer_idx]

    def write_layer(self, layer_idx: int, state: torch.Tensor) -> None:
        self._states[layer_idx] = state

    def mark_pending(self, num_tokens: int) -> None:
        self._pending = num_tokens

    def commit(self, num_tokens: int) -> None:
        if num_tokens < 1:
            raise ValueError(f"num_tokens must be >= 1, got {num_tokens}")
        if self._pending == 0:
            raise RuntimeError("commit() without a preceding forward in this pass")
        if num_tokens != self._pending:
            raise RuntimeError(f"commit({num_tokens}) != tokens written ({self._pending})")
        new_length = self._length + num_tokens
        if new_length > self.max_position_embeddings:
            raise ValueError(
                f"DeltaNetCache stream length {new_length} exceeds "
                f"max_position_embeddings={self.max_position_embeddings}"
            )
        self._length = new_length
        self._pending = 0

    def reset(self) -> None:
        self._length = 0
        self._pending = 0
        if self._states:
            for layer in self._states:
                layer.zero_()

    def memory_bytes(self) -> int:
        return sum(s.numel() * s.element_size() for s in self._states)

    def __repr__(self) -> str:
        n = self.num_heads * self.head_dim * self.head_dim * 4
        return (f"DeltaNetCache(len={self._length}, layers={self.num_layers}, "
                f"state_per_layer={n} bytes, initialized={self.is_initialized})")


def _wy_chunkwise_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact WY-representation chunkwise parallel Gated DeltaNet (fp32).

    Inputs:
        q, k, v: ``[B, T, H, d]`` float32
        alpha, beta: ``[B, T, H]`` float32
        state: ``[B, H, d, d]`` float32
    Returns:
        (out ``[B, T, H, d]``, final_state ``[B, H, d, d]``)
    """
    B, T, H, d = q.shape
    C = min(chunk_size, T)
    pad_len = (C - (T % C)) % C
    if pad_len > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad_len))
        k = F.pad(k, (0, 0, 0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, 0, 0, pad_len))
        alpha = F.pad(alpha, (0, 0, 0, pad_len), value=1.0)
        beta = F.pad(beta, (0, 0, 0, pad_len), value=0.0)

    T_pad = q.size(1)
    nc = T_pad // C

    # [B, H, nc, C, d] and [B, H, nc, C]
    qc = q.permute(0, 2, 1, 3).reshape(B, H, nc, C, d)
    kc = k.permute(0, 2, 1, 3).reshape(B, H, nc, C, d)
    vc = v.permute(0, 2, 1, 3).reshape(B, H, nc, C, d)
    ac = alpha.permute(0, 2, 1).reshape(B, H, nc, C)
    bc = beta.permute(0, 2, 1).reshape(B, H, nc, C)

    # Cumulative log-decay g[t] <= 0 inside each chunk (always fp32 for exact decay)
    log_a = torch.log(ac.float().clamp_min(1e-6))
    g = torch.cumsum(log_a, dim=-1)  # [B, H, nc, C]

    eye, tril_mask, strict_tril_mask = _get_chunk_masks(C, q.device)

    # g_i - g_j <= 0 for i >= j; mask upper triangle BEFORE exp to prevent Inf/NaN
    g_diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # [B, H, nc, C, C]
    lower_decay = torch.exp(g_diff.masked_fill(~tril_mask, -1e4)) * tril_mask
    strict_decay = torch.exp(g_diff.masked_fill(~strict_tril_mask, -1e4)) * strict_tril_mask

    # Use bf16/fp16 Tensor Cores for chunk-internal GEMMs when running under CUDA autocast
    scan_dtype = (
        torch.get_autocast_dtype("cuda")
        if (q.is_cuda and torch.is_autocast_enabled("cuda"))
        else q.dtype
    )
    use_low = q.is_cuda and scan_dtype in (torch.bfloat16, torch.float16)

    kc_m = kc.to(scan_dtype) if use_low else kc.float()
    qc_m = qc.to(scan_dtype) if use_low else qc.float()
    kk = torch.matmul(kc_m, kc_m.transpose(-1, -2)).float()  # [B, H, nc, C, C]
    A = (bc.float().unsqueeze(-1) * kk) * strict_decay
    I_plus_A = eye + A
    # Unit lower-triangular inverse T = (I + A)^{-1} for all chunks & heads in one batched call
    T_mat = torch.linalg.solve_triangular(
        I_plus_A,
        eye.expand_as(I_plus_A),
        upper=False,
        unitriangular=True,
    )

    exp_g = torch.exp(g)  # [B, H, nc, C]
    g_last = g[..., -1:]  # [B, H, nc, 1]
    exp_g_last = torch.exp(g_last).squeeze(-1)  # [B, H, nc]

    if use_low:
        T_low = T_mat.to(scan_dtype)
        W = torch.matmul(T_low, (kc.float() * (bc.float() * exp_g).unsqueeze(-1)).to(scan_dtype))
        V_raw = torch.matmul(T_low, (vc.float() * bc.float().unsqueeze(-1)).to(scan_dtype))
        qk_decay = (torch.matmul(qc_m, kc_m.transpose(-1, -2)).float() * lower_decay).to(scan_dtype)
        k_scaled = (kc.float() * torch.exp((g_last - g).clamp(max=0.0)).unsqueeze(-1)).to(scan_dtype)
        q_scaled = (qc.float() * exp_g.unsqueeze(-1)).to(scan_dtype)
    else:
        W = torch.matmul(T_mat, kc.float() * (bc.float() * exp_g).unsqueeze(-1))
        V_raw = torch.matmul(T_mat, vc.float() * bc.float().unsqueeze(-1))
        qk_decay = torch.matmul(qc.float(), kc.float().transpose(-1, -2)) * lower_decay
        k_scaled = kc.float() * torch.exp((g_last - g).clamp(max=0.0)).unsqueeze(-1)
        q_scaled = qc.float() * exp_g.unsqueeze(-1)

    # Permute to contiguous [nc, B*H, C, d] layout for zero-copy chunk scan
    BH = B * H
    W_nc = W.permute(2, 0, 1, 3, 4).reshape(nc, BH, C, d)
    V_nc = V_raw.permute(2, 0, 1, 3, 4).reshape(nc, BH, C, d)
    QS_nc = q_scaled.permute(2, 0, 1, 3, 4).reshape(nc, BH, C, d)
    KS_nc = k_scaled.permute(2, 0, 1, 3, 4).reshape(nc, BH, C, d)
    QKD_nc = qk_decay.permute(2, 0, 1, 3, 4).reshape(nc, BH, C, C)
    EXPG_nc = exp_g_last.permute(2, 0, 1).reshape(nc, BH)
    S0_bh = state.reshape(BH, d, d)

    fused = triton_gdn_chunk_scan(W_nc, V_nc, QS_nc, KS_nc, QKD_nc, EXPG_nc, S0_bh)
    if fused is not None:
        out_nc, S_bh = fused
        S = S_bh.reshape(B, H, d, d)
        out = out_nc.reshape(nc, B, H, C, d).permute(1, 0, 3, 2, 4).reshape(B, T_pad, H, d)[:, :T, :, :].contiguous()
        return out, S

    out_chunks = []
    S = S0_bh.float()
    for c_idx in range(nc):
        W_c = W_nc[c_idx].float()
        V_c = V_nc[c_idx].float()
        q_s = QS_nc[c_idx].float()
        k_s = KS_nc[c_idx].float()
        qk_c = QKD_nc[c_idx].float()
        S_t = S.transpose(-1, -2)
        U_c = V_c - torch.bmm(W_c, S_t)
        o_c = torch.bmm(q_s, S_t) + torch.bmm(qk_c, U_c)
        out_chunks.append(o_c)
        S = S * EXPG_nc[c_idx].unsqueeze(-1).unsqueeze(-1) + torch.bmm(U_c.transpose(-1, -2), k_s)

    out = torch.stack(out_chunks, dim=0).reshape(nc, B, H, C, d).permute(1, 0, 3, 2, 4).reshape(B, T_pad, H, d)[:, :T, :, :].contiguous()
    return out, S.reshape(B, H, d, d)


class GatedDeltaNetAttention(nn.Module):
    def __init__(self, config: NeuratalConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.alpha_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)
        self.beta_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)
        self.gate_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.out_norm = RMSNorm2d(self.head_dim, eps=config.rms_norm_eps)

    def _forward_sequential(self, q, k, v, alpha, beta, state):
        seq_len = q.size(1)
        outs = []
        for t in range(seq_len):
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            a = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
            b = beta[:, t].unsqueeze(-1).unsqueeze(-1)
            Sk = torch.einsum("bhvd,bhd->bhv", state, kt)
            state = (
                a * state
                - a * b * torch.einsum("bhv,bhd->bhvd", Sk, kt)
                + b * torch.einsum("bhv,bhd->bhvd", vt, kt)
            )
            o = torch.einsum("bhvd,bhd->bhv", state, qt)
            outs.append(o)
        return torch.stack(outs, dim=1), state

    def forward(self, hidden_states, positions=None, *, past_key_values=None, layer_idx=None):
        if hidden_states.dim() != 3:
            raise ValueError(f"hidden_states must be 3-D [batch, seq, hidden], got {hidden_states.dim()}-D")
        if hidden_states.size(-1) != self.hidden_size:
            raise ValueError(f"expected hidden size {self.hidden_size}, got {hidden_states.size(-1)}")
        batch, seq_len, _ = hidden_states.shape
        x = hidden_states

        q_raw = self.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        k_raw = self.k_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        v_raw = self.v_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        alpha_raw = self.alpha_proj(x)
        beta_raw = self.beta_proj(x)
        gate_raw = self.gate_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)

        d = self.head_dim
        if past_key_values is not None:
            if layer_idx is None:
                raise ValueError("layer_idx is required when past_key_values is provided")
            if not hasattr(past_key_values, "layer_state"):
                raise TypeError(
                    f"GatedDeltaNetAttention requires DeltaNetCache or HybridCache, got {type(past_key_values).__name__}"
                )
            if not past_key_values.is_initialized:
                past_key_values.initialize(batch, x.device, x.dtype)
            elif past_key_values.batch_size != batch:
                raise RuntimeError(
                    f"batch size changed from {past_key_values.batch_size} to {batch}; use a fresh cache"
                )
            if x.device != past_key_values.device:
                raise RuntimeError(f"cache device mismatch: {past_key_values.device} vs {x.device}")
            state = past_key_values.layer_state(layer_idx)
        else:
            state = torch.zeros(batch, self.num_heads, d, d, device=x.device, dtype=torch.float32)

        if (
            seq_len == 1
            and not self.training
            and not torch.is_grad_enabled()
            and can_use_triton_gdn_decode(q_raw)
        ):
            out_flat = triton_gdn_decode_step(
                q_raw, k_raw, v_raw,
                alpha_raw, beta_raw, gate_raw,
                self.out_norm.weight, state, self.out_norm.eps,
            )
            if past_key_values is not None:
                past_key_values.mark_pending(1)
            return self.o_proj(out_flat).to(x.dtype)

        if seq_len > 1 and can_use_triton_gdn_wy(q_raw, chunk_size=64):
            scan_dtype = (
                torch.get_autocast_dtype("cuda")
                if (x.is_cuda and torch.is_autocast_enabled("cuda"))
                else x.dtype
            )
            if scan_dtype not in (torch.float32, torch.bfloat16, torch.float16):
                scan_dtype = torch.float32
            W_nc, V_nc, QS_nc, KS_nc, QKD_nc, EXPG_nc = triton_gdn_wy_prep(
                q_raw, k_raw, v_raw, alpha_raw, beta_raw,
                chunk_size=64, scan_dtype=scan_dtype,
            )
            fused = triton_gdn_chunk_scan(
                W_nc, V_nc, QS_nc, KS_nc, QKD_nc, EXPG_nc,
                state.reshape(batch * self.num_heads, d, d),
            )
            if fused is not None:
                out_nc, S_bh = fused
                state = S_bh.reshape(batch, self.num_heads, d, d)
                if past_key_values is not None:
                    past_key_values.write_layer(layer_idx, state)
                    past_key_values.mark_pending(seq_len)
                out_flat = triton_gdn_out_norm_gate(
                    out_nc, gate_raw, self.out_norm.weight, self.out_norm.eps, scan_dtype,
                )
                return self.o_proj(out_flat).to(x.dtype)

        alpha = torch.sigmoid(alpha_raw.float())
        beta = torch.sigmoid(beta_raw.float())
        z = F.silu(gate_raw)
        q = F.normalize(q_raw.float(), dim=-1)
        k = F.normalize(k_raw.float(), dim=-1)
        v = v_raw.float()

        if seq_len == 1:
            o, state = self._forward_sequential(q, k, v, alpha, beta, state)
        else:
            o, state = _wy_chunkwise_delta_rule(q, k, v, alpha, beta, state, chunk_size=64)

        if past_key_values is not None:
            past_key_values.write_layer(layer_idx, state)
            past_key_values.mark_pending(seq_len)

        o = self.out_norm(o.to(x.dtype))
        o = (o * z.to(o.dtype)).reshape(batch, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(o).to(x.dtype)

    def extra_repr(self) -> str:
        return (f"hidden_size={self.hidden_size}, num_heads={self.num_heads}, "
                f"head_dim={self.head_dim}, gated_delta=WY-Eq.10-arXiv:2412.06464")


class RMSNorm2d(nn.Module):
    """Per-head RMSNorm over the head_dim axis (no bias), fp32 statistics."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fused = triton_rmsnorm(x, self.weight, self.eps)
        if fused is not None:
            return fused
        dtype = x.dtype
        x32 = x.float()
        rms = x32.pow(2).mean(dim=-1, keepdim=True)
        return (x32 * torch.rsqrt(rms + self.eps) * self.weight.float()).to(dtype)
