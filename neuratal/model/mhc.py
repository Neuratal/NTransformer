# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Manifold-Constrained Hyper-Connections (mHC, DeepSeek-style).

Expands the residual highway into ``n`` parallel streams ``X: [B, T, n, D]``
and constrains the stream-mixing matrix ``H_res`` onto the Birkhoff polytope
(doubly stochastic matrices via log-domain Sinkhorn-Knopp) so spectral norms
remain <= 1 and multi-stream routing never amplifies gradients across depth.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from neuratal.kernels.mhc_fused import (
    triton_mhc_coeffs,
    triton_mhc_post,
    triton_mhc_pre,
    triton_mhc_pre_rmsnorm,
    triton_mhc_summary_norm,
)
from neuratal.kernels.sinkhorn import triton_sinkhorn_knopp
from neuratal.model.normalization import RMSNorm


def sinkhorn_knopp(logits: torch.Tensor, iters: int = 10) -> torch.Tensor:
    """Project ``[..., n, n]`` onto the Birkhoff polytope via log-domain Sinkhorn-Knopp."""
    fused = triton_sinkhorn_knopp(logits, iters=iters)
    if fused is not None:
        return fused
    log_p = logits.float()
    for _ in range(iters):
        log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
        log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
    return torch.exp(log_p)


class MHCSublayer(nn.Module):
    """Wrap one residual branch (attention or MLP) with mHC routing over ``n`` streams."""

    def __init__(self, hidden_size: int, num_streams: int, sinkhorn_iters: int = 10, eps: float = 1e-5):
        super().__init__()
        if num_streams < 2:
            raise ValueError(f"MHCSublayer requires num_streams >= 2, got {num_streams}")
        self.hidden_size = hidden_size
        self.num_streams = num_streams
        self.sinkhorn_iters = sinkhorn_iters

        self.summary_norm = RMSNorm(hidden_size, eps=eps)
        out_dim = 2 * num_streams + num_streams * num_streams
        self.proj = nn.Linear(hidden_size, out_dim, bias=False)
        nn.init.zeros_(self.proj.weight)

        self.b_pre = nn.Parameter(torch.zeros(num_streams))
        self.b_post = nn.Parameter(torch.zeros(num_streams))
        # Initialize b_res strongly diagonal so Sinkhorn(b_res) ~ Identity at step 0
        init_res = torch.full((num_streams, num_streams), -4.0)
        init_res.fill_diagonal_(4.0)
        self.b_res = nn.Parameter(init_res)

    def _compute_coeffs(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # streams: [B, T, n, D]
        n = self.num_streams
        summary = triton_mhc_summary_norm(streams, self.summary_norm.weight, self.summary_norm.eps)
        if summary is None:
            summary = self.summary_norm(streams.mean(dim=-2))  # [B, T, D]
        raw = self.proj(summary)
        fused_c = triton_mhc_coeffs(raw, self.b_pre, self.b_post, self.b_res, n, self.sinkhorn_iters)
        if fused_c is not None:
            return fused_c
        raw_f = raw.float()
        pre_raw, post_raw, res_raw = torch.split(raw_f, [n, n, n * n], dim=-1)

        h_pre = torch.softmax(pre_raw + self.b_pre.float(), dim=-1)          # [B, T, n], sum=1
        h_post = 2.0 * torch.sigmoid(post_raw + self.b_post.float())         # [B, T, n], ~1 at init
        res_logits = res_raw.view(*streams.shape[:2], n, n) + self.b_res.float()
        h_res = sinkhorn_knopp(res_logits, iters=self.sinkhorn_iters)        # [B, T, n, n], doubly stochastic
        return h_pre, h_post, h_res

    def pre(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mix ``streams [B, T, n, D]`` into sublayer input ``[B, T, D]`` and return ``(sub_in, h_post, h_res)``."""
        h_pre, h_post, h_res = self._compute_coeffs(streams)
        fused = triton_mhc_pre(streams, h_pre)
        if fused is not None:
            return fused, h_post, h_res
        sub_in = torch.matmul(h_pre.to(streams.dtype).unsqueeze(-2), streams).squeeze(-2)
        return sub_in, h_post, h_res

    def pre_norm(
        self, streams: torch.Tensor, norm: RMSNorm
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused ``norm(pre(streams))`` returning ``(normed_sub_in, h_post, h_res)``."""
        h_pre, h_post, h_res = self._compute_coeffs(streams)
        fused = triton_mhc_pre_rmsnorm(streams, h_pre, norm.weight, norm.eps)
        if fused is not None:
            return fused, h_post, h_res
        sub_in = triton_mhc_pre(streams, h_pre)
        if sub_in is None:
            sub_in = torch.matmul(h_pre.to(streams.dtype).unsqueeze(-2), streams).squeeze(-2)
        return norm(sub_in), h_post, h_res

    def post(
        self,
        streams: torch.Tensor,
        sub_out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
    ) -> torch.Tensor:
        """Mix residual streams via ``h_res`` and scatter ``sub_out`` back via ``h_post``."""
        fused = triton_mhc_post(streams, sub_out, h_post, h_res)
        if fused is not None:
            return fused
        dt = streams.dtype
        mixed = torch.matmul(h_res.to(dt), streams)
        added = h_post.to(dt).unsqueeze(-1) * sub_out.to(dt).unsqueeze(-2)
        return mixed + added
