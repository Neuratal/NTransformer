# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Parity and safety regression tests for optimized Triton kernels and training fast paths."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F

from neuratal.config import NeuratalConfig
from neuratal.kernels.decode_gemv import (
    triton_bf16_gate_up_swiglu_gemv,
    triton_bf16_gemv,
    triton_moe_decode_router_topk,
    triton_w8a16_gate_up_swiglu_gemv,
)
from neuratal.kernels.fused_linear_ce import triton_chunked_linear_cross_entropy
from neuratal.kernels.gdn_chunk import triton_gdn_chunk_scan
from neuratal.kernels.gdn_wy import triton_gdn_out_norm_gate, triton_gdn_wy_prep
from neuratal.kernels.mhc_fused import (
    triton_mhc_coeffs,
    triton_mhc_pre_rmsnorm,
    triton_mhc_summary_norm,
)
from neuratal.kernels.moe_grouped import (
    moe_inplace_grad_accum,
    triton_moe_gather,
    triton_moe_inv_perm,
    triton_moe_weighted_combine,
)
from neuratal.kernels.muon_fused import triton_ns5_short_first
from neuratal.kernels.qkv_prep import triton_qkv_decode_kv_write, triton_qkv_prep
from neuratal.kernels.rmsnorm import triton_fused_add_rmsnorm, triton_rmsnorm
from neuratal.model.gated_delta_net import _wy_chunkwise_delta_rule
from neuratal.model.mhc import sinkhorn_knopp
from neuratal.model.mlp import SwiGLU
from neuratal.model.moe import MoEFFN
from neuratal.model.quant import Int8Linear

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).abs().max() / bf.abs().max().clamp_min(1e-5))


def test_cce_v2_factorized_and_full_width_parity():
    torch.manual_seed(0)
    for F_dim, V, cap, zl, gs in [
        (64, 4111, 30.0, 0.0, 1.0),
        (64, 4096, None, 1e-4, -0.5),
        (256, 2048, None, 0.0, 1.0),
    ]:
        h0 = torch.randn((512, F_dim), device="cuda", dtype=torch.bfloat16)
        e0 = torch.randn((V, F_dim), device="cuda", dtype=torch.bfloat16) * 0.05
        tgt = torch.randint(0, V, (512,), device="cuda")

        hr = h0.float().clone().requires_grad_(True)
        er = e0.float().clone().requires_grad_(True)
        logits = hr @ er.t()
        if cap is not None:
            logits = cap * torch.tanh(logits / cap)
        loss_r = F.cross_entropy(logits, tgt, reduction="sum")
        if zl > 0:
            loss_r = loss_r + zl * torch.logsumexp(logits, dim=-1).pow(2).sum()
        (loss_r * gs).backward()

        ht = h0.clone().requires_grad_(True)
        et = e0.clone().requires_grad_(True)
        loss_t = triton_chunked_linear_cross_entropy(
            ht.unsqueeze(0), tgt.unsqueeze(0), None, et, softcap=cap, z_loss_coef=zl
        )
        (loss_t * gs).backward()

        assert abs(loss_t.item() - loss_r.item()) / max(abs(loss_r.item()), 1e-5) < 5e-4
        assert _rel_err(ht.grad, hr.grad) < 2e-2
        assert _rel_err(et.grad, er.grad) < 2e-2


def test_muon_ns5_short_first_matches_reference():
    torch.manual_seed(0)
    a, b, c = 3.4445, -4.7750, 2.0315
    for shape in [(4, 64, 128), (2, 128, 128)]:
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        x_ref = (x.float() / (x.float().norm(dim=(-2, -1), keepdim=True) + 1e-7)).to(torch.bfloat16)
        for _ in range(5):
            A = torch.bmm(x_ref, x_ref.transpose(-1, -2))
            B = torch.baddbmm(A, A, A, beta=b, alpha=c)
            x_ref = torch.baddbmm(x_ref, B, x_ref, beta=a, alpha=1.0)
        x_opt = triton_ns5_short_first(x.clone())
        assert _rel_err(x_opt, x_ref) < 3e-2


def test_moe_zero_atomic_permute_and_inplace_grad_accum():
    torch.manual_seed(1)
    cfg = NeuratalConfig(
        hidden_size=128, num_attention_heads=4, num_key_value_heads=2,
        num_hidden_layers=2, vocab_size=256, intermediate_size=256,
        num_experts=8, num_experts_per_token=2, expert_hidden_dim=192,
        router_type="sigmoid_topk", router_load_balancing="aux_free",
    )
    m_ref = MoEFFN(cfg).to(device="cuda", dtype=torch.float32)
    m_opt = copy.deepcopy(m_ref)
    xs = [torch.randn((2, 64, 128), device="cuda", dtype=torch.float32) for _ in range(3)]

    m_ref.zero_grad(set_to_none=True)
    for x in xs:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, _ = m_ref(x, compute_aux=True)
            loss = y.float().pow(2).mean() / 3.0
        loss.backward()

    m_opt.zero_grad(set_to_none=True)
    for mi, x in enumerate(xs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, _ = m_opt(x, compute_aux=True)
            loss = y.float().pow(2).mean() / 3.0
        with moe_inplace_grad_accum(mi > 0):
            loss.backward()

    for (_, p1), (_, p2) in zip(m_ref.named_parameters(), m_opt.named_parameters()):
        assert _rel_err(p1.grad, p2.grad) < 1e-6

    # Verify backward hooks force safe fallback
    fired = [0]
    h = m_opt.experts[0].gate_up_proj.weight.register_hook(
        lambda g: (fired.__setitem__(0, fired[0] + 1), g)[1]
    )
    m_opt.zero_grad(set_to_none=True)
    for mi, x in enumerate(xs[:2]):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, _ = m_opt(x, compute_aux=True)
            loss = y.float().pow(2).mean() * 0.5
        with moe_inplace_grad_accum(mi > 0):
            loss.backward()
    h.remove()
    assert fired[0] == 2


def test_qkv_prep_and_decode_kv_write_parity():
    torch.manual_seed(2)
    B, T, HQ, HK, D, R = 2, 65, 6, 2, 64, 32
    qkv0 = torch.randn((B, T, (HQ + 2 * HK) * D), device="cuda", dtype=torch.float32)
    freqs = torch.randn((T, R // 2), device="cuda", dtype=torch.float32)
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).view(1, 1, T, R)
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).view(1, 1, T, R)
    qw0 = torch.randn((D,), device="cuda", dtype=torch.float32)
    kw0 = torch.randn((D,), device="cuda", dtype=torch.float32)
    v00 = torch.randn((B, HK, T, D), device="cuda", dtype=torch.float32)
    vl0 = torch.randn((HK,), device="cuda", dtype=torch.float32)
    gq = torch.randn((B, HQ, T, D), device="cuda", dtype=torch.float32)
    gk = torch.randn((B, HK, T, D), device="cuda", dtype=torch.float32)
    gv = torch.randn((B, HK, T, D), device="cuda", dtype=torch.float32)

    qkv_r, qw_r, kw_r, v0_r, vl_r = [t.clone().requires_grad_(True) for t in (qkv0, qw0, kw0, v00, vl0)]
    qr, kr, vr = torch.split(qkv_r, [HQ * D, HK * D, HK * D], dim=-1)
    qr = triton_rmsnorm(qr.reshape(B, T, HQ, D).transpose(1, 2), qw_r, 1e-5)
    kr = triton_rmsnorm(kr.reshape(B, T, HK, D).transpose(1, 2), kw_r, 1e-5)
    vr = vr.reshape(B, T, HK, D).transpose(1, 2)
    g = torch.sigmoid(vl_r).view(1, -1, 1, 1)
    vr = (1.0 - g) * vr + g * v0_r
    def _rope(x):
        xr, xp = x[..., :R], x[..., R:]
        h = R // 2
        return torch.cat((xr * cos + torch.cat((-xr[..., h:], xr[..., :h]), dim=-1) * sin, xp), dim=-1)
    qr, kr = _rope(qr), _rope(kr)
    ((qr * gq).sum() + (kr * gk).sum() + (vr * gv).sum()).backward()

    qkv_t, qw_t, kw_t, v0_t, vl_t = [t.clone().requires_grad_(True) for t in (qkv0, qw0, kw0, v00, vl0)]
    qt, kt, vt = triton_qkv_prep(
        qkv_t, cos, sin, num_heads=HQ, num_kv_heads=HK, head_dim=D, rotary_dim=R,
        q_norm_w=qw_t, k_norm_w=kw_t, rms_eps=1e-5, v0=v0_t, v_res_logit=vl_t,
    )
    ((qt * gq).sum() + (kt * gk).sum() + (vt * gv).sum()).backward()

    for a, b in [
        (qt, qr), (kt, kr), (vt, vr),
        (qkv_t.grad, qkv_r.grad), (qw_t.grad, qw_r.grad), (kw_t.grad, kw_r.grad),
        (v0_t.grad, v0_r.grad), (vl_t.grad, vl_r.grad),
    ]:
        assert _rel_err(a, b) < 1e-5

    # Single-token fused decode KV write (BF16 & INT8)
    with torch.no_grad():
        qkv1 = qkv0[:1, :1].bfloat16()
        cos1, sin1 = cos[:, :, :1], sin[:, :, :1]
        v01 = v00[:1, :, :1].bfloat16()
        q_ref, k_ref, v_ref = triton_qkv_prep(
            qkv1, cos1, sin1, num_heads=HQ, num_kv_heads=HK, head_dim=D, rotary_dim=R,
            q_norm_w=qw0.bfloat16(), k_norm_w=kw0.bfloat16(), rms_eps=1e-5,
            v0=v01, v_res_logit=vl0,
        )
        kc = torch.zeros((1, HK, 16, D), device="cuda", dtype=torch.bfloat16)
        vc = torch.zeros((1, HK, 16, D), device="cuda", dtype=torch.bfloat16)
        q_dec, _ = triton_qkv_decode_kv_write(
            qkv1, cos1, sin1, kc, vc,
            num_heads=HQ, num_kv_heads=HK, head_dim=D, rotary_dim=R,
            start_pos=5, q_norm_w=qw0.bfloat16(), k_norm_w=kw0.bfloat16(),
            rms_eps=1e-5, v0=v01, v_res_logit=vl0,
        )
        assert torch.equal(q_dec, q_ref)
        assert torch.equal(kc[:, :, 5:6], k_ref)
        assert torch.equal(vc[:, :, 5:6], v_ref)


def test_gdn_wy_schur_and_mhc_fused_parity():
    torch.manual_seed(3)
    B, T, H, d = 2, 70, 4, 64
    q0 = torch.randn((B, T, H, d), device="cuda")
    k0 = torch.randn((B, T, H, d), device="cuda")
    v0 = torch.randn((B, T, H, d), device="cuda")
    a0 = torch.randn((B, T, H), device="cuda")
    b0 = torch.randn((B, T, H), device="cuda")
    g0 = torch.randn((B, T, H, d), device="cuda")
    nw0 = torch.randn((d,), device="cuda")
    s0 = torch.randn((B, H, d, d), device="cuda") * 0.1
    dout = torch.randn((B, T, H * d), device="cuda")

    qr, kr, vr, ar, br, gr, nwr, sr = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, b0, g0, nw0, s0)]
    o_r, sf_r = _wy_chunkwise_delta_rule(
        F.normalize(qr, dim=-1), F.normalize(kr, dim=-1), vr, torch.sigmoid(ar), torch.sigmoid(br), sr, chunk_size=64
    )
    out_r = (triton_rmsnorm(o_r, nwr, 1e-5) * F.silu(gr)).reshape(B, T, H * d)
    (out_r * dout).sum().backward()

    qt, kt, vt, at, bt, gt, nwt, st = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, b0, g0, nw0, s0)]
    W, V, QS, KS, QKD, EXPG = triton_gdn_wy_prep(qt, kt, vt, at, bt, chunk_size=64, scan_dtype=torch.float32)
    out_nc, sf_bh = triton_gdn_chunk_scan(W, V, QS, KS, QKD, EXPG, st.reshape(B * H, d, d))
    out_t = triton_gdn_out_norm_gate(out_nc, gt, nwt, 1e-5, torch.float32)
    (out_t * dout).sum().backward()

    for a, b in [
        (out_t, out_r), (sf_bh.reshape(B, H, d, d), sf_r),
        (qt.grad, qr.grad), (kt.grad, kr.grad), (vt.grad, vr.grad),
        (at.grad, ar.grad), (bt.grad, br.grad), (gt.grad, gr.grad),
        (nwt.grad, nwr.grad), (st.grad, sr.grad),
    ]:
        assert _rel_err(a, b) < 2e-5

    # Fused mHC summary_norm + coeffs + pre_rmsnorm
    N, D = 4, 256
    ms = torch.randn((2, 32, N, D), device="cuda")
    mw = torch.randn((D,), device="cuda")
    mraw = torch.randn((2, 32, 2 * N + N * N), device="cuda")
    bp, bpo, br = torch.randn((N,), device="cuda"), torch.randn((N,), device="cuda"), torch.randn((N, N), device="cuda")
    sum_t = triton_mhc_summary_norm(ms, mw, 1e-5)
    sum_r = triton_rmsnorm(ms.mean(dim=-2), mw, 1e-5)
    assert _rel_err(sum_t, sum_r) < 1e-5
    hp_t, hpo_t, hr_t = triton_mhc_coeffs(mraw, bp, bpo, br, N, 10)
    p1, p2, p3 = torch.split(mraw, [N, N, N * N], dim=-1)
    assert _rel_err(hp_t, torch.softmax(p1 + bp, dim=-1)) < 1e-5
    assert _rel_err(hpo_t, 2.0 * torch.sigmoid(p2 + bpo)) < 1e-5
    assert _rel_err(hr_t, sinkhorn_knopp(p3.view(2, 32, N, N) + br, iters=10)) < 1e-5
    pre_t = triton_mhc_pre_rmsnorm(ms, hp_t, mw, 1e-5)
    pre_r = triton_rmsnorm(torch.matmul(hp_t.unsqueeze(-2), ms).squeeze(-2), mw, 1e-5)
    assert _rel_err(pre_t, pre_r) < 1e-5


def test_decode_gemv_and_moe_router_and_elastic_slice_parity():
    torch.manual_seed(4)
    x = torch.randn((1, 1, 640), device="cuda", dtype=torch.bfloat16)
    w_emb = torch.randn((16384, 64), device="cuda", dtype=torch.bfloat16)
    xh = torch.randn((1, 1, 64), device="cuda", dtype=torch.bfloat16)
    y_g = triton_bf16_gemv(xh, w_emb, softcap=30.0)
    y_r = (30.0 * torch.tanh((xh.float() @ w_emb.float().t()) / 30.0)).bfloat16()
    assert _rel_err(y_g, y_r) < 2e-2

    cfg = NeuratalConfig(
        hidden_size=640, intermediate_size=1728, num_attention_heads=10,
        num_key_value_heads=2, num_hidden_layers=1, vocab_size=256,
    )
    mlp = SwiGLU(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    mlp._slice_intermediate = 864
    with torch.no_grad():
        y_opt = mlp(x)
        w_gu = mlp.gate_up_proj.weight
        y_ref = F.linear(F.silu(F.linear(x, w_gu[:864])) * F.linear(x, w_gu[1728 : 1728 + 864]), mlp.down_proj.weight[:, :864])
        assert _rel_err(y_opt, y_ref) < 2e-2

    # W8A16 fused gate_up + SwiGLU
    q_gu = Int8Linear.from_linear(mlp.gate_up_proj)
    with torch.no_grad():
        a_opt = triton_w8a16_gate_up_swiglu_gemv(x, q_gu.weight_int8, q_gu.weight_scale, intermediate_eff=1728, intermediate_full=1728)
        g_ref, u_ref = q_gu(x).chunk(2, dim=-1)
        a_ref = F.silu(g_ref) * u_ref
        assert _rel_err(a_opt, a_ref) < 2e-2

    # 1-CTA MoE decode router + topk
    xr = torch.randn((1, 384), device="cuda", dtype=torch.bfloat16)
    rw = torch.randn((36, 384), device="cuda", dtype=torch.bfloat16)
    rb = torch.randn((36,), device="cuda", dtype=torch.float32)
    ti, tw = triton_moe_decode_router_topk(xr, rw, E_eff=36, k_eff=2, router_type="sigmoid_topk", expert_bias=rb)
    probs = torch.sigmoid(F.linear(xr.float(), rw.float()))
    _, ri = torch.topk(probs + rb.unsqueeze(0), 2, dim=-1)
    rw_ref = torch.gather(probs, dim=-1, index=ri)
    rw_ref = rw_ref / rw_ref.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    assert torch.equal(ti, ri[0])
    assert _rel_err(tw, rw_ref[0]) < 1e-5
