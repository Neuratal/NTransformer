# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Unit, numerical parity, and end-to-end engine tests for v2.2 speedups:

- Native sm_89+ FP8 E4M3 training (FP8Linear, fused FP8SwiGLU, bit-exact transposes).
- Vectorized MiniAdamW & Int8AdamW (single-tensor BPC, 1-launch multi-tensor, in-backward).
- Fused MoE bwd_dw + MiniAdamW epilogue (ga=1 & ga=2 parity).
- Universal fused triton_qkv_prep (without QK-norm).
- End-to-end ``neuratal.training.engine.train()`` + checkpoint save & resume.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from neuratal.config import NeuratalConfig
from neuratal.kernels.fp8 import (
    FP8Linear,
    enable_fp8_training,
    supports_fp8_training,
    triton_fp8_cast_and_transpose,
    triton_fp8_cast_only,
    triton_fp8_transpose_cast_only,
    triton_swiglu_bwd_to_fp8,
    triton_swiglu_fwd_to_fp8,
    update_fp8_scales,
)
from neuratal.kernels.qkv_prep import triton_qkv_prep
from neuratal.model.attention import RotaryEmbedding
from neuratal.model.mlp import SwiGLU
from neuratal.model.model import NeuratalModel
from neuratal.training.checkpoint import load_training_checkpoint
from neuratal.training.chunked_linear_ce import chunked_linear_cross_entropy
from neuratal.training.data import SyntheticTokenDataset
from neuratal.training.engine import TrainConfig, _head_out_proj_weight, train
from neuratal.training.optim import Int8AdamW, MiniAdamW, build_optimizer

_CUDA = torch.cuda.is_available()
_FP8 = _CUDA and supports_fp8_training()


def _tiny_dense_cfg(hidden: int = 256, inter: int = 512, layers: int = 2) -> NeuratalConfig:
    return NeuratalConfig(
        vocab_size=256,
        hidden_size=hidden,
        embedding_size=64,
        intermediate_size=inter,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        dtype="bfloat16" if _CUDA else "float32",
    )


def _tiny_moe_cfg(hidden: int = 256, inter: int = 256, experts: int = 4) -> NeuratalConfig:
    return NeuratalConfig(
        vocab_size=256,
        hidden_size=hidden,
        embedding_size=64,
        intermediate_size=inter,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=experts,
        num_experts_per_token=2,
        expert_hidden_dim=inter,
        moe_layer_indices=[0, 1],
        shared_expert=True,
        shared_expert_hidden_dim=inter,
        router_type="sigmoid_topk",
        router_load_balancing="aux_free",
        max_position_embeddings=128,
        tie_word_embeddings=True,
        dtype="bfloat16" if _CUDA else "float32",
    )


# ---------------------------------------------------------------------------
# 1. FP8 Kernels, FP8Linear, and Fused FP8SwiGLU
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _FP8, reason="requires sm_89+ CUDA GPU with Triton and torch._scaled_mm")
def test_fp8_transpose_kernels_bit_exact():
    """Verify zero SMEM-aliasing race across even and odd shapes for all 3 FP8 transpose kernels."""
    torch.manual_seed(0)
    for shape in [(256, 256), (512, 384), (300, 320), (1024, 512)]:
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 4.0
        gu = torch.randn((shape[0], shape[1] * 2), device="cuda", dtype=torch.bfloat16) * 2.0
        dy = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 2.0
        scale = torch.tensor([0.05], device="cuda", dtype=torch.float32)
        amax = torch.zeros(1, device="cuda", dtype=torch.float32)

        for _ in range(10):
            amax.zero_()
            y, yt = triton_fp8_cast_and_transpose(x, scale, amax)
            yt_only = triton_fp8_transpose_cast_only(x, scale)
            y_only = triton_fp8_cast_only(x, scale, torch.zeros_like(amax))
            assert torch.equal(y.t().view(torch.uint8), yt.view(torch.uint8))
            assert torch.equal(y.t().view(torch.uint8), yt_only.view(torch.uint8))
            assert torch.equal(y.view(torch.uint8), y_only.view(torch.uint8))
            assert abs(amax.item() - x.abs().max().float().item()) < 1e-2

            amax.zero_()
            af, aft = triton_swiglu_fwd_to_fp8(gu, scale, amax)
            assert torch.equal(af.t().view(torch.uint8), aft.view(torch.uint8))

            amax.zero_()
            df, dft = triton_swiglu_bwd_to_fp8(dy, gu, scale, amax)
            assert torch.equal(df.t().view(torch.uint8), dft.view(torch.uint8))


@pytest.mark.skipif(not _FP8, reason="requires sm_89+ CUDA GPU")
def test_fp8_linear_state_dict_and_swiglu_parity():
    torch.manual_seed(1)
    cfg = _tiny_dense_cfg(hidden=256, inter=512, layers=1)
    m_bf = SwiGLU(cfg).to(torch.bfloat16).cuda()
    m_f8 = copy.deepcopy(m_bf)
    ref_keys = list(m_bf.state_dict().keys())

    state = enable_fp8_training(m_f8)
    assert isinstance(m_f8.gate_up_proj, FP8Linear)
    assert isinstance(m_f8.down_proj, FP8Linear)
    assert list(m_f8.state_dict().keys()) == ref_keys

    x = torch.randn(4, 64, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    y_bf = m_bf(x)
    y_bf.backward(dy)

    x2 = x.detach().clone().requires_grad_(True)
    y_f8 = m_f8(x2)
    y_f8.backward(dy)
    state.update()

    assert ((y_f8 - y_bf).norm() / y_bf.norm()).item() < 0.12
    assert ((x2.grad - x.grad).norm() / x.grad.norm()).item() < 0.12
    assert ((m_f8.gate_up_proj.weight.grad - m_bf.gate_up_proj.weight.grad).norm()
            / m_bf.gate_up_proj.weight.grad.norm()).item() < 0.15
    assert ((m_f8.down_proj.weight.grad - m_bf.down_proj.weight.grad).norm()
            / m_bf.down_proj.weight.grad.norm()).item() < 0.15

    # Decode / eval 1-token fallback (m=1 not divisible by 16) works seamlessly
    m_bf.eval()
    m_f8.eval()
    with torch.no_grad():
        x_dec = torch.randn(1, 1, 256, device="cuda", dtype=torch.bfloat16)
        assert torch.allclose(m_f8(x_dec), m_bf(x_dec), atol=1e-3, rtol=1e-3)


# ---------------------------------------------------------------------------
# 2. MiniAdamW, Int8AdamW (vectorized, multi-tensor, in-backward), and CPU
# ---------------------------------------------------------------------------


def test_mini_adamw_adam_mini_group_split_and_cpu_step():
    cfg = _tiny_moe_cfg(hidden=128, inter=128, experts=2)
    cfg.dtype = "float32"
    m = NeuratalModel(cfg)
    opt = build_optimizer(m, name="adamw_mini", learning_rate=1e-3)
    assert isinstance(opt, MiniAdamW)
    elem_flags = [g.get("elementwise_v", False) for g in opt.param_groups]
    assert False in elem_flags and True in elem_flags

    # Verify embed_tokens & router landed in elementwise_v=True group
    elem_params = {id(p) for g in opt.param_groups if g.get("elementwise_v") for p in g["params"]}
    assert id(m.embed_tokens.embedding_weight) in elem_params
    assert id(m.layers[0].mlp.router.weight) in elem_params

    # Run a CPU optimization step and confirm weights move with finite values
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    w_before = m.layers[0].attn.qkv_proj.weight.detach().clone()
    h = m(x, output_hidden_only=True)
    loss, nt = chunked_linear_cross_entropy(h, y, _head_out_proj_weight(m), m.embed_tokens.embedding_weight)
    (loss / nt).backward()
    opt.step()
    assert torch.isfinite(m.layers[0].attn.qkv_proj.weight).all()
    assert not torch.equal(w_before, m.layers[0].attn.qkv_proj.weight)


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
@pytest.mark.parametrize("opt_name", ["adamw_mini", "adamw_int8"])
def test_vectorized_triton_optimizer_matches_cpu_and_in_backward(opt_name: str):
    torch.manual_seed(7)
    # Use 10 tensors so multi-tensor path (>=8) is exercised alongside single-tensor BPC path.
    ps_cpu = [torch.nn.Parameter(torch.randn(16, 128, dtype=torch.float32)) for _ in range(10)]
    ps_mt = [torch.nn.Parameter(p.detach().cuda()) for p in ps_cpu]
    ps_inbwd = [torch.nn.Parameter(p.detach().cuda()) for p in ps_cpu]

    cls = MiniAdamW if opt_name == "adamw_mini" else Int8AdamW
    o_cpu = cls(ps_cpu, lr=1e-2, weight_decay=0.1, block_size=128)
    o_mt = cls(ps_mt, lr=1e-2, weight_decay=0.1, block_size=128)
    o_inb = cls(ps_inbwd, lr=1e-2, weight_decay=0.1, block_size=128, step_in_backward=True)

    try:
        for _ in range(3):
            gs = [torch.randn_like(p) for p in ps_cpu]
            for p, g in zip(ps_cpu, gs):
                p.grad = g.clone()
            for p, g in zip(ps_mt, gs):
                p.grad = g.cuda()
            o_cpu.step()
            o_mt.step()

            o_inb.begin_in_backward_step(active=True, grad_clip=0.0)
            loss = sum((p * g.cuda()).sum() for p, g in zip(ps_inbwd, gs))
            loss.backward()
            o_inb.step()
            assert all(p.grad is None for p in ps_inbwd)

        for pc, pm, pi in zip(ps_cpu, ps_mt, ps_inbwd):
            assert (pc - pm.cpu()).abs().max().item() < 1e-4
            assert (pm - pi).abs().max().item() < 1e-4
    finally:
        o_inb.close()


# ---------------------------------------------------------------------------
# 3. Fused MoE bwd_dw + MiniAdamW parity (ga=1 & ga=2) and Int8AdamW in_bwd MoE
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
@pytest.mark.parametrize("ga", [1, 2])
def test_fused_moe_mini_adamw_in_backward_parity(ga: int):
    torch.manual_seed(11)
    cfg = _tiny_moe_cfg(hidden=256, inter=256, experts=4)
    m_ref = NeuratalModel(cfg).to(torch.bfloat16).cuda()
    m_fus = copy.deepcopy(m_ref)
    opt_ref = build_optimizer(m_ref, name="adamw_mini", learning_rate=1e-3, step_in_backward=False)
    opt_fus = build_optimizer(m_fus, name="adamw_mini", learning_rate=1e-3, step_in_backward=True)

    ow_r, ew_r = _head_out_proj_weight(m_ref), m_ref.embed_tokens.embedding_weight
    ow_f, ew_f = _head_out_proj_weight(m_fus), m_fus.embed_tokens.embedding_weight
    batches = [
        (torch.randint(0, cfg.vocab_size, (4, 64), device="cuda"),
         torch.randint(0, cfg.vocab_size, (4, 64), device="cuda"))
        for _ in range(ga)
    ]

    try:
        for _ in range(2):
            opt_ref.zero_grad(set_to_none=True)
            for mb, (x, y) in enumerate(batches):
                l, nt = chunked_linear_cross_entropy(m_ref(x, output_hidden_only=True), y, ow_r, ew_r)
                (l / (nt * ga)).backward()
            opt_ref.step()

            for mb, (x, y) in enumerate(batches):
                opt_fus.begin_in_backward_step(active=(mb == ga - 1), grad_clip=0.0)
                l, nt = chunked_linear_cross_entropy(m_fus(x, output_hidden_only=True), y, ow_f, ew_f)
                (l / (nt * ga)).backward()
            opt_fus.step()

        max_diff = max((p1 - p2).abs().max().item() for p1, p2 in zip(m_ref.parameters(), m_fus.parameters()))
        assert max_diff < 2e-3, f"Fused MoE MiniAdamW (ga={ga}) diverged: max_diff={max_diff}"
    finally:
        opt_fus.close()


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
def test_int8_adamw_in_backward_on_moe_no_crash():
    """Verify Int8AdamW(step_in_backward=True) does not activate MiniAdamW's fused MoE hook."""
    torch.manual_seed(13)
    cfg = _tiny_moe_cfg(hidden=256, inter=256, experts=4)
    m = NeuratalModel(cfg).to(torch.bfloat16).cuda()
    opt = build_optimizer(m, name="adamw_int8", learning_rate=1e-3, step_in_backward=True)
    x = torch.randint(0, cfg.vocab_size, (2, 32), device="cuda")
    y = torch.randint(0, cfg.vocab_size, (2, 32), device="cuda")
    try:
        opt.begin_in_backward_step(active=True, grad_clip=1.0)
        l, nt = chunked_linear_cross_entropy(
            m(x, output_hidden_only=True), y, _head_out_proj_weight(m), m.embed_tokens.embedding_weight
        )
        (l / nt).backward()
        opt.step()
        assert opt.last_in_backward_grad_norm() > 0.0
        assert all(p.grad is None for p in m.parameters())
    finally:
        opt.close()


# ---------------------------------------------------------------------------
# 4. Universal triton_qkv_prep (without QK-norm) parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
def test_universal_qkv_prep_without_qk_norm_parity():
    torch.manual_seed(3)
    cfg = _tiny_dense_cfg(hidden=256, inter=512, layers=1)
    B, T, H, KV, D = 4, 64, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    rope = RotaryEmbedding(cfg).cuda()
    cos, sin = rope._slice(torch.arange(T, device="cuda"))

    qkv1 = torch.randn(B, T, (H + 2 * KV) * D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qkv2 = qkv1.detach().clone().requires_grad_(True)
    dq = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16)
    dk = torch.randn(B, KV, T, D, device="cuda", dtype=torch.bfloat16)
    dv = torch.randn(B, KV, T, D, device="cuda", dtype=torch.bfloat16)

    q1, k1, v1 = torch.split(qkv1, [H * D, KV * D, KV * D], dim=-1)
    q1 = q1.reshape(B, T, H, D).transpose(1, 2)
    k1 = k1.reshape(B, T, KV, D).transpose(1, 2)
    v1 = v1.reshape(B, T, KV, D).transpose(1, 2)
    q1, k1 = rope.apply_rotary_pos_emb(q1, k1, cos, sin)
    torch.autograd.backward((q1, k1, v1), (dq, dk, dv))

    q2, k2, v2 = triton_qkv_prep(qkv2, cos, sin, num_heads=H, num_kv_heads=KV, head_dim=D, rotary_dim=D)
    torch.autograd.backward((q2, k2, v2), (dq, dk, dv))

    assert torch.allclose(q1, q2, atol=2e-2, rtol=1e-2)
    assert torch.allclose(k1, k2, atol=2e-2, rtol=1e-2)
    assert torch.allclose(v1, v2, atol=1e-3, rtol=1e-3)
    assert torch.allclose(qkv1.grad, qkv2.grad, atol=2e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# 5. End-to-End Engine Integration + Checkpoint Save & Resume
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _FP8, reason="requires sm_89+ CUDA GPU")
def test_engine_train_fp8_mini_in_bwd_and_resume(tmp_path: Path):
    cfg = _tiny_dense_cfg(hidden=256, inter=512, layers=2)
    ds = SyntheticTokenDataset(num_sequences=64, sequence_length=64, vocab_size=cfg.vocab_size, seed=0)
    out_dir = tmp_path / "dense_fp8_run"

    m = NeuratalModel(cfg).to(torch.bfloat16)
    tcfg = TrainConfig(
        batch_size=4,
        sequence_length=64,
        learning_rate=1e-3,
        warmup_steps=2,
        gradient_accumulation_steps=1,
        optimizer="adamw_mini",
        step_in_backward=True,
        precision="bfloat16",
        fp8=True,
        log_every_steps=1,
        eval_every_steps=100,
        checkpoint_every_steps=100,
        save_final_checkpoint=True,
        max_steps=4,
        out_dir=str(out_dir),
        device="cuda",
    )
    m, hist1 = train(m, ds, None, tcfg, max_steps=4)
    assert any(h.get("step") == 4 and h.get("final") for h in hist1)
    step_logs = [h for h in hist1 if "main_loss" in h]
    assert len(step_logs) == 4
    assert all(h["grad_norm"] > 0.0 for h in step_logs)

    # Resume from ckpt-final to step 7 and verify clean continuation
    ckpt_dir = out_dir / "ckpt-final"
    m_res, meta = load_training_checkpoint(ckpt_dir, map_location="cpu")
    assert meta["global_step"] == 4
    m_res = m_res.to(torch.bfloat16)
    tcfg2 = copy.deepcopy(tcfg)
    tcfg2.max_steps = 7
    m_res, hist2 = train(m_res, ds, None, tcfg2, max_steps=7, resume_from=str(ckpt_dir))
    assert any(h.get("step") == 7 and h.get("final") for h in hist2)


@pytest.mark.skipif(not _FP8, reason="requires sm_89+ CUDA GPU")
def test_engine_train_moe_fp8_mini_in_bwd_and_muon_pe(tmp_path: Path):
    # MoE with FP8 + Fused MoE bwd_dw+MiniAdamW (ga=1)
    cfg_moe = _tiny_moe_cfg(hidden=256, inter=256, experts=4)
    ds = SyntheticTokenDataset(num_sequences=64, sequence_length=64, vocab_size=cfg_moe.vocab_size, seed=1)
    m_moe = NeuratalModel(cfg_moe).to(torch.bfloat16)
    tcfg_moe = TrainConfig(
        batch_size=4,
        sequence_length=64,
        learning_rate=1e-3,
        warmup_steps=1,
        gradient_accumulation_steps=1,
        optimizer="adamw_mini",
        step_in_backward=True,
        precision="bfloat16",
        fp8=True,
        log_every_steps=1,
        eval_every_steps=100,
        checkpoint_every_steps=100,
        max_steps=3,
        out_dir=str(tmp_path / "moe_fp8_run"),
        device="cuda",
    )
    _, h_moe = train(m_moe, ds, None, tcfg_moe, max_steps=3)
    assert any(h.get("step") == 3 and h.get("final") for h in h_moe)

    # Dense with FP8 + muon_pe(4)
    cfg_d = _tiny_dense_cfg(hidden=256, inter=512, layers=2)
    m_d = NeuratalModel(cfg_d).to(torch.bfloat16)
    tcfg_d = TrainConfig(
        batch_size=4,
        sequence_length=64,
        learning_rate=3e-3,
        warmup_steps=1,
        gradient_accumulation_steps=1,
        optimizer="muon_pe",
        muon_ns_steps=4,
        precision="bfloat16",
        fp8=True,
        log_every_steps=1,
        eval_every_steps=100,
        checkpoint_every_steps=100,
        max_steps=3,
        out_dir=str(tmp_path / "dense_muon_pe_fp8"),
        device="cuda",
    )
    _, h_d = train(m_d, ds, None, tcfg_d, max_steps=3)
    assert any(h.get("step") == 3 and h.get("final") for h in h_d)


@pytest.mark.skipif(not _FP8, reason="requires sm_89+ CUDA GPU")
def test_fp8_zero_copy_padded_cast_and_coarse_moe_parity():
    """Verify zero-copy in-kernel pad_to=16 FP8 cast and coarse E<=8 FP8SwiGLU MoE dispatch."""
    from neuratal.model.moe import MoEFFN

    torch.manual_seed(21)
    for M, K in [(301, 256), (513, 512), (256, 256)]:
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 3.0
        sc = torch.tensor([0.05], device="cuda", dtype=torch.float32)
        am = torch.zeros(1, device="cuda", dtype=torch.float32)
        y, yt = triton_fp8_cast_and_transpose(x, sc, am, pad_to=16)
        M_pad = ((M + 15) // 16) * 16
        assert y.shape == (M_pad, K) and yt.shape == (K, M_pad)
        assert torch.equal(y.t().view(torch.uint8), yt.view(torch.uint8))
        if M_pad > M:
            assert (y[M:].float() == 0.0).all()
            assert (yt[:, M:].float() == 0.0).all()
        assert abs(am.item() - x.abs().max().float().item()) < 1e-2

    cfg = NeuratalConfig(
        vocab_size=256,
        hidden_size=256,
        embedding_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_token=2,
        expert_hidden_dim=512,
        shared_expert=True,
        shared_expert_hidden_dim=256,
        router_type="sigmoid_topk",
        router_load_balancing="aux_free",
        dtype="bfloat16",
    )
    m_bf = MoEFFN(cfg).to(torch.bfloat16).cuda()
    m_f8 = copy.deepcopy(m_bf)
    state = enable_fp8_training(m_f8, fp8_moe_max_experts=8)
    assert isinstance(m_f8.experts[0].gate_up_proj, FP8Linear)
    assert list(m_f8.state_dict().keys()) == list(m_bf.state_dict().keys())

    # 8 * 301 * 2 = 4816 >= 4 * 1024 -> exercises use_fp8_experts=True with odd per-expert counts
    x1 = torch.randn(8, 301, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    dy = torch.randn_like(x1)
    y1, _ = m_bf(x1)
    y1.backward(dy)
    y2, _ = m_f8(x2)
    y2.backward(dy)
    state.update()

    assert ((y1 - y2).norm() / y1.norm()).item() < 0.12
    assert ((x1.grad - x2.grad).norm() / x1.grad.norm()).item() < 0.12
    for a, b in zip(m_bf.experts.parameters(), m_f8.experts.parameters()):
        assert ((a.grad - b.grad).norm() / a.grad.norm().clamp_min(1e-6)).item() < 0.15

    # Small eval/decode input falls back cleanly without error
    m_bf.eval()
    m_f8.eval()
    with torch.no_grad():
        x_dec = torch.randn(1, 1, 256, device="cuda", dtype=torch.bfloat16)
        y_dec_bf, _ = m_bf(x_dec)
        y_dec_f8, _ = m_f8(x_dec)
        assert torch.allclose(y_dec_f8, y_dec_bf, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
def test_muon_bf16_momentum_and_chunked_bucket_parity():
    """Verify BF16 momentum + chunked NS buckets match FP32 momentum and handle mixed-dtype resume."""
    from neuratal.training.optim import MuonAdamW

    torch.manual_seed(33)
    cfg = _tiny_moe_cfg(hidden=256, inter=256, experts=4)
    m_f32 = NeuratalModel(cfg).to(torch.bfloat16).cuda()
    m_bf = copy.deepcopy(m_f32)
    o_f32 = build_optimizer(
        m_f32, name="muon_pe", learning_rate=1e-3, muon_ns_steps=4, muon_momentum_dtype="float32"
    )
    o_bf = build_optimizer(
        m_bf, name="muon_pe", learning_rate=1e-3, muon_ns_steps=4, muon_momentum_dtype="bfloat16"
    )
    # Force multi-chunk bucket slicing even on tiny test weights
    for g in o_bf.param_groups:
        if g.get("kind") == "muon":
            g["max_bucket_elems"] = 100_000

    for _ in range(4):
        gs = [torch.randn_like(p) * 0.05 for p in m_f32.parameters()]
        for p1, p2, g in zip(m_f32.parameters(), m_bf.parameters(), gs):
            p1.grad = g.clone()
            p2.grad = g.clone()
        o_f32.step()
        o_bf.step()

    muon_p = m_bf.layers[0].attn.qkv_proj.weight
    assert o_bf.state[muon_p]["momentum_buffer"].dtype == torch.bfloat16
    assert o_f32.state[m_f32.layers[0].attn.qkv_proj.weight]["momentum_buffer"].dtype == torch.float32
    max_diff = max((p1 - p2).abs().max().item() for p1, p2 in zip(m_f32.parameters(), m_bf.parameters()))
    assert max_diff < 5e-3

    # Simulate resuming an older checkpoint containing float32 momentum buffers inside an auto/bf16 optimizer
    o_bf.state[muon_p]["momentum_buffer"] = o_bf.state[muon_p]["momentum_buffer"].float()
    for p in m_bf.parameters():
        p.grad = torch.randn_like(p) * 0.05
    o_bf.step()
    assert torch.isfinite(muon_p).all()
