# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Optimizers and LR schedules — Fused AdamW, MuonAdamW, Int8AdamW, SGD, Cosine & WSD."""

from __future__ import annotations

import math
from typing import Any

import torch

from neuratal.kernels.int8_adamw import (
    _HAS_TRITON as _INT8_HAS_TRITON,
    triton_int8_adamw_multi_tensor,
    triton_int8_adamw_step,
    triton_int8_adamw_step_fast,
)
from neuratal.kernels.mini_adamw import (
    _HAS_TRITON as _MINI_HAS_TRITON,
    triton_mini_adamw_multi_tensor,
    triton_mini_adamw_step_fast,
)
from neuratal.kernels.moe_grouped import set_active_fused_moe_optimizer
from neuratal.kernels.muon_fused import (
    can_use_triton_muon,
    triton_muon_apply_bucket,
    triton_muon_prep_bucket,
    triton_ns5_short_first,
)


# ---------------------------------------------------------------------
# Newton-Schulz orthogonalization for Muon (Keller Jordan et al. / Moonlight)
# ---------------------------------------------------------------------
def _ns5_prealloc_short_first(
    X: torch.Tensor,
    steps: int = 5,
    *,
    norm_sq: torch.Tensor | None = None,
    ortho_method: str = "newton_schulz",
) -> torch.Tensor:
    """Zero-copy polar-factor iterations on contiguous short-side-first ``[B, M, N]`` (``M <= N``)."""
    return triton_ns5_short_first(X, steps=steps, norm_sq=norm_sq, ortho_method=ortho_method)


def _zeropower_via_newtonschulz5_batched(
    G: torch.Tensor, steps: int = 5, *, ortho_method: str = "newton_schulz"
) -> torch.Tensor:
    """Batched quintic polar-factor orthogonalization for ``G`` of shape ``[B, M, N]``."""
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G if G.dtype == work_dtype else G.to(work_dtype)
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(1, 2).contiguous()
    elif not X.is_contiguous():
        X = X.contiguous()
    X = _ns5_prealloc_short_first(X, steps=steps, ortho_method=ortho_method)
    if transposed:
        X = X.transpose(1, 2)
    return X


class MuonAdamW(torch.optim.Optimizer):
    """Hybrid Muon + AdamW optimizer.

    * 2-D hidden matrix weights (attention, MLP, GDN, experts) use Nesterov
      momentum + 5-step Newton-Schulz orthogonalization with Moonlight RMS
      scaling ``0.2 * sqrt(max(m, n))`` and decoupled weight decay.
    * Embeddings, output projections, MoE routers, and 1-D parameters (norms,
      biases) use standard decoupled AdamW.
    """

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        ortho_method: str = "newton_schulz",
        neuron_norm: bool = False,
        neuron_beta2: float = 0.95,
        momentum_dtype: str = "auto",
        max_bucket_elems: int = 36_000_000,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ):
        if ortho_method not in ("newton_schulz", "polar_express"):
            raise ValueError(
                f"ortho_method must be 'newton_schulz' or 'polar_express', got {ortho_method!r}"
            )
        if momentum_dtype not in ("auto", "bfloat16", "bf16", "float32", "fp32"):
            raise ValueError(
                f"momentum_dtype must be 'auto', 'bfloat16', or 'float32', got {momentum_dtype!r}"
            )
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            ortho_method=ortho_method,
            neuron_norm=neuron_norm,
            neuron_beta2=neuron_beta2,
            momentum_dtype=momentum_dtype,
            max_bucket_elems=int(max_bucket_elems),
            betas=betas,
            eps=eps,
            kind="adamw",
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None, *, grad_scale: float = 1.0):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        g_scale = float(grad_scale)
        has_gscale = g_scale != 1.0
        for group in self.param_groups:
            kind = group.get("kind", "adamw")
            lr = group["lr"]
            wd = group["weight_decay"]

            if kind == "muon":
                mom = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]
                ortho_method = group.get("ortho_method", "newton_schulz")
                neuron_norm = bool(group.get("neuron_norm", False))
                neuron_beta2 = float(group.get("neuron_beta2", 0.95))
                mom_dtype_opt = group.get("momentum_dtype", "auto")
                max_bucket_elems = max(1, int(group.get("max_bucket_elems", 36_000_000)))
                # Bucket by (shape, device, p.dtype, g.dtype, buf.dtype) so fused Triton prep/apply
                # and zero-copy symmetric Newton-Schulz run with zero extra copies.
                buckets: dict[tuple, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
                for p in group["params"]:
                    if p.grad is None or p.grad.ndim != 2:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        if mom_dtype_opt in ("bfloat16", "bf16"):
                            b_dt = torch.bfloat16 if p.is_cuda else torch.float32
                        elif mom_dtype_opt in ("float32", "fp32"):
                            b_dt = torch.float32
                        else:
                            # Moonlight / Kimi-K2 / modded-nanogpt convention: bf16 momentum
                            # on CUDA bf16 weights halves optimizer VRAM & prep HBM traffic.
                            b_dt = torch.bfloat16 if (p.is_cuda and p.dtype == torch.bfloat16) else torch.float32
                        state["momentum_buffer"] = torch.zeros_like(p, dtype=b_dt)
                    buf = state["momentum_buffer"]
                    g = p.grad if p.grad.is_contiguous() else p.grad.contiguous()
                    buckets.setdefault((p.shape, p.device, p.dtype, g.dtype, buf.dtype), []).append(
                        (p, g, buf)
                    )

                for (shape, dev, pdtype, _gdtype, _bdtype), all_items in buckets.items():
                    scale = 0.2 * math.sqrt(max(shape[0], shape[1]))
                    mat_elems = max(1, shape[0] * shape[1])
                    chunk_sz = max(1, max_bucket_elems // mat_elems)
                    for start_i in range(0, len(all_items), chunk_sz):
                        items = all_items[start_i : start_i + chunk_sz]
                        ps = [x[0] for x in items]
                        gs = [x[1] for x in items]
                        bs = [x[2] for x in items]
                        if can_use_triton_muon(ps, gs, bs):
                            stacked_bf, transposed, norm_sq = triton_muon_prep_bucket(
                                gs, bs, mom=mom, nesterov=nesterov, grad_scale=g_scale
                            )
                            orthos_bf = _ns5_prealloc_short_first(
                                stacked_bf, steps=ns_steps, norm_sq=norm_sq, ortho_method=ortho_method
                            )
                            if neuron_norm:
                                # NorMuon (Oct 2025): neuron/row-wise second-moment normalization
                                # after orthogonalization to prevent neuron norm dominance.
                                o32 = orthos_bf.float()
                                row_dim = 1 if transposed else 2
                                v_cur = o32.pow(2).mean(dim=row_dim, keepdim=True)
                                st0 = self.state[ps[0]]
                                v_buf = st0.get("_normuon_v")
                                if v_buf is None or v_buf.shape != v_cur.shape:
                                    v_buf = torch.zeros_like(v_cur)
                                    st0["_normuon_v"] = v_buf
                                    st0["_normuon_step"] = 0
                                st0["_normuon_step"] += 1
                                v_buf.mul_(neuron_beta2).add_(v_cur, alpha=1.0 - neuron_beta2)
                                bc = 1.0 - neuron_beta2 ** st0["_normuon_step"]
                                v_hat = (v_buf / bc).sqrt().add_(1e-8)
                                # Rescale to preserve Frobenius norm of orthogonalized update
                                o_norm = o32.div(v_hat)
                                rms_ratio = (o32.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
                                             / o_norm.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8))
                                orthos_bf = (o_norm * rms_ratio).to(orthos_bf.dtype)
                            triton_muon_apply_bucket(
                                ps,
                                orthos_bf,
                                transposed_ortho=transposed,
                                wd_mult=1.0 - lr * wd,
                                neg_lr_scale=-lr * scale,
                            )
                        else:
                            gs32 = [
                                (g if g.dtype == torch.float32 else g.float())
                                * (g_scale if has_gscale else 1.0)
                                if has_gscale
                                else (g if g.dtype == torch.float32 else g.float())
                                for g in gs
                            ]
                            bs32 = [b if b.dtype == torch.float32 else b.float() for b in bs]
                            torch._foreach_mul_(bs32, mom)
                            torch._foreach_add_(bs32, gs32)
                            for b_orig, b32 in zip(bs, bs32):
                                if b_orig is not b32:
                                    b_orig.copy_(b32)
                            updates = torch._foreach_add(gs32, bs32, alpha=mom) if nesterov else bs32
                            work_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
                            stacked = torch.stack(
                                [u if u.dtype == work_dtype else u.to(work_dtype) for u in updates],
                                dim=0,
                            )
                            orthos = _zeropower_via_newtonschulz5_batched(
                                stacked, steps=ns_steps, ortho_method=ortho_method
                            )
                            if orthos.dtype != pdtype:
                                orthos = orthos.to(pdtype)
                            if wd != 0.0:
                                torch._foreach_mul_(ps, 1.0 - lr * wd)
                            torch._foreach_add_(ps, list(orthos.unbind(0)), alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                adam_params: list[torch.Tensor] = []
                adam_grads: list[torch.Tensor] = []
                adam_exp_avg: list[torch.Tensor] = []
                adam_exp_avg_sq: list[torch.Tensor] = []
                adam_steps: list[torch.Tensor] = []
                can_fused = True
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                        state["exp_avg"] = torch.zeros_like(p, dtype=p.dtype)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=p.dtype)
                    elif state["step"].dtype != torch.float32:
                        state["step"] = state["step"].to(dtype=torch.float32, device=p.device)
                    if not (p.is_cuda and p.is_floating_point() and p.grad.dtype == p.dtype and state["exp_avg"].dtype == p.dtype):
                        can_fused = False
                    adam_params.append(p)
                    adam_grads.append(p.grad)
                    adam_exp_avg.append(state["exp_avg"])
                    adam_exp_avg_sq.append(state["exp_avg_sq"])
                    adam_steps.append(state["step"])

                if adam_params:
                    if can_fused:
                        inv_gs_t = (
                            torch.tensor(1.0 / g_scale, device=adam_params[0].device, dtype=torch.float32)
                            if (has_gscale and g_scale > 0.0)
                            else None
                        )
                        fi_t = (
                            torch.zeros((), device=adam_params[0].device, dtype=torch.float32)
                            if inv_gs_t is not None
                            else None
                        )
                        torch.optim._functional.adamw(
                            adam_params,
                            adam_grads,
                            adam_exp_avg,
                            adam_exp_avg_sq,
                            [],
                            adam_steps,
                            foreach=False,
                            amsgrad=False,
                            beta1=beta1,
                            beta2=beta2,
                            lr=lr,
                            weight_decay=wd,
                            eps=eps,
                            maximize=False,
                            capturable=False,
                            differentiable=False,
                            fused=True,
                            grad_scale=inv_gs_t,
                            found_inf=fi_t,
                        )
                    else:
                        group_step: int | None = None
                        for p, g, exp_avg, exp_avg_sq, step_t in zip(
                            adam_params, adam_grads, adam_exp_avg, adam_exp_avg_sq, adam_steps
                        ):
                            step_t.add_(1)
                            if group_step is None:
                                group_step = int(step_t.item())
                            g32 = g.float() * g_scale if has_gscale else g.float()
                            ea32 = exp_avg.float()
                            eas32 = exp_avg_sq.float()
                            ea32.mul_(beta1).add_(g32, alpha=1.0 - beta1)
                            eas32.mul_(beta2).addcmul_(g32, g32, value=1.0 - beta2)
                            exp_avg.copy_(ea32)
                            exp_avg_sq.copy_(eas32)
                            bc1 = 1.0 - beta1 ** group_step
                            bc2 = 1.0 - beta2 ** group_step
                            denom = (eas32.sqrt() / math.sqrt(bc2)).add_(eps)
                            if wd != 0.0:
                                p.mul_(1.0 - lr * wd)
                            p.addcdiv_((ea32 / bc1).to(p.dtype), denom.to(p.dtype), value=-lr)
        return loss


# ---------------------------------------------------------------------
# Blockwise INT8 Memory-Efficient AdamW (~74% less optimizer VRAM)
# ---------------------------------------------------------------------
def _quantize_signed_block(x: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    flat = x.reshape(-1)
    n = flat.numel()
    pad = (block_size - (n % block_size)) % block_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    scales = (blocks.abs().amax(dim=-1) / 127.0).clamp_min(1e-12)
    q = torch.clamp(torch.round(blocks / scales.unsqueeze(-1)), -127, 127).to(torch.int8).view(-1)[:n]
    return q, scales.to(torch.float32)


def _dequantize_signed_block(q: torch.Tensor, scales: torch.Tensor, block_size: int, shape: torch.Size) -> torch.Tensor:
    n = q.numel()
    pad = (block_size - (n % block_size)) % block_size
    flat = q.float()
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    out = (flat.view(-1, block_size) * scales.unsqueeze(-1)).view(-1)[:n]
    return out.view(shape)


def _quantize_log_unsigned_block(
    x: torch.Tensor, block_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Log-domain blockwise uint8 quantization for ``exp_avg_sq`` (0 reserved for exact zero)."""
    flat = x.reshape(-1).clamp_min(0.0)
    n = flat.numel()
    pad = (block_size - (n % block_size)) % block_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    pos = blocks > 0.0
    log_v = torch.log(blocks.clamp_min(1e-30))
    # Compute per-block min/max over positive entries only
    min_l = torch.where(pos, log_v, torch.full_like(log_v, 1e9)).amin(dim=-1)
    max_l = torch.where(pos, log_v, torch.full_like(log_v, -1e9)).amax(dim=-1)
    has_pos = pos.any(dim=-1)
    min_l = torch.where(has_pos, min_l, torch.zeros_like(min_l))
    max_l = torch.where(has_pos, max_l, torch.zeros_like(max_l))
    step = ((max_l - min_l) / 254.0).clamp_min(1e-6)
    q_pos = 1 + torch.clamp(torch.round((log_v - min_l.unsqueeze(-1)) / step.unsqueeze(-1)), 0, 254)
    q = torch.where(pos, q_pos, torch.zeros_like(q_pos)).to(torch.uint8).view(-1)[:n]
    return q, min_l.to(torch.float32), step.to(torch.float32)


def _dequantize_log_unsigned_block(
    q: torch.Tensor, min_l: torch.Tensor, step: torch.Tensor, block_size: int, shape: torch.Size
) -> torch.Tensor:
    n = q.numel()
    pad = (block_size - (n % block_size)) % block_size
    flat_q = q
    if pad:
        flat_q = torch.nn.functional.pad(flat_q, (0, pad))
    qb = flat_q.view(-1, block_size)
    vals = torch.exp((min_l.unsqueeze(-1) + (qb.float() - 1.0) * step.unsqueeze(-1)).clamp(max=30.0))
    out = torch.where(qb > 0, vals, torch.zeros_like(vals)).view(-1)[:n]
    return out.view(shape)


class Int8AdamW(torch.optim.Optimizer):
    """Blockwise 8-bit AdamW cutting optimizer state VRAM from 8 B/param to ~2.05 B/param.

    Supports both 1-launch multi-tensor Triton execution (eliminating 1,000+ MoE
    kernel launches) and optional ``step_in_backward=True`` (updating each parameter
    inside its post-accumulate-grad hook while ``p.grad`` is hot in L2 cache and
    freeing ``p.grad = None`` immediately).
    """

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        block_size: int = 256,
        step_in_backward: bool = False,
        in_backward_grad_clip: float = 1.0,
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            block_size=block_size,
        )
        super().__init__(params, defaults)
        self.step_in_backward = bool(step_in_backward)
        self.in_backward_grad_clip = float(in_backward_grad_clip)
        self._in_bwd_active = False
        self._in_bwd_stepped = False
        self._in_bwd_step_count = 0
        self._in_bwd_ema_norm: float | None = None
        self._in_bwd_grad_scale = 1.0
        self._in_bwd_norm_sq: torch.Tensor | None = None
        self._in_bwd_group_scalars: list = []
        self._hook_handles: list = []
        if self.step_in_backward:
            self._register_in_backward_hooks()

    def _init_int8_state(self, p: torch.Tensor, bs: int) -> dict:
        state = self.state[p]
        if len(state) == 0:
            n = p.numel()
            nb = max(1, (n + bs - 1) // bs)
            state["step"] = 0
            state["m_q"] = torch.zeros(n, dtype=torch.int8, device=p.device)
            state["m_scale"] = torch.ones(nb, dtype=torch.float32, device=p.device)
            state["v_q"] = torch.zeros(n, dtype=torch.uint8, device=p.device)
            state["v_min"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
            state["v_step"] = torch.ones(nb, dtype=torch.float32, device=p.device)
        return state

    def _register_in_backward_hooks(self) -> None:
        for g_idx, group in enumerate(self.param_groups):
            for p in group["params"]:
                if not p.requires_grad:
                    continue

                def _make_hook(group_idx: int):
                    @torch.no_grad()
                    def _hook(param: torch.Tensor) -> None:
                        if not self._in_bwd_active or param.grad is None:
                            return
                        g = param.grad
                        beta1, beta2, omb1, omb2, wd_mult, step_size, inv_sqrt_bc2, eps, bs = (
                            self._in_bwd_group_scalars[group_idx]
                        )
                        state = self._init_int8_state(param, bs)
                        state["step"] = self._in_bwd_step_count
                        if (
                            _INT8_HAS_TRITON
                            and bs in (64, 128, 256, 512, 1024)
                            and param.is_cuda
                            and g.is_cuda
                            and param.is_contiguous()
                        ):
                            triton_int8_adamw_step_fast(
                                param,
                                g if g.is_contiguous() else g.contiguous(),
                                state["m_q"],
                                state["m_scale"],
                                state["v_q"],
                                state["v_min"],
                                state["v_step"],
                                beta1=beta1,
                                beta2=beta2,
                                one_minus_beta1=omb1,
                                one_minus_beta2=omb2,
                                wd_mult=wd_mult,
                                step_size=step_size,
                                inv_sqrt_bc2=inv_sqrt_bc2,
                                eps=eps,
                                block_size=bs,
                                grad_scale=self._in_bwd_grad_scale,
                                norm_sq_buf=self._in_bwd_norm_sq,
                            )
                        else:
                            g32 = g.float() * self._in_bwd_grad_scale
                            m = _dequantize_signed_block(state["m_q"], state["m_scale"], bs, param.shape)
                            v = _dequantize_log_unsigned_block(
                                state["v_q"], state["v_min"], state["v_step"], bs, param.shape
                            )
                            m.mul_(beta1).add_(g32, alpha=omb1)
                            v.mul_(beta2).addcmul_(g32, g32, value=omb2)
                            m_q, m_s = _quantize_signed_block(m, bs)
                            v_q, v_min, v_step = _quantize_log_unsigned_block(v, bs)
                            state["m_q"].copy_(m_q)
                            state["m_scale"].copy_(m_s)
                            state["v_q"].copy_(v_q)
                            state["v_min"].copy_(v_min)
                            state["v_step"].copy_(v_step)
                            denom = (v.sqrt() * inv_sqrt_bc2).add_(eps)
                            if wd_mult != 1.0:
                                param.mul_(wd_mult)
                            param.addcdiv_(m.to(param.dtype), denom.to(param.dtype), value=-step_size)
                        param.grad = None
                        self._in_bwd_stepped = True

                    return _hook

                self._hook_handles.append(p.register_post_accumulate_grad_hook(_make_hook(g_idx)))

    def begin_in_backward_step(self, *, active: bool = True, grad_clip: float | None = None) -> None:
        self._in_bwd_active = bool(active and self.step_in_backward)
        if not self._in_bwd_active:
            return
        self._in_bwd_stepped = False
        if self._in_bwd_step_count == 0 and self.state:
            self._in_bwd_step_count = max(
                (
                    int(st["step"].item()) if torch.is_tensor(st["step"]) else int(st["step"])
                    for st in self.state.values()
                    if "step" in st
                ),
                default=0,
            )
        self._in_bwd_step_count += 1
        clip_max = self.in_backward_grad_clip if grad_clip is None else float(grad_clip)

        if clip_max > 0.0 and self._in_bwd_norm_sq is not None:
            prev_norm = math.sqrt(max(float(self._in_bwd_norm_sq.sum().item()), 0.0))
            if prev_norm > 0.0:
                if self._in_bwd_ema_norm is None:
                    self._in_bwd_ema_norm = prev_norm
                else:
                    self._in_bwd_ema_norm = 0.8 * self._in_bwd_ema_norm + 0.2 * prev_norm
                self._in_bwd_grad_scale = min(1.0, clip_max / (max(prev_norm, self._in_bwd_ema_norm) + 1e-6))
            else:
                self._in_bwd_grad_scale = 1.0
            self._in_bwd_norm_sq.zero_()
        else:
            self._in_bwd_grad_scale = 1.0
            if clip_max > 0.0:
                for group in self.param_groups:
                    if group["params"]:
                        self._in_bwd_norm_sq = torch.zeros((1024,), device=group["params"][0].device, dtype=torch.float32)
                        break

        scalars = []
        s = self._in_bwd_step_count
        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            bs = int(group["block_size"])
            bc1 = 1.0 - beta1 ** s
            bc2 = 1.0 - beta2 ** s
            scalars.append((
                beta1, beta2, 1.0 - beta1, 1.0 - beta2,
                1.0 - lr * wd, lr / bc1, 1.0 / math.sqrt(bc2), eps, bs,
            ))
        self._in_bwd_group_scalars = scalars

    def last_in_backward_grad_norm(self) -> float:
        """Return L2 gradient norm tracked in-register during the last in-backward step."""
        if self._in_bwd_norm_sq is not None:
            return math.sqrt(max(float(self._in_bwd_norm_sq.sum().item()), 0.0))
        return 0.0

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        self._in_bwd_step_count = 0
        self._in_bwd_ema_norm = None

    def close(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    @torch.no_grad()
    def step(self, closure=None, *, grad_scale: float = 1.0):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self._in_bwd_stepped:
            self._in_bwd_active = False
            self._in_bwd_stepped = False
            set_active_fused_moe_optimizer(None)
            return loss

        g_scale = float(grad_scale)
        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            bs = int(group["block_size"])
            one_minus_b1 = 1.0 - beta1
            one_minus_b2 = 1.0 - beta2
            wd_mult = 1.0 - lr * wd
            triton_bs_ok = _INT8_HAS_TRITON and bs in (64, 128, 256, 512, 1024)

            group_step: int | None = None
            step_size = 0.0
            inv_sqrt_bc2 = 0.0
            mt_buckets: dict[tuple, list] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    n = p.numel()
                    nb = max(1, (n + bs - 1) // bs)
                    state["step"] = 0
                    state["m_q"] = torch.zeros(n, dtype=torch.int8, device=p.device)
                    state["m_scale"] = torch.ones(nb, dtype=torch.float32, device=p.device)
                    state["v_q"] = torch.zeros(n, dtype=torch.uint8, device=p.device)
                    state["v_min"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
                    state["v_step"] = torch.ones(nb, dtype=torch.float32, device=p.device)

                prev_s = state["step"]
                cur_s = (int(prev_s.item()) if torch.is_tensor(prev_s) else int(prev_s)) + 1
                state["step"] = cur_s
                if group_step is None:
                    group_step = cur_s
                    bc1 = 1.0 - beta1 ** group_step
                    bc2 = 1.0 - beta2 ** group_step
                    step_size = lr / bc1
                    inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

                if (
                    triton_bs_ok
                    and p.is_cuda
                    and g.is_cuda
                    and p.is_contiguous()
                    and p.dtype in (torch.float32, torch.bfloat16, torch.float16)
                    and g.dtype in (torch.float32, torch.bfloat16, torch.float16)
                ):
                    g_c = g if g.is_contiguous() else g.contiguous()
                    bkey = (p.device, p.dtype, g_c.dtype)
                    bucket = mt_buckets.get(bkey)
                    if bucket is None:
                        bucket = ([], [], [], [], [], [], [])
                        mt_buckets[bkey] = bucket
                    bucket[0].append(p)
                    bucket[1].append(g_c)
                    bucket[2].append(state["m_q"])
                    bucket[3].append(state["m_scale"])
                    bucket[4].append(state["v_q"])
                    bucket[5].append(state["v_min"])
                    bucket[6].append(state["v_step"])
                    continue

                g32 = g.float() if g_scale == 1.0 else (g.float() * g_scale)
                m = _dequantize_signed_block(state["m_q"], state["m_scale"], bs, p.shape)
                v = _dequantize_log_unsigned_block(state["v_q"], state["v_min"], state["v_step"], bs, p.shape)

                m.mul_(beta1).add_(g32, alpha=one_minus_b1)
                v.mul_(beta2).addcmul_(g32, g32, value=one_minus_b2)

                m_q, m_s = _quantize_signed_block(m, bs)
                v_q, v_min, v_step = _quantize_log_unsigned_block(v, bs)
                state["m_q"].copy_(m_q)
                state["m_scale"].copy_(m_s)
                state["v_q"].copy_(v_q)
                state["v_min"].copy_(v_min)
                state["v_step"].copy_(v_step)

                bc1 = 1.0 - beta1 ** group_step
                bc2 = 1.0 - beta2 ** group_step
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                if wd != 0.0:
                    p.mul_(wd_mult)
                p.addcdiv_((m / bc1).to(p.dtype), denom.to(p.dtype), value=-lr)

            for ps, gs, mqs, mss, vqs, vmins, vsteps in mt_buckets.values():
                if len(ps) >= 8:
                    triton_int8_adamw_multi_tensor(
                        ps, gs, mqs, mss, vqs, vmins, vsteps,
                        beta1=beta1,
                        beta2=beta2,
                        one_minus_beta1=one_minus_b1,
                        one_minus_beta2=one_minus_b2,
                        wd_mult=wd_mult,
                        step_size=step_size,
                        inv_sqrt_bc2=inv_sqrt_bc2,
                        eps=eps,
                        block_size=bs,
                        grad_scale=g_scale,
                    )
                else:
                    for p, g_c, mq, ms, vq, vmin, vstep in zip(ps, gs, mqs, mss, vqs, vmins, vsteps):
                        triton_int8_adamw_step_fast(
                            p, g_c, mq, ms, vq, vmin, vstep,
                            beta1=beta1,
                            beta2=beta2,
                            one_minus_beta1=one_minus_b1,
                            one_minus_beta2=one_minus_b2,
                            wd_mult=wd_mult,
                            step_size=step_size,
                            inv_sqrt_bc2=inv_sqrt_bc2,
                            eps=eps,
                            block_size=bs,
                            grad_scale=g_scale,
                        )
        return loss


# ---------------------------------------------------------------------
# MiniAdamW: 1.03 B/param blockwise AdamW + 1-launch multi-tensor + In-Backward Step
# ---------------------------------------------------------------------
class MiniAdamW(torch.optim.Optimizer):
    """Blockwise MiniAdamW (signed-int8 ``m`` + FP32 block-scalar ``v``).

    * **1.031 bytes/param** optimizer state (87% less VRAM than FP32 AdamW, 50% less
      than Int8AdamW) and **8 bytes/param** HBM traffic with zero ``exp``/``log`` ops.
    * 1-launch multi-tensor pointer-table Triton kernel for MoE/large-tensor-count models.
    * Optional ``step_in_backward=True`` updates each parameter inside its autograd
      post-accumulate-grad hook while ``p.grad`` is hot in L2 cache and immediately frees
      ``p.grad = None`` — cutting static grad VRAM to ~0 GiB and enabling ``ckpt=False``
      on 1B MoE / 500M Dense models on 8 GB GPUs.
    """

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        block_size: int = 64,
        step_in_backward: bool = False,
        in_backward_grad_clip: float = 1.0,
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            block_size=block_size,
            elementwise_v=False,
        )
        super().__init__(params, defaults)
        self.step_in_backward = bool(step_in_backward)
        self.in_backward_grad_clip = float(in_backward_grad_clip)
        self._in_bwd_active = False
        self._in_bwd_stepped = False
        self._in_bwd_step_count = 0
        self._in_bwd_ema_norm: float | None = None
        self._in_bwd_grad_scale = 1.0
        self._in_bwd_norm_sq: torch.Tensor | None = None
        self._in_bwd_group_scalars: list[tuple[float, float, float, float, float, float, float, float, int]] = []
        self._hook_handles: list = []
        self._param_to_group_idx: dict[int, int] = {}
        for g_idx, g in enumerate(self.param_groups):
            for p in g["params"]:
                self._param_to_group_idx[id(p)] = g_idx
        self._fused_moe_pack_cache: dict[tuple, tuple] = {}

        if self.step_in_backward:
            self._register_in_backward_hooks()

    def _get_fused_moe_pack(self, weights: tuple[torch.Tensor, ...], k_in: int):
        """Return cached pointer tables & step scalars for fused MoE dW+MiniAdamW epilogue."""
        if not (self._in_bwd_active and self._in_bwd_group_scalars):
            return None
        w0 = weights[0]
        g_idx = self._param_to_group_idx.get(id(w0))
        if g_idx is None:
            return None
        group = self.param_groups[g_idx]
        if group.get("elementwise_v", False):
            return None
        bs = int(group["block_size"])
        if bs not in (64, 128) or (k_in % bs) != 0:
            return None
        st0 = self._init_param_state(w0, bs, elementwise_v=False)
        cache_key = (w0.data_ptr(), st0["m_q"].data_ptr(), st0["v_blk"].data_ptr(), len(weights), bs)
        ptrs = self._fused_moe_pack_cache.get(cache_key)
        if ptrs is None:
            mqs, mss, vs = [], [], []
            for w in weights:
                if self._param_to_group_idx.get(id(w)) != g_idx or not w.is_contiguous():
                    return None
                st = self._init_param_state(w, bs, elementwise_v=False)
                mqs.append(st["m_q"].data_ptr())
                mss.append(st["m_scale"].data_ptr())
                vs.append(st["v_blk"].data_ptr())
            dev = w0.device
            ptrs = (
                torch.tensor(mqs, device=dev, dtype=torch.int64),
                torch.tensor(mss, device=dev, dtype=torch.int64),
                torch.tensor(vs, device=dev, dtype=torch.int64),
            )
            if len(self._fused_moe_pack_cache) > 64:
                self._fused_moe_pack_cache.clear()
            self._fused_moe_pack_cache[cache_key] = ptrs
        s = self._in_bwd_step_count
        for w in weights:
            self.state[w]["step"] = s
        beta1, beta2, omb1, omb2, wd_mult, step_size, inv_sqrt_bc2, eps, _ = self._in_bwd_group_scalars[g_idx]
        return (
            ptrs[0], ptrs[1], ptrs[2],
            beta1, beta2, omb1, omb2, wd_mult, step_size, inv_sqrt_bc2, eps,
            self._in_bwd_grad_scale, self._in_bwd_norm_sq, bs,
        )

    def _init_param_state(self, p: torch.Tensor, bs: int, *, elementwise_v: bool = False) -> dict:
        state = self.state[p]
        if len(state) == 0:
            n = p.numel()
            nb = max(1, (n + bs - 1) // bs)
            state["step"] = 0
            state["m_q"] = torch.zeros(n, dtype=torch.int8, device=p.device)
            state["m_scale"] = torch.ones(nb, dtype=torch.float32, device=p.device)
            if elementwise_v:
                state["v_q"] = torch.zeros(n, dtype=torch.uint8, device=p.device)
                state["v_min"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
                state["v_step"] = torch.ones(nb, dtype=torch.float32, device=p.device)
            else:
                state["v_blk"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
        return state

    def _register_in_backward_hooks(self) -> None:
        for g_idx, group in enumerate(self.param_groups):
            elem_v = bool(group.get("elementwise_v", False))
            for p in group["params"]:
                if not p.requires_grad:
                    continue

                def _make_hook(group_idx: int, use_elem_v: bool):
                    @torch.no_grad()
                    def _hook(param: torch.Tensor) -> None:
                        if not self._in_bwd_active or param.grad is None:
                            return
                        g = param.grad
                        beta1, beta2, omb1, omb2, wd_mult, step_size, inv_sqrt_bc2, eps, bs = (
                            self._in_bwd_group_scalars[group_idx]
                        )
                        state = self._init_param_state(param, bs, elementwise_v=use_elem_v)
                        state["step"] = self._in_bwd_step_count
                        if use_elem_v:
                            if (
                                _INT8_HAS_TRITON
                                and bs in (64, 128, 256, 512, 1024)
                                and param.is_cuda
                                and g.is_cuda
                                and param.is_contiguous()
                            ):
                                triton_int8_adamw_step_fast(
                                    param,
                                    g if g.is_contiguous() else g.contiguous(),
                                    state["m_q"],
                                    state["m_scale"],
                                    state["v_q"],
                                    state["v_min"],
                                    state["v_step"],
                                    beta1=beta1,
                                    beta2=beta2,
                                    one_minus_beta1=omb1,
                                    one_minus_beta2=omb2,
                                    wd_mult=wd_mult,
                                    step_size=step_size,
                                    inv_sqrt_bc2=inv_sqrt_bc2,
                                    eps=eps,
                                    block_size=bs,
                                    grad_scale=self._in_bwd_grad_scale,
                                    norm_sq_buf=self._in_bwd_norm_sq,
                                )
                            else:
                                g32 = g.float() * self._in_bwd_grad_scale
                                m = _dequantize_signed_block(state["m_q"], state["m_scale"], bs, param.shape)
                                v = _dequantize_log_unsigned_block(
                                    state["v_q"], state["v_min"], state["v_step"], bs, param.shape
                                )
                                m.mul_(beta1).add_(g32, alpha=omb1)
                                v.mul_(beta2).addcmul_(g32, g32, value=omb2)
                                m_q, m_s = _quantize_signed_block(m, bs)
                                v_q, v_min, v_step = _quantize_log_unsigned_block(v, bs)
                                state["m_q"].copy_(m_q)
                                state["m_scale"].copy_(m_s)
                                state["v_q"].copy_(v_q)
                                state["v_min"].copy_(v_min)
                                state["v_step"].copy_(v_step)
                                denom = (v.sqrt() * inv_sqrt_bc2).add_(eps)
                                if wd_mult != 1.0:
                                    param.mul_(wd_mult)
                                param.addcdiv_(m.to(param.dtype), denom.to(param.dtype), value=-step_size)
                        elif (
                            _MINI_HAS_TRITON
                            and bs in (64, 128, 256, 512, 1024)
                            and param.is_cuda
                            and g.is_cuda
                            and param.is_contiguous()
                        ):
                            triton_mini_adamw_step_fast(
                                param,
                                g if g.is_contiguous() else g.contiguous(),
                                state["m_q"],
                                state["m_scale"],
                                state["v_blk"],
                                beta1=beta1,
                                beta2=beta2,
                                one_minus_beta1=omb1,
                                one_minus_beta2=omb2,
                                wd_mult=wd_mult,
                                step_size=step_size,
                                inv_sqrt_bc2=inv_sqrt_bc2,
                                eps=eps,
                                block_size=bs,
                                grad_scale=self._in_bwd_grad_scale,
                                norm_sq_buf=self._in_bwd_norm_sq,
                            )
                        else:
                            self._fallback_single(
                                param, g, state, beta1, beta2, omb1, omb2, wd_mult, step_size,
                                inv_sqrt_bc2, eps, bs, self._in_bwd_grad_scale
                            )
                        param.grad = None
                        self._in_bwd_stepped = True

                    return _hook

                self._hook_handles.append(p.register_post_accumulate_grad_hook(_make_hook(g_idx, elem_v)))

    def begin_in_backward_step(self, *, active: bool = True, grad_clip: float | None = None) -> None:
        """Prepare scalars & adaptive EMA clip scale before the final microbatch's backward."""
        self._in_bwd_active = bool(active and self.step_in_backward)
        if not self._in_bwd_active:
            set_active_fused_moe_optimizer(None)
            return
        self._in_bwd_stepped = False
        if self._in_bwd_step_count == 0 and self.state:
            self._in_bwd_step_count = max(
                (
                    int(st["step"].item()) if torch.is_tensor(st["step"]) else int(st["step"])
                    for st in self.state.values()
                    if "step" in st
                ),
                default=0,
            )
        self._in_bwd_step_count += 1
        clip_max = self.in_backward_grad_clip if grad_clip is None else float(grad_clip)

        # Read previous step's tracked global norm^2 (1 scalar read, zero extra HBM scan).
        if clip_max > 0.0 and self._in_bwd_norm_sq is not None:
            prev_norm = math.sqrt(max(float(self._in_bwd_norm_sq.sum().item()), 0.0))
            if prev_norm > 0.0:
                if self._in_bwd_ema_norm is None:
                    self._in_bwd_ema_norm = prev_norm
                else:
                    self._in_bwd_ema_norm = 0.8 * self._in_bwd_ema_norm + 0.2 * prev_norm
                self._in_bwd_grad_scale = min(1.0, clip_max / (max(prev_norm, self._in_bwd_ema_norm) + 1e-6))
            else:
                self._in_bwd_grad_scale = 1.0
            self._in_bwd_norm_sq.zero_()
        else:
            self._in_bwd_grad_scale = 1.0
            if clip_max > 0.0:
                for group in self.param_groups:
                    if group["params"]:
                        self._in_bwd_norm_sq = torch.zeros((1024,), device=group["params"][0].device, dtype=torch.float32)
                        break

        scalars = []
        s = self._in_bwd_step_count
        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            bs = int(group["block_size"])
            bc1 = 1.0 - beta1 ** s
            bc2 = 1.0 - beta2 ** s
            scalars.append((
                beta1, beta2, 1.0 - beta1, 1.0 - beta2,
                1.0 - lr * wd, lr / bc1, 1.0 / math.sqrt(bc2), eps, bs,
            ))
        self._in_bwd_group_scalars = scalars
        set_active_fused_moe_optimizer(self)

    def last_in_backward_grad_norm(self) -> float:
        """Return L2 gradient norm tracked in-register during the last in-backward step."""
        if self._in_bwd_norm_sq is not None:
            return math.sqrt(max(float(self._in_bwd_norm_sq.sum().item()), 0.0))
        return 0.0

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        self._fused_moe_pack_cache.clear()
        self._in_bwd_step_count = 0
        self._in_bwd_ema_norm = None

    def close(self) -> None:
        set_active_fused_moe_optimizer(None)
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    @staticmethod
    def _fallback_single(
        p: torch.Tensor, g: torch.Tensor, state: dict,
        beta1: float, beta2: float, omb1: float, omb2: float,
        wd_mult: float, step_size: float, inv_sqrt_bc2: float, eps: float,
        bs: int, g_scale: float,
    ) -> None:
        g32 = g.float() if g_scale == 1.0 else (g.float() * g_scale)
        m = _dequantize_signed_block(state["m_q"], state["m_scale"], bs, p.shape)
        m.mul_(beta1).add_(g32, alpha=omb1)
        m_q, m_s = _quantize_signed_block(m, bs)
        state["m_q"].copy_(m_q)
        state["m_scale"].copy_(m_s)

        flat_g = g32.reshape(-1)
        n = flat_g.numel()
        pad = (bs - (n % bs)) % bs
        if pad:
            flat_g = torch.nn.functional.pad(flat_g, (0, pad))
            counts = torch.full((flat_g.numel() // bs,), float(bs), device=p.device)
            counts[-1] = float(bs - pad)
        else:
            counts = torch.full((flat_g.numel() // bs,), float(bs), device=p.device)
        g_sq_mean = flat_g.view(-1, bs).pow(2).sum(dim=-1) / counts
        v_blk = state["v_blk"]
        v_blk.mul_(beta2).add_(g_sq_mean, alpha=omb2)

        inv_denom = 1.0 / (v_blk.sqrt() * inv_sqrt_bc2 + eps)
        inv_denom_exp = inv_denom.unsqueeze(-1).expand(-1, bs).reshape(-1)[:n].view(p.shape)
        if wd_mult != 1.0:
            p.mul_(wd_mult)
        p.add_((m * inv_denom_exp).to(p.dtype), alpha=-step_size)

    @torch.no_grad()
    def step(self, closure=None, *, grad_scale: float = 1.0):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self._in_bwd_stepped:
            self._in_bwd_active = False
            self._in_bwd_stepped = False
            set_active_fused_moe_optimizer(None)
            return loss

        g_scale = float(grad_scale)
        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            bs = int(group["block_size"])
            one_minus_b1 = 1.0 - beta1
            one_minus_b2 = 1.0 - beta2
            wd_mult = 1.0 - lr * wd
            triton_bs_ok = _MINI_HAS_TRITON and bs in (64, 128, 256, 512, 1024)

            group_step: int | None = None
            step_size = 0.0
            inv_sqrt_bc2 = 0.0
            elem_v = bool(group.get("elementwise_v", False))
            mt_buckets: dict[tuple, list] = {}
            int8_buckets: dict[tuple, list] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self._init_param_state(p, bs, elementwise_v=elem_v)
                prev_s = state["step"]
                cur_s = (int(prev_s.item()) if torch.is_tensor(prev_s) else int(prev_s)) + 1
                state["step"] = cur_s
                if group_step is None:
                    group_step = cur_s
                    bc1 = 1.0 - beta1 ** group_step
                    bc2 = 1.0 - beta2 ** group_step
                    step_size = lr / bc1
                    inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

                if elem_v:
                    if (
                        _INT8_HAS_TRITON
                        and bs in (64, 128, 256, 512, 1024)
                        and p.is_cuda
                        and g.is_cuda
                        and p.is_contiguous()
                        and p.dtype in (torch.float32, torch.bfloat16, torch.float16)
                        and g.dtype in (torch.float32, torch.bfloat16, torch.float16)
                    ):
                        g_c = g if g.is_contiguous() else g.contiguous()
                        bkey = (p.device, p.dtype, g_c.dtype)
                        bucket = int8_buckets.get(bkey)
                        if bucket is None:
                            bucket = ([], [], [], [], [], [], [])
                            int8_buckets[bkey] = bucket
                        bucket[0].append(p)
                        bucket[1].append(g_c)
                        bucket[2].append(state["m_q"])
                        bucket[3].append(state["m_scale"])
                        bucket[4].append(state["v_q"])
                        bucket[5].append(state["v_min"])
                        bucket[6].append(state["v_step"])
                        continue
                    g32 = g.float() if g_scale == 1.0 else (g.float() * g_scale)
                    m = _dequantize_signed_block(state["m_q"], state["m_scale"], bs, p.shape)
                    v = _dequantize_log_unsigned_block(state["v_q"], state["v_min"], state["v_step"], bs, p.shape)
                    m.mul_(beta1).add_(g32, alpha=one_minus_b1)
                    v.mul_(beta2).addcmul_(g32, g32, value=one_minus_b2)
                    m_q, m_s = _quantize_signed_block(m, bs)
                    v_q, v_min, v_step = _quantize_log_unsigned_block(v, bs)
                    state["m_q"].copy_(m_q)
                    state["m_scale"].copy_(m_s)
                    state["v_q"].copy_(v_q)
                    state["v_min"].copy_(v_min)
                    state["v_step"].copy_(v_step)
                    denom = (v.sqrt() * inv_sqrt_bc2).add_(eps)
                    if wd != 0.0:
                        p.mul_(wd_mult)
                    p.addcdiv_(m.to(p.dtype), denom.to(p.dtype), value=-step_size)
                    continue

                if (
                    triton_bs_ok
                    and p.is_cuda
                    and g.is_cuda
                    and p.is_contiguous()
                    and p.dtype in (torch.float32, torch.bfloat16, torch.float16)
                    and g.dtype in (torch.float32, torch.bfloat16, torch.float16)
                ):
                    g_c = g if g.is_contiguous() else g.contiguous()
                    bkey = (p.device, p.dtype, g_c.dtype)
                    bucket = mt_buckets.get(bkey)
                    if bucket is None:
                        bucket = ([], [], [], [], [])
                        mt_buckets[bkey] = bucket
                    bucket[0].append(p)
                    bucket[1].append(g_c)
                    bucket[2].append(state["m_q"])
                    bucket[3].append(state["m_scale"])
                    bucket[4].append(state["v_blk"])
                    continue

                self._fallback_single(
                    p, g, state, beta1, beta2, one_minus_b1, one_minus_b2,
                    wd_mult, step_size, inv_sqrt_bc2, eps, bs, g_scale
                )

            for ps, gs, mqs, mss, vqs, vmins, vsteps in int8_buckets.values():
                if len(ps) >= 8:
                    triton_int8_adamw_multi_tensor(
                        ps, gs, mqs, mss, vqs, vmins, vsteps,
                        beta1=beta1, beta2=beta2, one_minus_beta1=one_minus_b1,
                        one_minus_beta2=one_minus_b2, wd_mult=wd_mult,
                        step_size=step_size, inv_sqrt_bc2=inv_sqrt_bc2,
                        eps=eps, block_size=bs, grad_scale=g_scale,
                    )
                else:
                    for p, g_c, mq, ms, vq, vmin, vstep in zip(ps, gs, mqs, mss, vqs, vmins, vsteps):
                        triton_int8_adamw_step_fast(
                            p, g_c, mq, ms, vq, vmin, vstep,
                            beta1=beta1, beta2=beta2, one_minus_beta1=one_minus_b1,
                            one_minus_beta2=one_minus_b2, wd_mult=wd_mult,
                            step_size=step_size, inv_sqrt_bc2=inv_sqrt_bc2,
                            eps=eps, block_size=bs, grad_scale=g_scale,
                        )

            for ps, gs, mqs, mss, vs in mt_buckets.values():
                if len(ps) >= 8:
                    triton_mini_adamw_multi_tensor(
                        ps, gs, mqs, mss, vs,
                        beta1=beta1,
                        beta2=beta2,
                        one_minus_beta1=one_minus_b1,
                        one_minus_beta2=one_minus_b2,
                        wd_mult=wd_mult,
                        step_size=step_size,
                        inv_sqrt_bc2=inv_sqrt_bc2,
                        eps=eps,
                        block_size=bs,
                        grad_scale=g_scale,
                    )
                else:
                    for p, g_c, mq, ms, vb in zip(ps, gs, mqs, mss, vs):
                        triton_mini_adamw_step_fast(
                            p, g_c, mq, ms, vb,
                            beta1=beta1,
                            beta2=beta2,
                            one_minus_beta1=one_minus_b1,
                            one_minus_beta2=one_minus_b2,
                            wd_mult=wd_mult,
                            step_size=step_size,
                            inv_sqrt_bc2=inv_sqrt_bc2,
                            eps=eps,
                            block_size=bs,
                            grad_scale=g_scale,
                        )
        return loss


# ---------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------
def _is_muon_excluded(name: str) -> bool:
    return (
        "embed_tokens" in name
        or "token_embedding" in name
        or "output_projection" in name
        or "lm_head" in name
        or ".router." in name
        or "canon_" in name
    )


def build_optimizer(
    model: torch.nn.Module,
    name: str = "adamw",
    learning_rate: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    *,
    muon_ortho_method: str = "newton_schulz",
    muon_ns_steps: int = 5,
    muon_momentum_dtype: str = "auto",
    step_in_backward: bool = False,
) -> torch.optim.Optimizer:
    name_l = name.lower()
    if name_l in ("muon", "muon_pe", "muon_polar_express", "normuon"):
        ortho = "polar_express" if name_l in ("muon_pe", "muon_polar_express", "normuon") else muon_ortho_method
        neuron_norm = name_l == "normuon"
        steps_eff = 4 if (name_l == "normuon" and muon_ns_steps == 5) else muon_ns_steps
        muon_params, adamw_decay, adamw_no_decay = [], [], []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.dim() == 2 and not _is_muon_excluded(pname):
                muon_params.append(p)
            elif p.dim() >= 2:
                adamw_decay.append(p)
            else:
                adamw_no_decay.append(p)
        groups = []
        if muon_params:
            groups.append({"params": muon_params, "weight_decay": weight_decay, "kind": "muon"})
        if adamw_decay:
            groups.append({"params": adamw_decay, "weight_decay": weight_decay, "kind": "adamw"})
        if adamw_no_decay:
            groups.append({"params": adamw_no_decay, "weight_decay": 0.0, "kind": "adamw"})
        return MuonAdamW(
            groups,
            lr=learning_rate,
            weight_decay=weight_decay,
            ns_steps=steps_eff,
            ortho_method=ortho,
            neuron_norm=neuron_norm,
            momentum_dtype=muon_momentum_dtype,
            betas=betas,
            eps=eps,
        )

    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)

    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    if name_l == "adamw":
        all_params = decay + no_decay
        can_fused = bool(all_params) and all(
            p.is_cuda and p.is_floating_point() for p in all_params
        )
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, eps=eps, fused=can_fused)
    if name_l == "adamw_int8":
        return Int8AdamW(
            groups,
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            step_in_backward=step_in_backward,
        )
    if name_l in ("adamw_mini", "mini_adamw"):
        # Adam-mini rule (ICLR 2025): keep element-wise second moment on embeddings,
        # output head, MoE routers, and 1-D norms (Zipfian / heterogeneous scales);
        # apply blockwise scalar v (block_size=64) to 2-D trunk & expert matrices.
        mini_decay, elem_decay, elem_no_decay = [], [], []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.dim() == 2 and not _is_muon_excluded(pname):
                mini_decay.append(p)
            elif p.dim() >= 2:
                elem_decay.append(p)
            else:
                elem_no_decay.append(p)
        mini_groups = []
        if mini_decay:
            mini_groups.append({"params": mini_decay, "weight_decay": weight_decay, "elementwise_v": False, "block_size": 128})
        if elem_decay:
            mini_groups.append({"params": elem_decay, "weight_decay": weight_decay, "elementwise_v": True, "block_size": 256})
        if elem_no_decay:
            mini_groups.append({"params": elem_no_decay, "weight_decay": 0.0, "elementwise_v": True, "block_size": 256})
        return MiniAdamW(
            mini_groups,
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            block_size=128,
            step_in_backward=step_in_backward,
        )
    if name_l == "sgd":
        return torch.optim.SGD(groups, lr=learning_rate, momentum=0.9, nesterov=True)
    raise ValueError(
        f"unknown optimizer {name!r} (supported: adamw, adamw_int8, adamw_mini, muon, muon_pe, normuon, sgd)"
    )


# ---------------------------------------------------------------------
# LR Schedules
# ---------------------------------------------------------------------
class WarmupCosineSchedule:
    """Linear warmup -> cosine decay to ``min_lr_ratio * base_lr``.

    Driven by global optimizer step (not micro-step); scheduler state is
    saved/restored as plain ints via state_dict.

    LR contract (v1.4): the param groups hold ``lr_at(0)`` after construction
    (the first optimizer step), and each ``step()`` call advances them to the
    next schedule position — after *k* calls groups hold ``lr_at(k)``. After
    ``total_steps`` scheduler steps the groups hold ``lr_at(total_steps)``,
    i.e. the ``min_lr_ratio * base_lr`` floor exactly.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int,
                 min_lr_ratio: float = 0.1):
        if warmup_steps < 0 or total_steps < 1 or warmup_steps >= total_steps:
            raise ValueError(f"invalid schedule: warmup={warmup_steps}, total={total_steps}")
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self._step = 0
        self._apply(self.lr_at(0))

    def state_dict(self) -> dict[str, Any]:
        return {"step": self._step, "warmup_steps": self.warmup_steps,
                "total_steps": self.total_steps, "min_lr_ratio": self.min_lr_ratio,
                "base_lrs": self.base_lrs}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        required = ("step", "warmup_steps", "total_steps", "min_lr_ratio", "base_lrs")
        missing = [k for k in required if k not in state]
        if missing:
            raise ValueError(f"scheduler state is missing required keys {missing}; got keys {sorted(state)}")
        try:
            self._step = self._require_int("step", state["step"])
            self.warmup_steps = self._require_int("warmup_steps", state["warmup_steps"])
            self.total_steps = self._require_int("total_steps", state["total_steps"])
            self.min_lr_ratio = self._require_finite_float("min_lr_ratio", state["min_lr_ratio"], lo=0.0, hi=1.0)
            if self._step < 0 or self.warmup_steps < 0 or self.total_steps < 1:
                raise ValueError(
                    f"invalid scheduler state values: step={self._step}, "
                    f"warmup_steps={self.warmup_steps}, total_steps={self.total_steps}"
                )
            if self.warmup_steps >= self.total_steps:
                raise ValueError(
                    f"invalid scheduler state: warmup_steps ({self.warmup_steps}) must be "
                    f"< total_steps ({self.total_steps}); refusing to install a nonsense schedule"
                )
        except TypeError as exc:
            raise ValueError(f"scheduler state has invalid field types: {exc}") from exc
        restored_lrs = self._require_finite_float_list("base_lrs", state["base_lrs"], positive=True)
        if len(restored_lrs) != len(self.base_lrs):
            raise ValueError(
                f"scheduler state base_lrs has length {len(restored_lrs)} but this optimizer "
                f"has {len(self.base_lrs)} param group(s); refusing to restore a mismatched schedule"
            )
        self.base_lrs = restored_lrs
        self._apply(self.lr_at(self._step))

    def _apply(self, lrs: list[float]) -> None:
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = lr

    @staticmethod
    def _require_int(name: str, value) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be an integer, got {value!r}")
        ivalue = int(value)
        if float(ivalue) != float(value):
            raise TypeError(f"{name} must be an integer, got {value!r}")
        return ivalue

    @staticmethod
    def _require_finite_float(name: str, value, *, lo: float, hi: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number, got {value!r}")
        fvalue = float(value)
        if not math.isfinite(fvalue) or fvalue < lo or fvalue > hi:
            raise ValueError(f"{name} must be finite and in [{lo}, {hi}], got {value!r}")
        return fvalue

    @staticmethod
    def _require_finite_float_list(name: str, value, *, positive: bool = False) -> list[float]:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{name} must be a list of numbers, got {type(value).__name__}")
        out: list[float] = []
        for i, item in enumerate(value):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise TypeError(f"{name}[{i}] must be a number, got {item!r}")
            fvalue = float(item)
            if not math.isfinite(fvalue):
                raise ValueError(f"{name}[{i}] must be finite, got {item!r}")
            if positive and fvalue <= 0.0:
                raise ValueError(f"{name}[{i}] must be a positive learning rate, got {item!r}")
            out.append(fvalue)
        return out

    def lr_at(self, step: int) -> list[float]:
        if step < self.warmup_steps:
            scale = (step + 1) / self.warmup_steps if self.warmup_steps > 0 else 1.0
            return [base * scale for base in self.base_lrs]
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        progress = min(progress, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_lr = self.min_lr_ratio
        return [base * (min_lr + (1.0 - min_lr) * cosine) for base in self.base_lrs]

    def step(self) -> None:
        self._step += 1
        self._apply(self.lr_at(self._step))

    @property
    def current_step(self) -> int:
        return self._step


class WarmupStableDecaySchedule(WarmupCosineSchedule):
    """Warmup -> Stable constant plateau -> Cosine decay over the final ``decay_steps``."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        decay_steps: int = 0,
        min_lr_ratio: float = 0.1,
    ):
        if decay_steps < 0 or warmup_steps + decay_steps > total_steps:
            raise ValueError(
                f"invalid WSD schedule: warmup={warmup_steps}, decay={decay_steps}, total={total_steps}"
            )
        self.decay_steps = int(decay_steps) if decay_steps > 0 else max(1, total_steps // 5)
        if warmup_steps + self.decay_steps > total_steps:
            self.decay_steps = max(1, total_steps - warmup_steps)
        super().__init__(optimizer, warmup_steps=warmup_steps, total_steps=total_steps, min_lr_ratio=min_lr_ratio)

    def state_dict(self) -> dict[str, Any]:
        d = super().state_dict()
        d["decay_steps"] = self.decay_steps
        return d

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "decay_steps" in state:
            self.decay_steps = self._require_int("decay_steps", state["decay_steps"])
        super().load_state_dict(state)

    def lr_at(self, step: int) -> list[float]:
        if step < self.warmup_steps:
            scale = (step + 1) / self.warmup_steps if self.warmup_steps > 0 else 1.0
            return [base * scale for base in self.base_lrs]
        decay_start = max(self.warmup_steps, self.total_steps - self.decay_steps)
        if step < decay_start:
            return list(self.base_lrs)
        progress = (step - decay_start) / max(1, self.total_steps - decay_start)
        progress = min(progress, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_lr = self.min_lr_ratio
        return [base * (min_lr + (1.0 - min_lr) * cosine) for base in self.base_lrs]
