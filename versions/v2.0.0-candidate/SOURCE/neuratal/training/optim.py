# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Optimizers and LR schedules — Fused AdamW, MuonAdamW, Int8AdamW, SGD, Cosine & WSD."""

from __future__ import annotations

import math
from typing import Any

import torch

from neuratal.kernels.int8_adamw import triton_int8_adamw_step
from neuratal.kernels.muon_fused import (
    can_use_triton_muon,
    triton_muon_apply_bucket,
    triton_muon_prep_bucket,
)


# ---------------------------------------------------------------------
# Newton-Schulz orthogonalization for Muon (Keller Jordan et al. / Moonlight)
# ---------------------------------------------------------------------
def _ns5_prealloc_short_first(X: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """In-place double-buffered 5-step Newton-Schulz on contiguous short-side-first ``[B, M, N]`` (``M <= N``)."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    norms = torch.linalg.vector_norm(X, dim=(1, 2), keepdim=True).clamp_min_(1e-7)
    X = X / norms
    A = torch.empty((X.size(0), X.size(1), X.size(1)), device=X.device, dtype=X.dtype)
    B = torch.empty_like(A)
    X_next = torch.empty_like(X)
    for _ in range(steps):
        torch.bmm(X, X.transpose(1, 2), out=A)
        torch.baddbmm(A, A, A, beta=b, alpha=c, out=B)
        torch.baddbmm(X, B, X, beta=a, alpha=1.0, out=X_next)
        X, X_next = X_next, X
    return X


def _zeropower_via_newtonschulz5_batched(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz for ``G`` of shape ``[B, M, N]``.

    Uses contiguous short-side-first layout + pre-allocated double-buffered
    cuBLAS ``baddbmm`` epilogue fusion to eliminate intermediate copies.
    """
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G if G.dtype == work_dtype else G.to(work_dtype)
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(1, 2).contiguous()
    elif not X.is_contiguous():
        X = X.contiguous()
    X = _ns5_prealloc_short_first(X, steps=steps)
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
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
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

        for group in self.param_groups:
            kind = group.get("kind", "adamw")
            lr = group["lr"]
            wd = group["weight_decay"]

            if kind == "muon":
                mom = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]
                # Bucket by (shape, device, p.dtype, g.dtype) so fused Triton prep/apply
                # and pre-allocated double-buffered Newton-Schulz run with zero extra copies.
                buckets: dict[tuple, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
                for p in group["params"]:
                    if p.grad is None or p.grad.ndim != 2:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                    g = p.grad if p.grad.is_contiguous() else p.grad.contiguous()
                    buckets.setdefault((p.shape, p.device, p.dtype, g.dtype), []).append(
                        (p, g, state["momentum_buffer"])
                    )

                for (shape, dev, pdtype, _gdtype), items in buckets.items():
                    scale = 0.2 * math.sqrt(max(shape[0], shape[1]))
                    ps = [x[0] for x in items]
                    gs = [x[1] for x in items]
                    bs = [x[2] for x in items]
                    if can_use_triton_muon(ps, gs, bs):
                        stacked_bf, transposed = triton_muon_prep_bucket(
                            gs, bs, mom=mom, nesterov=nesterov
                        )
                        orthos_bf = _ns5_prealloc_short_first(stacked_bf, steps=ns_steps)
                        triton_muon_apply_bucket(
                            ps,
                            orthos_bf,
                            transposed_ortho=transposed,
                            wd_mult=1.0 - lr * wd,
                            neg_lr_scale=-lr * scale,
                        )
                    else:
                        gs32 = [g if g.dtype == torch.float32 else g.float() for g in gs]
                        torch._foreach_mul_(bs, mom)
                        torch._foreach_add_(bs, gs32)
                        updates = torch._foreach_add(gs32, bs, alpha=mom) if nesterov else bs
                        work_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
                        stacked = torch.stack(
                            [u if u.dtype == work_dtype else u.to(work_dtype) for u in updates],
                            dim=0,
                        )
                        orthos = _zeropower_via_newtonschulz5_batched(stacked, steps=ns_steps)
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
                        )
                    else:
                        group_step: int | None = None
                        for p, g, exp_avg, exp_avg_sq, step_t in zip(
                            adam_params, adam_grads, adam_exp_avg, adam_exp_avg_sq, adam_steps
                        ):
                            step_t.add_(1)
                            if group_step is None:
                                group_step = int(step_t.item())
                            g32 = g.float()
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
    """Blockwise 8-bit AdamW cutting optimizer state VRAM from 8 B/param to ~2.05 B/param."""

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        block_size: int = 256,
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            block_size=block_size,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None, *, grad_scale: float = 1.0):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            bs = group["block_size"]

            group_step: int | None = None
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

                if triton_int8_adamw_step(
                    p,
                    g if g.is_contiguous() else g.contiguous(),
                    state["m_q"],
                    state["m_scale"],
                    state["v_q"],
                    state["v_min"],
                    state["v_step"],
                    step=group_step,
                    lr=lr,
                    weight_decay=wd,
                    beta1=beta1,
                    beta2=beta2,
                    eps=eps,
                    block_size=bs,
                    grad_scale=grad_scale,
                ):
                    continue

                g32 = g.float() if grad_scale == 1.0 else (g.float() * float(grad_scale))
                m = _dequantize_signed_block(state["m_q"], state["m_scale"], bs, p.shape)
                v = _dequantize_log_unsigned_block(state["v_q"], state["v_min"], state["v_step"], bs, p.shape)

                m.mul_(beta1).add_(g32, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g32, g32, value=1.0 - beta2)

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
                    p.mul_(1.0 - lr * wd)
                p.addcdiv_((m / bc1).to(p.dtype), denom.to(p.dtype), value=-lr)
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
    )


def build_optimizer(
    model: torch.nn.Module,
    name: str = "adamw",
    learning_rate: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.Optimizer:
    name_l = name.lower()
    if name_l == "muon":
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
        return MuonAdamW(groups, lr=learning_rate, weight_decay=weight_decay, betas=betas, eps=eps)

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
        return Int8AdamW(groups, lr=learning_rate, weight_decay=weight_decay, betas=betas, eps=eps)
    if name_l == "sgd":
        return torch.optim.SGD(groups, lr=learning_rate, momentum=0.9, nesterov=True)
    raise ValueError(f"unknown optimizer {name!r} (supported: adamw, muon, adamw_int8, sgd)")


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
