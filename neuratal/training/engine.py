# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Training engine — single-GPU and multi-GPU (DDP) training.

Design contract:
- Pure PyTorch, no Accelerate dependency.
- Single-GPU default; DDP via ``torchrun`` / ``init_process_group``.
- Gradient accumulation counted in *optimizer steps*; LR schedule steps on
  optimizer steps only (never micro-steps).
- Gradient clipping applied to the *accumulated* gradient before stepping.
- BF16 mixed precision via ``torch.autocast``; fp32 master weights handled by
  ``torch.optim.AdamW`` (it keeps fp32 state for bf16 params automatically).
- FP16 mixed precision uses ``torch.autocast`` + ``torch.amp.GradScaler``
  (loss scaling, unscale-before-clip, skipped step on non-finite grads); the
  scaler state is checkpointed and restored on resume.
- DDP: every parameter used by the loss is consumed **inside the wrapped
  forward** (see ``_DDPLossModule``), so the reducer never has to reason
  about parameters consumed outside it. ``find_unused_parameters=True`` is
  still set when the model is an MoE (a micro-batch may legitimately route
  zero tokens to some expert, and a parameter that never enters the autograd
  graph would otherwise wedge the reducer).
- Loss normalization: average per-token loss over supervised tokens.
- MoE router auxiliary/z losses are added to the main LM loss exactly once per
  micro-batch (they are already coefficient-weighted, scalar mean terms).
- Resume restores model + optimizer + scheduler + RNG + counters exactly.
- Non-finite gradient norms (inf/nan, from any precision path) cause the
  optimizer step — and the LR schedule — to be skipped loudly; the weights
  are never poisoned. Skipped steps do not advance ``global_step``.
- Training forward enters through ``model(..., output_hidden_only=True)`` on the
  single-process path (or the joint loss module in DDP) so DDP's reducer
  preparation is not bypassed.
"""

from __future__ import annotations

import contextlib
import gc
import json
import math
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist

_ORIG_CLIP_GRAD_NORM = torch.nn.utils.clip_grad_norm_


def _fused_grad_norm_sq(grads):
    """Optional single-launch grad-norm fast path; ``None`` means "use torch".

    ``NEURATAL_FUSED_CLIP=0`` disables it (env kill switch, also used by the
    A/B benchmark harness).
    """
    if os.environ.get("NEURATAL_FUSED_CLIP", "1") == "0":
        return None
    from neuratal.kernels.grad_norm import fused_grad_norm_sq

    sq = fused_grad_norm_sq(grads)
    if sq is None or sq.device.type != "cuda":
        return None
    return sq.sqrt()


def fast_clip_grad_norm_(
    parameters,
    max_norm: float,
    *,
    return_float: bool = False,
    apply_scale: bool = True,
):
    """L2 gradient norm clipping that skips the full-HBM ``_foreach_mul_`` pass when norm <= max_norm.

    When ``apply_scale=False``, returns the unclipped norm without modifying gradients so a
    custom optimizer kernel (e.g. ``Int8AdamW(grad_scale=...)``) can fold clipping in registers.
    Respects monkeypatching of ``torch.nn.utils.clip_grad_norm_`` in unit tests.
    """
    if torch.nn.utils.clip_grad_norm_ is not _ORIG_CLIP_GRAD_NORM:
        gn = torch.nn.utils.clip_grad_norm_(parameters, max_norm)
        return (gn, float(gn)) if return_float else gn

    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        z = torch.tensor(0.0)
        return (z, 0.0) if return_float else z

    # Fast path: one Triton launch over a pointer table instead of
    # `torch._foreach_norm` (which costs ~4 us of host time per tensor and
    # returns per-tensor norms rounded to the gradient dtype).  See
    # kernels/grad_norm.py.  Returns the same fp32 norm as the slow path but
    # accurate to ~1e-7 instead of ~1e-3 (bf16 rounding of each sub-norm).
    total_norm = _fused_grad_norm_sq(grads)
    by_dev: dict[torch.device, list[torch.Tensor]] = {}
    if total_norm is None:
        # Group grads by device so _foreach_norm runs in one multi-tensor launch per device
        for g in grads:
            by_dev.setdefault(g.device, []).append(g)
        dev_norms: list[torch.Tensor] = []
        for dev_grads in by_dev.values():
            per_g = torch._foreach_norm(dev_grads, 2.0)
            dev_norms.append(torch.linalg.vector_norm(torch.stack(per_g).float()))
        total_norm = dev_norms[0] if len(dev_norms) == 1 else torch.linalg.vector_norm(torch.stack([n.cpu() for n in dev_norms]))
    gn_val = float(total_norm.item())

    max_n = float(max_norm)
    if apply_scale and math.isfinite(gn_val) and gn_val > max_n and max_n >= 0.0:
        clip_coef = max_n / (gn_val + 1e-6)
        if clip_coef < 1.0:
            if not by_dev:
                for g in grads:
                    by_dev.setdefault(g.device, []).append(g)
            for dev_grads in by_dev.values():
                torch._foreach_mul_(dev_grads, clip_coef)

    return (total_norm, gn_val) if return_float else total_norm


class _FastTokenBatchIterator:
    """Vectorized zero-overhead batch slicer for in-memory ``TokenDataset`` (num_workers == 0).

    Avoids per-sample Python ``__getitem__`` + ``torch.stack`` overhead and reuses
    a pinned host buffer for asynchronous H2D copies.
    """

    def __init__(self, dataset, batch_size: int, *, shuffle: bool = True, pin_memory: bool = False):
        self.data = dataset.data
        self.seq_len = dataset.sequence_length
        self.num_seq = dataset.num_sequences
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.pin_memory = pin_memory and torch.cuda.is_available()
        self._offsets = torch.arange(self.seq_len + 1, dtype=torch.int64).unsqueeze(0)
        self._bufs = [
            torch.empty((batch_size, self.seq_len + 1), dtype=torch.int64, pin_memory=self.pin_memory)
            for _ in range(2)
        ]
        # Per-slot CUDA completion events prevent CPU overwriting a pinned host
        # buffer while an async H2D DMA copy on the prefetch stream is still reading it.
        self._slot_events: list[Optional[torch.cuda.Event]] = [None, None]
        self._last_slot = 0
        self._slot = 0
        self._perm: Optional[torch.Tensor] = None
        self._pos = 0
        self._reset_epoch()

    def _reset_epoch(self) -> None:
        if self.shuffle:
            self._perm = torch.randperm(self.num_seq)
        else:
            self._perm = torch.arange(self.num_seq)
        self._pos = 0

    def record_slot_copy(self, stream: torch.cuda.Stream) -> None:
        slot = self._last_slot
        ev = self._slot_events[slot]
        if ev is None:
            ev = torch.cuda.Event()
            self._slot_events[slot] = ev
        ev.record(stream)

    def __iter__(self):
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        if self._pos + self.batch_size > self.num_seq:
            self._reset_epoch()
            if self.batch_size > self.num_seq:
                raise StopIteration
        idx = self._perm[self._pos : self._pos + self.batch_size]
        self._pos += self.batch_size
        slot = self._slot
        ev = self._slot_events[slot]
        if ev is not None:
            ev.synchronize()
        buf = self._bufs[slot]
        self._last_slot = slot
        self._slot ^= 1
        gather_idx = idx.unsqueeze(1) * self.seq_len + self._offsets
        torch.index_select(self.data, 0, gather_idx.reshape(-1), out=buf.reshape(-1))
        return {
            "input_ids": buf[:, :-1],
            "labels": buf[:, 1:],
        }

class _CUDAPrefetchIterator:
    """Overlap next-batch H2D copy on a dedicated CUDA stream when using pinned host batches."""

    def __init__(self, base_iter, device: str, reset_fn=None):
        self._it = base_iter
        self._device = device
        self._reset_fn = reset_fn
        self._stream = torch.cuda.Stream(device=device)
        self._next_batch: Optional[dict[str, torch.Tensor]] = None
        self._exhausted = False
        self._prefetch()

    def _prefetch(self) -> None:
        try:
            b = next(self._it)
        except StopIteration:
            if self._reset_fn is not None:
                self._it = self._reset_fn()
                try:
                    b = next(self._it)
                except StopIteration:
                    self._exhausted = True
                    self._next_batch = None
                    return
            else:
                self._exhausted = True
                self._next_batch = None
                return
        with torch.cuda.stream(self._stream):
            self._next_batch = {
                k: v.to(self._device, non_blocking=True) if torch.is_tensor(v) else v
                for k, v in b.items()
            }
            if hasattr(self._it, "record_slot_copy"):
                self._it.record_slot_copy(self._stream)

    def __iter__(self):
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        if self._exhausted or self._next_batch is None:
            raise StopIteration
        cur_stream = torch.cuda.current_stream(device=self._device)
        cur_stream.wait_stream(self._stream)
        batch = self._next_batch
        for v in batch.values():
            if torch.is_tensor(v):
                v.record_stream(cur_stream)
        self._prefetch()
        return batch


from neuratal.kernels.fp8 import enable_fp8_training, update_fp8_scales
from neuratal.kernels.moe_grouped import moe_inplace_grad_accum
from neuratal.model.model import NeuratalModel
from neuratal.training.chunked_linear_ce import chunked_linear_cross_entropy
from neuratal.training.optim import (
    Int8AdamW,
    MiniAdamW,
    MuonAdamW,
    WarmupCosineSchedule,
    WarmupStableDecaySchedule,
    build_optimizer,
)
from neuratal.training.checkpoint import save_training_checkpoint, resume_training_checkpoint


@dataclass
class TrainConfig:
    # data
    batch_size: int = 2
    sequence_length: int = 1024
    num_workers: int = 0
    val_fraction: float = 0.05
    # optimization
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip_norm: float = 1.0
    gradient_accumulation_steps: int = 4
    optimizer: str = "adamw"                 # "adamw" | "muon" | "muon_pe" | "normuon" | "adamw_int8" | "adamw_mini" | "sgd"
    muon_ns_steps: int = 5
    muon_momentum_dtype: str = "auto"        # "auto" (bf16 on CUDA bf16 weights) | "bfloat16" | "float32"
    step_in_backward: bool = False           # L2-hot in-backward updates + fused MoE dW+MiniAdamW (single-GPU)
    scheduler: str = "warmup_cosine"         # "warmup_cosine" | "wsd"
    wsd_decay_steps: int = 0
    grad_spike_threshold: Optional[float] = None
    # cross-entropy / frontier / elastic options
    ce_chunk_size: Optional[int] = None
    ce_z_loss_coef: float = 0.0
    elastic_training: bool = False
    elastic_sub_configs: Optional[list[dict]] = None
    elastic_distill_coef: float = 0.0
    # precision
    precision: str = "bfloat16"  # "float32" | "bfloat16" | "float16"
    fp8: bool = False            # native sm_89+ FP8 E4M3 training (FP8Linear + fused FP8SwiGLU)
    allow_tf32: bool = True
    # validation / logging
    eval_every_steps: int = 200
    log_every_steps: int = 20
    checkpoint_every_steps: int = 500
    # wall-clock control for bounded runs (default: unlimited — historical behavior)
    deadline_unix: Optional[float] = None   # stop starting new optimizer steps after this time
    quota_active_seconds: Optional[float] = None  # active training-loop seconds before pausing
    progress_log_seconds: float = 0.0       # print a progress line every N seconds (0 = off)
    save_final_checkpoint: bool = False     # save ckpt-final when the loop exits for ANY reason
    # runtime stability / latency jitter control
    pin_pcores: bool = True                 # pin single-process Linux runs to P-cores on hybrid CPUs
    gc_pause_guard: bool = True             # defer Gen-2 cyclic GC to checkpoint/eval boundaries on CUDA
    async_prefetch: bool = True             # overlap next pinned H2D transfer on dedicated CUDA stream
    # misc
    seed: int = 1234
    max_steps: int = 10_000
    out_dir: str = "checkpoints/run"
    tokenizer_fingerprint: Optional[str] = None
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def init_distributed() -> tuple[int, int]:
    if not dist.is_available():
        return 0, 1
    if not dist.is_initialized():
        if "RANK" in os.environ:
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            dist.init_process_group(backend=backend)
        else:
            return 0, 1
    return dist.get_rank(), dist.get_world_size()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device_of(model: torch.nn.Module) -> torch.device:
    core = model.module if hasattr(model, "module") else model
    return next(core.parameters()).device


def _head_out_proj_weight(core: torch.nn.Module):
    """Output-projection weight for the tied head, or None for full-width embeddings.

    ``OutputProjection.out_proj`` is None when embedding_size == hidden_size;
    the chunked cross-entropy handles that case natively.
    """
    out_proj = core.output_projection.out_proj
    return out_proj.weight if out_proj is not None else None


def _compute_lm_and_mtp_loss(
    core: NeuratalModel,
    hidden: torch.Tensor,
    ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    ce_chunk_size: Optional[int],
    ce_z_loss_coef: float,
):
    softcap = core.config.final_logit_softcap
    op_w = _head_out_proj_weight(core)
    emb_w = core.embed_tokens.embedding_weight
    total_loss, n_tok = chunked_linear_cross_entropy(
        hidden, labels, op_w, emb_w,
        chunk_size=ce_chunk_size,
        z_loss_coef=ce_z_loss_coef,
        softcap=softcap,
    )
    if core.mtp_heads:
        mtp_hs = core.forward_mtp_hidden(hidden, ids)
        mtp_losses = []
        for k_idx, h_k in enumerate(mtp_hs, start=1):
            t_k = labels[:, k_idx:]
            if t_k.numel() > 0:
                ml, mn = chunked_linear_cross_entropy(
                    h_k, t_k, op_w, emb_w,
                    chunk_size=ce_chunk_size,
                    z_loss_coef=ce_z_loss_coef,
                    softcap=softcap,
                )
                mtp_losses.append(ml / mn.clamp_min(1))
        if mtp_losses:
            mtp_term = (sum(mtp_losses) / len(mtp_losses)) * float(core.config.mtp_loss_weight)
            total_loss = total_loss + mtp_term * n_tok.clamp_min(1)
    return total_loss, n_tok


class _DDPLossModule(torch.nn.Module):
    """Internal DDP-facing joint forward: hidden-only encoding + chunked LM loss."""

    def __init__(
        self,
        model: NeuratalModel,
        *,
        ce_chunk_size: Optional[int] = None,
        ce_z_loss_coef: float = 0.0,
    ):
        super().__init__()
        self.model = model
        self.ce_chunk_size = ce_chunk_size
        self.ce_z_loss_coef = float(ce_z_loss_coef)

    def forward(self, input_ids, labels):  # -> (sum_loss, n_tokens, MoEStats|None)
        hidden, moe_stats = self.model(input_ids=input_ids, output_hidden_only=True, return_aux=True)
        total_loss, n_tok = _compute_lm_and_mtp_loss(
            self.model, hidden, input_ids, labels,
            ce_chunk_size=self.ce_chunk_size,
            ce_z_loss_coef=self.ce_z_loss_coef,
        )
        return total_loss, n_tok, moe_stats


def _moe_log_fields(stats_sum, micro_count: int) -> dict:
    """Convert accumulated MoE metric tensors to JSON-friendly floats/lists."""
    if stats_sum is None or micro_count == 0:
        return {}
    counts = stats_sum["counts"]
    counts_list = [int(x) for x in counts.detach().cpu().tolist()]
    total = counts.sum().clamp_min(1.0)
    util = (counts / total).detach().cpu().tolist()
    active = int((counts > 0).sum().item())
    mean = counts.mean().clamp_min(1e-12)
    imbalance = float((counts.max() / mean).item())
    num_assignments = max(stats_sum["num_assignments"], 1)
    return {
        "active_experts": active,
        "tokens_per_expert": counts_list,
        "expert_utilization": [round(float(x), 6) for x in util],
        "routing_entropy": float((stats_sum["entropy"] / micro_count).item()),
        "expert_load_imbalance": round(imbalance, 6),
        "dropped_tokens": int(stats_sum["dropped"].item()),
        "dropped_fraction": round(float(stats_sum["dropped"].item()) / num_assignments, 6),
        "aux_loss": float((stats_sum["aux"] / micro_count).item()),
        "router_z_loss": float((stats_sum["z"] / micro_count).item()),
    }


@contextlib.contextmanager
def _tf32_context(enabled: bool):
    if not enabled:
        yield
        return
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    prev_prec = torch.get_float32_matmul_precision() if hasattr(torch, "get_float32_matmul_precision") else None
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cudnn
        if prev_prec is not None and hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision(prev_prec)


def _detect_hybrid_pcores(allowed_cpus: set[int]) -> set[int] | None:
    """Return P-core CPU IDs on Linux hybrid CPUs (e.g. Intel 12th+ Gen), or None if uniform."""
    if not hasattr(os, "sched_getaffinity") or len(allowed_cpus) <= 2:
        return None
    freqs: dict[int, int] = {}
    for cpu in allowed_cpus:
        p = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq")
        try:
            freqs[cpu] = int(p.read_text().strip())
        except OSError:
            return None
    if not freqs:
        return None
    max_f = max(freqs.values())
    min_f = min(freqs.values())
    if max_f <= min_f:
        return None
    pcores = {cpu for cpu, f in freqs.items() if f >= 0.85 * max_f}
    return pcores if 0 < len(pcores) < len(allowed_cpus) else None


@contextlib.contextmanager
def _hybrid_pcore_affinity(enabled: bool):
    """Temporarily pin single-process training to P-cores to avoid E-core host starvation spikes."""
    if not enabled or not hasattr(os, "sched_setaffinity"):
        yield
        return
    try:
        orig_mask = os.sched_getaffinity(0)
        pcores = _detect_hybrid_pcores(set(orig_mask))
        if pcores:
            os.sched_setaffinity(0, pcores)
        else:
            orig_mask = None
    except OSError:
        orig_mask = None
    try:
        yield
    finally:
        if orig_mask is not None:
            try:
                os.sched_setaffinity(0, orig_mask)
            except OSError:
                pass


@contextlib.contextmanager
def _training_gc_context(enabled: bool):
    """Pause automatic Gen-2 cyclic GC during hot training steps to prevent ~40ms pause spikes."""
    if not enabled:
        yield
        return
    was_enabled = gc.isenabled()
    if was_enabled:
        gc.collect()
        gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()
            gc.collect()


def train(
    model: NeuratalModel,
    train_data,
    val_data,
    cfg: TrainConfig,
    *,
    max_steps: Optional[int] = None,
    resume_from: Optional[str] = None,
):
    """Run training. Returns ``(model, history)`` — no side effects on global state.

    The returned model is the caller's (unwrapped, ``NeuratalModel``) in every
    configuration, including under DDP. DDP wraps an internal joint-loss module
    (``_DDPLossModule``) for the lifetime of the call only.

    ``resume_from`` restores optimizer/scheduler/RNG/step counters from a
    training-checkpoint directory. The model weights are expected to be loaded
    by the caller (``load_training_checkpoint``), which keeps model ownership
    explicit. Data-order parity is exact for ``shuffle=False``; with shuffling,
    the stream is re-permuted from the restored RNG state (documented, not
    claimed as bit-identical data replay).

    On resume, the checkpoint's own LR schedule (including its ``total_steps``)
    always wins: if the requested ``max_steps``/``cfg.max_steps`` differ from the
    restored ``total_steps``, the checkpointed schedule is kept and a
    ``UserWarning`` is issued (extra steps run at the ``min_lr`` floor).
    """
    rank, world_size = init_distributed()
    is_main = rank == 0
    set_seed(cfg.seed + rank)
    model = model.to(cfg.device)
    ddp_model: Optional[torch.nn.Module] = None
    if world_size > 1:
        local_rank = rank % max(1, torch.cuda.device_count())
        device_ids = [local_rank] if cfg.device == "cuda" else None
        wrapper = _DDPLossModule(
            model,
            ce_chunk_size=cfg.ce_chunk_size,
            ce_z_loss_coef=cfg.ce_z_loss_coef,
        ).to(cfg.device)
        ddp_model = torch.nn.parallel.DistributedDataParallel(
            wrapper, device_ids=device_ids,
            # An MoE micro-batch can route zero tokens to some expert; a
            # parameter that never enters the autograd graph would otherwise
            # wedge the reducer (the same holds for mixed dense/MoE stacks).
            find_unused_parameters=bool(model.config.is_moe),
        )
    train_module = ddp_model if ddp_model is not None else model

    core = model.module if hasattr(model, "module") else model
    use_amp = cfg.precision in ("bfloat16", "float16") and _device_of(model).type == "cuda"
    amp_dtype = torch.bfloat16 if cfg.precision == "bfloat16" else torch.float16
    use_scaler = cfg.precision == "float16" and _device_of(model).type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if cfg.fp8:
        enable_fp8_training(core)

    use_in_bwd = False
    if cfg.step_in_backward:
        opt_l = cfg.optimizer.lower()
        if ddp_model is not None or use_scaler or opt_l not in ("adamw_int8", "adamw_mini", "mini_adamw"):
            warnings.warn(
                "step_in_backward requires single-GPU without FP16 GradScaler and optimizer in "
                "('adamw_mini', 'adamw_int8'); falling back to standard optimizer.step().",
                UserWarning,
                stacklevel=2,
            )
        else:
            use_in_bwd = True

    optimizer = build_optimizer(
        train_module,
        name=cfg.optimizer,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        muon_ns_steps=cfg.muon_ns_steps,
        muon_momentum_dtype=cfg.muon_momentum_dtype,
        step_in_backward=use_in_bwd,
    )
    requested_total = max_steps or cfg.max_steps
    sched_cls = WarmupStableDecaySchedule if cfg.scheduler == "wsd" else WarmupCosineSchedule
    sched_kwargs = {"decay_steps": cfg.wsd_decay_steps} if cfg.scheduler == "wsd" else {}
    if resume_from is not None:
        # The checkpoint's own schedule wins on resume — construct with
        # arguments guaranteed to pass validation, then let resume restore
        # warmup_steps/total_steps from the checkpoint (which revalidates).
        ctor_total = max(1, requested_total)
        ctor_warmup = min(cfg.warmup_steps, ctor_total - 1)
        if cfg.scheduler == "wsd":
            sched_kwargs["decay_steps"] = min(cfg.wsd_decay_steps, max(0, ctor_total - ctor_warmup))
        scheduler = sched_cls(optimizer, warmup_steps=ctor_warmup,
                              total_steps=ctor_total, min_lr_ratio=cfg.min_lr_ratio, **sched_kwargs)
    else:
        scheduler = sched_cls(optimizer, warmup_steps=cfg.warmup_steps,
                              total_steps=requested_total, min_lr_ratio=cfg.min_lr_ratio, **sched_kwargs)
    enable_tf32 = _device_of(model).type == "cuda" and cfg.allow_tf32 and cfg.precision != "float32"

    pin_pcores = bool(cfg.pin_pcores and world_size == 1 and _device_of(model).type == "cuda")
    gc_guard = bool(cfg.gc_pause_guard and _device_of(model).type == "cuda")
    try:
        with _tf32_context(enable_tf32), _hybrid_pcore_affinity(pin_pcores), _training_gc_context(gc_guard):
            return _run_train_loop(
                model, train_module, ddp_model, core, optimizer, scheduler,
                train_data, val_data, cfg, is_main, use_amp, amp_dtype, use_scaler,
                scaler, requested_total, resume_from, use_in_bwd=use_in_bwd,
            )
    finally:
        if hasattr(optimizer, "close"):
            optimizer.close()


def _run_train_loop(
    model, train_module, ddp_model, core, optimizer, scheduler,
    train_data, val_data, cfg, is_main, use_amp, amp_dtype, use_scaler,
    scaler, requested_total, resume_from, *, use_in_bwd: bool = False,
):

    out_dir = Path(cfg.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict] = []
    t0 = time.perf_counter()
    global_step = 0
    tokens_seen = 0
    if resume_from is not None:
        meta = resume_training_checkpoint(
            optimizer, scheduler, resume_from, map_location="cpu", model=model,
            expected_tokenizer_fingerprint=cfg.tokenizer_fingerprint,
            grad_scaler=scaler if use_scaler else None,
        )
        global_step = int(meta["global_step"])
        tokens_seen = int(meta["tokens_seen"])
        if requested_total != scheduler.total_steps:
            message = (
                f"resume schedule/loop bound mismatch: max_steps/cfg.max_steps={requested_total} "
                f"but the checkpoint restores scheduler total_steps={scheduler.total_steps}; "
                f"the checkpointed LR schedule wins"
            )
            if requested_total > scheduler.total_steps:
                message += (
                    f"; training {requested_total - scheduler.total_steps} extra step(s) "
                    f"will run at the min_lr floor"
                )
            warnings.warn(message, UserWarning, stacklevel=2)

    total_steps = requested_total

    from torch.utils.data import DataLoader
    from neuratal.training.data import TokenDataset, collate

    core = model.module if hasattr(model, "module") else model
    use_fast_loader = (
        isinstance(train_data, TokenDataset)
        and cfg.num_workers == 0
        and len(train_data) >= cfg.batch_size
    )
    if use_fast_loader:
        dl = None
        data_iter = _FastTokenBatchIterator(
            train_data,
            cfg.batch_size,
            shuffle=True,
            pin_memory=(_device_of(model).type == "cuda"),
        )
    else:
        dl = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True,
                        num_workers=cfg.num_workers, collate_fn=collate, drop_last=True,
                        pin_memory=(_device_of(model).type == "cuda"),
                        persistent_workers=(cfg.num_workers > 0))
        data_iter = iter(dl)

    # Best-effort data cursor restoration (exact for shuffle=False).
    if resume_from is not None:
        tokens_per_micro = cfg.batch_size * cfg.sequence_length
        consumed = tokens_seen // max(1, tokens_per_micro)
        for _ in range(consumed):
            try:
                next(data_iter)
            except StopIteration:
                if dl is not None:
                    data_iter = iter(dl)
                break

    use_prefetch = bool(
        cfg.async_prefetch
        and _device_of(model).type == "cuda"
        and torch.cuda.is_available()
    )
    if use_prefetch:
        data_iter = _CUDAPrefetchIterator(
            data_iter,
            cfg.device,
            reset_fn=(lambda: iter(dl)) if dl is not None else None,
        )

    def joint_loss(ids, labels):
        # Enters only through the (possibly DDP-wrapped) joint loss module on
        # the multi-process path, or the raw forward on the single-process path.
        if ddp_model is not None:
            return ddp_model(ids, labels)
        hidden, moe_stats = model(input_ids=ids, output_hidden_only=True, return_aux=True)
        total_loss, n_tok = _compute_lm_and_mtp_loss(
            core, hidden, ids, labels,
            ce_chunk_size=cfg.ce_chunk_size,
            ce_z_loss_coef=cfg.ce_z_loss_coef,
        )
        if cfg.elastic_training:
            from neuratal.elastic import ElasticSliceSpec, elastic_slice

            raw_specs = cfg.elastic_sub_configs if cfg.elastic_sub_configs else [0.5]
            sub_losses = []
            distill_terms = []
            parent_h = hidden.detach() if cfg.elastic_distill_coef > 0 else None
            for raw_spec in raw_specs:
                if isinstance(raw_spec, dict):
                    spec = ElasticSliceSpec(**raw_spec)
                else:
                    spec = raw_spec
                with elastic_slice(core, spec):
                    sub_h, _ = model(input_ids=ids, output_hidden_only=True, return_aux=True)
                    sub_l, _ = _compute_lm_and_mtp_loss(
                        core, sub_h, ids, labels,
                        ce_chunk_size=cfg.ce_chunk_size,
                        ce_z_loss_coef=cfg.ce_z_loss_coef,
                    )
                    sub_losses.append(sub_l)
                    if parent_h is not None:
                        distill_terms.append(
                            torch.nn.functional.mse_loss(sub_h.float(), parent_h.float())
                        )
            if sub_losses:
                mean_sub = sum(sub_losses) / len(sub_losses)
                total_loss = 0.5 * total_loss + 0.5 * mean_sub
            if distill_terms:
                d_loss = (sum(distill_terms) / len(distill_terms)) * float(cfg.elastic_distill_coef)
                total_loss = total_loss + d_loss * n_tok.clamp_min(1)
        return total_loss, n_tok, moe_stats

    iteration_cap = max(total_steps + 1000, 4 * total_steps)
    iterations = 0
    grad_norm_ema: Optional[float] = None
    last_progress_log = time.perf_counter()
    active_deadline = (
        (last_progress_log + float(cfg.quota_active_seconds))
        if cfg.quota_active_seconds is not None and cfg.quota_active_seconds > 0
        else None
    )
    _clip_inv_scale_buf: Optional[torch.Tensor] = None
    _clip_found_inf_buf: Optional[torch.Tensor] = None
    _opt_is_fused_adamw = (
        isinstance(optimizer, torch.optim.AdamW)
        and bool(optimizer.defaults.get("fused", False))
        and _device_of(model).type == "cuda"
    )
    if _opt_is_fused_adamw:
        _clip_inv_scale_buf = torch.ones((), device=_device_of(model), dtype=torch.float32)
        _clip_found_inf_buf = torch.zeros((), device=_device_of(model), dtype=torch.float32)

    while global_step < total_steps:
        if (cfg.deadline_unix is not None and time.time() > cfg.deadline_unix) or (
            active_deadline is not None and time.perf_counter() > active_deadline
        ):
            print(
                f"[engine] deadline reached after {time.perf_counter() - t0:.1f}s "
                f"(tokens={tokens_seen}, step={global_step}/{total_steps}); "
                "stopping before starting a new optimizer step", flush=True)
            break
        iterations += 1
        if iterations > iteration_cap:
            raise RuntimeError(
                f"training stopped after {iterations} iterations with only "
                f"{global_step}/{total_steps} optimizer steps completed — too many "
                f"consecutive non-finite gradient steps; aborting rather than hanging forever"
            )
        step = global_step + 1  # optimizer-step index used for logs/cadence
        model.train()
        if not use_in_bwd:
            optimizer.zero_grad(set_to_none=True)
        # Accumulators stay as detached tensors; no per-micro-step host sync.
        main_sum = torch.zeros((), device=_device_of(model))
        aux_sum = torch.zeros((), device=_device_of(model))
        z_sum = torch.zeros((), device=_device_of(model))
        stats_sum = None
        micro_done = 0
        for micro_idx in range(cfg.gradient_accumulation_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                if dl is None or use_prefetch:
                    raise
                data_iter = iter(dl)
                batch = next(data_iter)
            ids = batch["input_ids"] if use_prefetch else batch["input_ids"].to(cfg.device, non_blocking=True)
            labels = batch["labels"] if use_prefetch else batch["labels"].to(cfg.device, non_blocking=True)
            sync_ctx = (
                ddp_model.no_sync()
                if ddp_model is not None and micro_idx < cfg.gradient_accumulation_steps - 1
                else contextlib.nullcontext()
            )
            with sync_ctx:
                with torch.autocast(device_type=_device_of(model).type, dtype=amp_dtype, enabled=use_amp):
                    total_loss, n_tok, moe_stats = joint_loss(ids, labels)
                    lm_loss = total_loss / n_tok.clamp_min(1)
                    aux_loss = (
                        moe_stats.aux_loss
                        if moe_stats is not None and moe_stats.aux_loss is not None
                        else lm_loss.new_zeros(())
                    )
                    z_loss = (
                        moe_stats.z_loss
                        if moe_stats is not None and moe_stats.z_loss is not None
                        else lm_loss.new_zeros(())
                    )
                    loss = lm_loss + aux_loss + z_loss
                use_moe_inplace_ga = (
                    ddp_model is None
                    and cfg.gradient_accumulation_steps > 1
                    and micro_idx > 0
                    and not cfg.elastic_training
                )
                if use_in_bwd:
                    optimizer.begin_in_backward_step(
                        active=(micro_idx == cfg.gradient_accumulation_steps - 1),
                        grad_clip=cfg.grad_clip_norm,
                    )
                with moe_inplace_grad_accum(use_moe_inplace_ga):
                    if use_scaler:
                        scaler.scale(loss / cfg.gradient_accumulation_steps).backward()
                    else:
                        (loss / cfg.gradient_accumulation_steps).backward()
            tokens_seen += ids.numel()
            micro_done += 1
            main_sum = main_sum + lm_loss.detach()
            aux_sum = aux_sum + aux_loss.detach()
            z_sum = z_sum + z_loss.detach()
            if moe_stats is not None:
                if stats_sum is None:
                    stats_sum = {
                        "counts": moe_stats.counts.detach().clone(),
                        "entropy": moe_stats.entropy.detach().clone(),
                        "dropped": moe_stats.dropped.detach().clone(),
                        "aux": moe_stats.aux_loss.detach().clone() if moe_stats.aux_loss is not None else moe_stats.counts.new_zeros(()),
                        "z": moe_stats.z_loss.detach().clone() if moe_stats.z_loss is not None else moe_stats.counts.new_zeros(()),
                        "num_assignments": int(moe_stats.num_assignments),
                    }
                else:
                    stats_sum["counts"] += moe_stats.counts.detach()
                    stats_sum["entropy"] += moe_stats.entropy.detach()
                    stats_sum["dropped"] += moe_stats.dropped.detach()
                    if moe_stats.aux_loss is not None:
                        stats_sum["aux"] += moe_stats.aux_loss.detach()
                    if moe_stats.z_loss is not None:
                        stats_sum["z"] += moe_stats.z_loss.detach()
                    stats_sum["num_assignments"] += int(moe_stats.num_assignments)

        if use_in_bwd:
            optimizer.step()
            gn_val = optimizer.last_in_backward_grad_norm()
            grad_norm = gn_val
            is_finite = math.isfinite(gn_val)
            spike = False
            skipped = False
        elif use_scaler:
            scaler.unscale_(optimizer)
            grad_norm, gn_val = fast_clip_grad_norm_(
                train_module.parameters(), cfg.grad_clip_norm, return_float=True
            )
            is_finite = math.isfinite(gn_val)
            spike = (
                is_finite
                and cfg.grad_spike_threshold is not None
                and grad_norm_ema is not None
                and global_step >= max(5, cfg.warmup_steps)
                and gn_val > float(cfg.grad_spike_threshold) * grad_norm_ema
            )
            if spike:
                skipped = True
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
            else:
                scaler.step(optimizer)   # no-op when non-finite grads were found
                scaler.update()
                skipped = not is_finite
        else:
            defer_clip_scale = (
                cfg.grad_clip_norm > 0.0
                and (isinstance(optimizer, (Int8AdamW, MiniAdamW, MuonAdamW)) or _opt_is_fused_adamw)
                and (torch.nn.utils.clip_grad_norm_ is _ORIG_CLIP_GRAD_NORM)
            )
            grad_norm, gn_val = fast_clip_grad_norm_(
                train_module.parameters(), cfg.grad_clip_norm, return_float=True,
                apply_scale=not defer_clip_scale,
            )
            is_finite = math.isfinite(gn_val)
            spike = (
                is_finite
                and cfg.grad_spike_threshold is not None
                and grad_norm_ema is not None
                and global_step >= max(5, cfg.warmup_steps)
                and gn_val > float(cfg.grad_spike_threshold) * grad_norm_ema
            )
            if is_finite and not spike:
                if defer_clip_scale:
                    max_n = float(cfg.grad_clip_norm)
                    clip_scale = (max_n / (gn_val + 1e-6)) if (max_n >= 0.0 and gn_val > max_n) else 1.0
                    clip_scale = min(1.0, clip_scale)
                    if _opt_is_fused_adamw:
                        if clip_scale < 1.0 and clip_scale > 0.0:
                            _clip_inv_scale_buf.fill_(1.0 / clip_scale)
                            optimizer.grad_scale = _clip_inv_scale_buf
                            optimizer.found_inf = _clip_found_inf_buf
                        else:
                            optimizer.grad_scale = None
                            optimizer.found_inf = None
                        try:
                            optimizer.step()
                        finally:
                            optimizer.grad_scale = None
                            optimizer.found_inf = None
                    else:
                        optimizer.step(grad_scale=clip_scale)
                else:
                    optimizer.step()
                skipped = False
            else:
                # Non-finite or spike grads: refuse to poison the weights;
                # treat exactly like a GradScaler skip — LR schedule not advanced.
                skipped = True
        if skipped:
            reason = "gradient spike" if spike else "non-finite gradient norm"
            print(
                f"[step {step}] {reason} ({gn_val}); "
                "optimizer step and LR schedule SKIPPED (weights unchanged)",
                flush=True,
            )
            history.append({
                "step": step,
                "iteration": iterations,
                "tokens_seen": tokens_seen,
                "grad_norm": gn_val if is_finite else None,
                "skipped": True,
            })
            continue
        if is_finite:
            grad_norm_ema = gn_val if grad_norm_ema is None else (0.9 * grad_norm_ema + 0.1 * gn_val)
        if cfg.fp8:
            update_fp8_scales(core)
        scheduler.step()
        core.update_moe_biases()
        global_step += 1

        if is_main and cfg.progress_log_seconds > 0 and (time.perf_counter() - last_progress_log) >= cfg.progress_log_seconds:
            elapsed = time.perf_counter() - t0
            rate = tokens_seen / max(elapsed, 1e-9)
            remaining_tokens = max(0, (total_steps - global_step) * cfg.batch_size
                                   * cfg.sequence_length * cfg.gradient_accumulation_steps)
            eta = remaining_tokens / rate if rate > 0 else float("inf")
            print(
                f"[progress] {elapsed:.0f}s elapsed | tokens={tokens_seen} | "
                f"step {global_step}/{total_steps} | tokens/s={rate:.0f} | eta_s={eta:.0f}",
                flush=True)
            last_progress_log = time.perf_counter()

        if is_main and step % cfg.log_every_steps == 0:
            elapsed = time.perf_counter() - t0
            lr = scheduler.optimizer.param_groups[0]["lr"]
            main_loss = float((main_sum / max(1, micro_done)).item())
            entry = {
                "step": step,
                "iteration": iterations,
                "tokens_seen": tokens_seen,
                "lr": lr,
                "grad_norm": float(grad_norm),
                "main_loss": round(main_loss, 6),
                "elapsed_s": round(elapsed, 2),
            }
            entry.update(_moe_log_fields(stats_sum, micro_done))
            history.append(entry)
            moe_txt = ""
            if "aux_loss" in entry:
                moe_txt = (
                    f" aux={entry['aux_loss']:.4f} z={entry['router_z_loss']:.4f}"
                    f" active_experts={entry['active_experts']}"
                    f" imbalance={entry['expert_load_imbalance']:.2f}"
                    f" dropped={entry['dropped_tokens']}"
                )
            print(
                f"[step {step}] tokens={tokens_seen} lr={lr:.2e} "
                f"loss={main_loss:.4f} gnorm={float(grad_norm):.2f}{moe_txt}"
            )

        if is_main and step % cfg.checkpoint_every_steps == 0:
            if not gc.isenabled():
                gc.collect()
            save_training_checkpoint(model, optimizer, scheduler, out_dir / f"ckpt-{step}",
                                     global_step=step, tokens_seen=tokens_seen,
                                     tokenizer_fingerprint=cfg.tokenizer_fingerprint,
                                     scheduler_name=cfg.scheduler,
                                     precision=cfg.precision,
                                     grad_scaler=scaler if use_scaler else None)

        if is_main and step % cfg.eval_every_steps == 0 and val_data is not None:
            model.eval()
            with torch.no_grad():
                from torch.utils.data import DataLoader as _DL
                vdl = _DL(val_data, batch_size=cfg.batch_size, shuffle=False,
                          collate_fn=collate, drop_last=(len(val_data) >= cfg.batch_size))
                tot, cnt = 0.0, 0
                for batch in vdl:
                    ids = batch["input_ids"].to(cfg.device, non_blocking=True)
                    labels = batch["labels"].to(cfg.device, non_blocking=True)
                    with torch.autocast(device_type=_device_of(model).type, dtype=amp_dtype,
                                        enabled=use_amp):
                        hidden = model(input_ids=ids, output_hidden_only=True, return_aux=False)
                        total_loss, n_tok = chunked_linear_cross_entropy(
                            hidden, labels,
                            _head_out_proj_weight(core),
                            core.embed_tokens.embedding_weight,
                            chunk_size=cfg.ce_chunk_size,
                            softcap=core.config.final_logit_softcap,
                        )
                    tot += float(total_loss.item())
                    cnt += int(n_tok.item())
                if cnt > 0:
                    val_loss = tot / cnt
                    history.append({"step": step, "val_loss": val_loss})
                    print(f"[step {step}] val_loss={val_loss:.4f}")
                else:
                    warnings.warn(
                        f"validation skipped at step {step}: zero supervised tokens evaluated",
                        UserWarning,
                        stacklevel=2,
                    )

    if is_main and cfg.save_final_checkpoint:
        save_training_checkpoint(model, optimizer, scheduler, out_dir / "ckpt-final",
                                 global_step=global_step, tokens_seen=tokens_seen,
                                 tokenizer_fingerprint=cfg.tokenizer_fingerprint,
                                 scheduler_name=cfg.scheduler,
                                 precision=cfg.precision,
                                 grad_scaler=scaler if use_scaler else None)
        print(f"[engine] final checkpoint saved to {out_dir / 'ckpt-final'}", flush=True)

    if is_main:
        history.append({"step": global_step, "tokens_seen": int(tokens_seen), "final": True})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    return model, history
