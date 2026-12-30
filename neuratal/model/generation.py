# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Autoregressive generation: greedy, top-k, top-p (nucleus), min-p, repetition penalty.

The model's ``config.use_cache`` is honored; a fresh cache matching
``config.attention_type`` (``KVCache``, ``DeltaNetCache``, or ``HybridCache``)
is used for each call via :func:`create_cache`.
"""

from __future__ import annotations

from typing import Optional

import torch

from neuratal.config import NeuratalConfig
from neuratal.model.cache import create_cache
from neuratal.model.model import NeuratalModel


def _select_next(
    logits: torch.Tensor,
    *,
    do_sample: bool,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
    min_p: Optional[float],
    generator: Optional[torch.Generator],
    device: torch.device,
) -> torch.Tensor:
    """Choose the next token ids for a [B, vocab] fp32 logit tensor."""
    if not do_sample:
        return logits.argmax(dim=-1)
    return _sample_next(logits, temperature, top_k, top_p, min_p, generator, device)


def _apply_repetition_penalty(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    if penalty == 1.0 or token_ids.numel() == 0:
        return logits
    logits = logits.clone()
    score = torch.gather(logits, 1, token_ids)
    score = torch.where(score < 0, score * penalty, score / penalty)
    logits.scatter_(1, token_ids, score)
    return logits


@torch.no_grad()
def generate(
    model: NeuratalModel,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    min_p: Optional[float] = None,
    repetition_penalty: float = 1.0,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
    experimental_cuda_graphs: bool = False,
) -> torch.Tensor:
    if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be an integer >= 1, got {max_new_tokens}")
    if not isinstance(temperature, (int, float)) or temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if top_k is not None and (not isinstance(top_k, int) or top_k < 1):
        raise ValueError(f"top_k must be an integer >= 1 when set, got {top_k}")
    if top_p is not None and (not isinstance(top_p, (int, float)) or not (0.0 < float(top_p) <= 1.0)):
        raise ValueError(f"top_p must be in (0, 1] when set, got {top_p}")
    if min_p is not None and (not isinstance(min_p, (int, float)) or not (0.0 <= float(min_p) <= 1.0)):
        raise ValueError(f"min_p must be in [0, 1] when set, got {min_p}")
    if not isinstance(repetition_penalty, (int, float)) or float(repetition_penalty) <= 0.0:
        raise ValueError(f"repetition_penalty must be > 0, got {repetition_penalty}")
    if input_ids.dim() != 2 or input_ids.size(1) < 1:
        raise ValueError(f"input_ids must be 2-D [batch, seq] with seq >= 1, got shape {tuple(input_ids.shape)}")

    cfg: NeuratalConfig = model.config
    if eos_token_id is None:
        eos_token_id = cfg.eos_token_id
    if pad_token_id is None:
        pad_token_id = cfg.pad_token_id
    fill_id = pad_token_id if pad_token_id is not None else (eos_token_id if eos_token_id is not None else 0)

    was_training = model.training
    model.eval()
    try:
        if experimental_cuda_graphs:
            return _generate_cuda_graph(
                model, input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample, temperature=temperature,
                top_k=top_k, top_p=top_p, min_p=min_p,
                repetition_penalty=float(repetition_penalty),
                eos_token_id=eos_token_id, pad_token_id=pad_token_id,
                generator=generator, fill_id=fill_id,
            )

        batch_size, prompt_len = input_ids.shape
        cache = create_cache(cfg) if cfg.use_cache else None
        # Preallocated O(T) buffer instead of O(T^2) torch.cat per step.
        generated = torch.empty(
            (batch_size, prompt_len + max_new_tokens),
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        generated[:, :prompt_len] = input_ids
        cur_len = prompt_len
        finished = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)
        rep_pen = float(repetition_penalty)

        fast_greedy = (not do_sample) and (rep_pen == 1.0)
        for step in range(max_new_tokens):
            if cache is not None:
                step_ids = generated[:, :cur_len] if step == 0 else generated[:, cur_len - 1 : cur_len]
                out = model(step_ids, past_key_values=cache, last_position_only=True)
            else:
                out = model(generated[:, :cur_len], last_position_only=True)
            last_logits = out.logits[:, -1, :]
            if fast_greedy:
                next_tokens = last_logits.argmax(dim=-1)
            else:
                next_logits = last_logits.float()
                if rep_pen != 1.0:
                    next_logits = _apply_repetition_penalty(next_logits, generated[:, :cur_len], rep_pen)
                next_tokens = _select_next(
                    next_logits, do_sample=do_sample, temperature=temperature,
                    top_k=top_k, top_p=top_p, min_p=min_p,
                    generator=generator, device=input_ids.device,
                )

            if eos_token_id is not None:
                if batch_size == 1:
                    generated[:, cur_len] = next_tokens
                    cur_len += 1
                    if int(next_tokens.item()) == eos_token_id:
                        break
                else:
                    next_tokens = torch.where(
                        finished, torch.full_like(next_tokens, fill_id), next_tokens
                    )
                    generated[:, cur_len] = next_tokens
                    cur_len += 1
                    finished = finished | (next_tokens == eos_token_id)
                    if bool(finished.all()):
                        break
            else:
                generated[:, cur_len] = next_tokens
                cur_len += 1
        return generated[:, :cur_len]
    finally:
        model.train(was_training)


def _generate_cuda_graph(
    model: NeuratalModel,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
    min_p: Optional[float],
    repetition_penalty: float,
    eos_token_id: Optional[int],
    pad_token_id: Optional[int],
    generator: Optional[torch.Generator],
    fill_id: int,
) -> torch.Tensor:
    from neuratal.model.graph_decode import GraphDecodeSession

    if input_ids.size(0) != 1:
        raise ValueError(f"experimental_cuda_graphs requires batch size 1, got {input_ids.size(0)}")
    if input_ids.device.type != "cuda":
        raise ValueError("experimental_cuda_graphs requires a CUDA device")

    prompt_len = input_ids.size(1)
    generated = torch.empty(
        (1, prompt_len + max_new_tokens),
        dtype=input_ids.dtype,
        device=input_ids.device,
    )
    generated[:, :prompt_len] = input_ids
    cur_len = prompt_len

    fast_greedy = (not do_sample) and (repetition_penalty == 1.0)
    session = GraphDecodeSession(model, input_ids, max_new_tokens, greedy=fast_greedy)
    try:
        if fast_greedy:
            next_tokens = session.prefill_logits.argmax(dim=-1)
            for step in range(max_new_tokens):
                generated[:, cur_len] = next_tokens
                cur_len += 1
                if eos_token_id is not None and int(next_tokens.item()) == eos_token_id:
                    break
                if step + 1 < max_new_tokens:
                    next_tokens = session.step_greedy(next_tokens)
            return generated[:, :cur_len]

        logits = session.prefill_logits.unsqueeze(0) if session.prefill_logits.dim() == 1 else session.prefill_logits  # [1, vocab] fp32
        for step in range(max_new_tokens):
            step_logits = logits
            if repetition_penalty != 1.0:
                step_logits = _apply_repetition_penalty(step_logits, generated[:, :cur_len], repetition_penalty)
            next_tokens = _select_next(
                step_logits, do_sample=do_sample, temperature=temperature,
                top_k=top_k, top_p=top_p, min_p=min_p,
                generator=generator, device=input_ids.device,
            )
            generated[:, cur_len] = next_tokens
            cur_len += 1
            if eos_token_id is not None and int(next_tokens.item()) == eos_token_id:
                break
            if step + 1 < max_new_tokens:
                next_raw = session.step_tensor(next_tokens)
                logits = next_raw.unsqueeze(0) if next_raw.dim() == 1 else next_raw
        return generated[:, :cur_len]
    finally:
        session.close()


def _sample_next(
    logits: torch.Tensor,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
    min_p: Optional[float],
    generator: Optional[torch.Generator],
    device: torch.device,
) -> torch.Tensor:
    logits = logits / float(temperature)
    if top_k is not None:
        k = min(top_k, logits.size(-1))
        threshold = torch.topk(logits, k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    if min_p is not None and float(min_p) > 0.0:
        probs_pre = torch.softmax(logits, dim=-1)
        p_max = probs_pre.max(dim=-1, keepdim=True).values
        logits = logits.masked_fill(probs_pre < float(min_p) * p_max, float("-inf"))
    if top_p is not None and float(top_p) < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep at least the top token
        sorted_remove = (cumulative_probs - sorted_probs) >= float(top_p)
        sorted_remove[..., 0] = False
        remove_mask = sorted_remove.scatter(1, sorted_indices, sorted_remove)
        logits = logits.masked_fill(remove_mask, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if generator is not None:
        gen_dev = generator.device
        if gen_dev.type != device.type or (gen_dev.type == "cuda" and (gen_dev.index or 0) != (device.index or 0)):
            raise ValueError(
                f"generator is on {generator.device} but input_ids are on {device}; "
                "pass a generator on the same device (e.g. torch.Generator(device).manual_seed(...))"
            )
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1)
