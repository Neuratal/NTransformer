# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Neuratal Transformer Contributors
"""Self-speculative & draft-model speculative decoding (Leviathan et al., 2023).

Uses either an explicit ``draft_model`` OR a zero-extra-VRAM Elastic Submodel
(``draft_slice`` via :func:`neuratal.elastic.elastic_slice`) to propose ``gamma``
tokens autoregressively, then verifies all ``gamma`` tokens in a single parallel
target forward pass. Guarantees exact greedy equivalence and exact distribution
preservation under sampling.
"""

from __future__ import annotations

import contextlib
from typing import Any, Optional

import torch

from neuratal.elastic import ElasticSliceSpec, elastic_slice
from neuratal.model.cache import create_cache
from neuratal.model.generation import _sample_next
from neuratal.model.model import NeuratalModel


def _probs_from_logits(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
) -> torch.Tensor:
    scaled = logits.float() / float(temperature)
    if top_k is not None:
        k = min(top_k, scaled.size(-1))
        thr = torch.topk(scaled, k, dim=-1).values[..., -1, None]
        scaled = scaled.masked_fill(scaled < thr, float("-inf"))
    if top_p is not None and float(top_p) < 1.0:
        sorted_l, sorted_i = torch.sort(scaled, descending=True, dim=-1)
        sorted_p = torch.softmax(sorted_l, dim=-1)
        cum_p = torch.cumsum(sorted_p, dim=-1)
        remove = (cum_p - sorted_p) >= float(top_p)
        remove[..., 0] = False
        scaled = scaled.masked_fill(remove.scatter(1, sorted_i, remove), float("-inf"))
    return torch.softmax(scaled, dim=-1)


def _snapshot_cache(cache) -> dict[str, Any]:
    snap: dict[str, Any] = {"length": cache._length}
    if hasattr(cache, "_states") and cache._states:
        snap["states"] = [s.clone() if s is not None else None for s in cache._states]
    return snap


def _restore_cache(cache, snap: dict[str, Any], target_len: int) -> None:
    cache._length = target_len
    cache._pending = 0
    if "states" in snap and hasattr(cache, "_states") and cache._states:
        for i, s in enumerate(snap["states"]):
            if s is not None:
                cache._states[i].copy_(s)


@torch.no_grad()
def generate_speculative(
    model: NeuratalModel,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    draft_slice: ElasticSliceSpec | float | None = 0.5,
    draft_model: Optional[NeuratalModel] = None,
    num_speculative_tokens: int = 4,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
    return_stats: bool = False,
):
    """Speculative autoregressive decoding with zero-VRAM elastic drafting or a draft model."""
    if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    if input_ids.dim() != 2 or input_ids.size(0) != 1 or input_ids.size(1) < 1:
        raise ValueError(f"speculative decoding requires [1, seq>=1], got {tuple(input_ids.shape)}")
    if num_speculative_tokens < 1:
        raise ValueError(f"num_speculative_tokens must be >= 1, got {num_speculative_tokens}")
    if draft_model is None and draft_slice is None:
        raise ValueError("provide either draft_slice or draft_model")
    if do_sample:
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if top_k is not None and (not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1):
            raise ValueError(f"top_k must be an integer >= 1 when set, got {top_k}")
        if top_p is not None and (not isinstance(top_p, (int, float)) or isinstance(top_p, bool) or not (0.0 < float(top_p) <= 1.0)):
            raise ValueError(f"top_p must be in (0, 1] when set, got {top_p}")

    cfg = model.config
    if eos_token_id is None:
        eos_token_id = cfg.eos_token_id
    use_cache_flag = bool(cfg.use_cache)
    if not use_cache_flag:
        raise ValueError("generate_speculative requires config.use_cache=True")

    was_training = model.training
    model.eval()
    draft_was_training = draft_model.training if draft_model is not None else False
    if draft_model is not None:
        draft_model.eval()

    try:
        prompt_len = input_ids.size(1)
        max_total = prompt_len + max_new_tokens
        generated = torch.empty((1, max_total), dtype=input_ids.dtype, device=input_ids.device)
        generated[:, :prompt_len] = input_ids
        cur_len = prompt_len

        target_cache = create_cache(cfg)
        draft_runner = draft_model if draft_model is not None else model
        draft_cache = create_cache(draft_runner.config)

        # Prefill target and draft
        target_next_raw = model(
            input_ids, past_key_values=target_cache, last_position_only=True
        ).logits[:, -1, :]
        target_next_logits = target_next_raw.float() if do_sample else target_next_raw

        draft_ctx_fn = (
            (lambda: elastic_slice(model, draft_slice))
            if draft_model is None
            else contextlib.nullcontext
        )
        with draft_ctx_fn():
            draft_next_raw = draft_runner(
                input_ids, past_key_values=draft_cache, last_position_only=True
            ).logits[:, -1, :]
            draft_next_logits = draft_next_raw.float() if do_sample else draft_next_raw

        pending_token: Optional[torch.Tensor] = None  # [1, 1] token not yet in caches
        total_drafted = 0
        total_accepted = 0
        target_steps = 1  # prefill

        while cur_len < max_total:
            rem = max_total - cur_len
            gamma = min(num_speculative_tokens, rem)

            # Check if we need to sync caches before drafting (for GDN/hybrid, fallback safely)
            if cur_len + gamma > cfg.max_position_embeddings:
                break

            # Snapshot cache length (and GDN states if any) before drafting/target forward
            d_snap = _snapshot_cache(draft_cache) if draft_runner.config.attention_type != "gqa" else None
            d_base_len = draft_cache.get_seq_length()

            with draft_ctx_fn():
                if pending_token is not None:
                    q_cur = draft_runner(
                        pending_token, past_key_values=draft_cache, last_position_only=True
                    ).logits[:, -1, :]
                    if do_sample:
                        q_cur = q_cur.float()
                else:
                    q_cur = draft_next_logits

                draft_tokens_list: list[torch.Tensor] = []
                draft_logits_list: list[torch.Tensor] = []
                for j in range(gamma):
                    if do_sample:
                        draft_logits_list.append(q_cur)
                        d_tok = _sample_next(q_cur, temperature, top_k, top_p, None, generator, input_ids.device)
                    else:
                        d_tok = q_cur.argmax(dim=-1)
                    draft_tokens_list.append(d_tok)
                    if j + 1 < gamma:
                        q_cur = draft_runner(
                            d_tok.unsqueeze(1), past_key_values=draft_cache, last_position_only=True
                        ).logits[:, -1, :]
                        if do_sample:
                            q_cur = q_cur.float()

            draft_tokens = torch.stack(draft_tokens_list, dim=1)  # [1, gamma]
            total_drafted += gamma

            t_snap = _snapshot_cache(target_cache) if cfg.attention_type != "gqa" else None
            t_base_len = target_cache.get_seq_length()

            if pending_token is not None:
                target_in = torch.cat([pending_token, draft_tokens], dim=1)  # [1, 1 + gamma]
                verify_raw = model(target_in, past_key_values=target_cache).logits
                if do_sample:
                    verify_logits = verify_raw.float()
                    p_logits_list = [verify_logits[:, j, :] for j in range(gamma)]
                    bonus_logits = verify_logits[:, gamma, :]
                else:
                    verify_ids = verify_raw.argmax(dim=-1)  # [1, 1 + gamma]
                    target_ids_gamma = verify_ids[:, :gamma]
                    bonus_tok_greedy = verify_ids[:, gamma]
            else:
                verify_raw = model(draft_tokens, past_key_values=target_cache).logits
                if do_sample:
                    verify_logits = verify_raw.float()
                    p_logits_list = [target_next_logits] + [verify_logits[:, j, :] for j in range(gamma - 1)]
                    bonus_logits = verify_logits[:, gamma - 1, :]
                else:
                    first_id = target_next_logits.argmax(dim=-1, keepdim=True)  # [1, 1]
                    verify_ids = verify_raw.argmax(dim=-1)  # [1, gamma]
                    target_ids_gamma = torch.cat([first_id, verify_ids[:, : gamma - 1]], dim=1)
                    bonus_tok_greedy = verify_ids[:, gamma - 1]
            target_steps += 1

            # Verify drafted tokens
            n_accepted = 0
            corrected_tok: Optional[torch.Tensor] = None
            if not do_sample:
                # Single GPU->CPU sync for all gamma comparisons instead of gamma separate syncs
                t_list = target_ids_gamma[0].tolist()
                d_list = draft_tokens[0].tolist()
                for j in range(gamma):
                    if t_list[j] == d_list[j]:
                        n_accepted += 1
                    else:
                        corrected_tok = target_ids_gamma[:, j]
                        break
            else:
                for j in range(gamma):
                    d_tok = draft_tokens_list[j]
                    p_l = p_logits_list[j]
                    p_prob = _probs_from_logits(p_l, temperature=temperature, top_k=top_k, top_p=top_p)
                    q_prob = _probs_from_logits(draft_logits_list[j], temperature=temperature, top_k=top_k, top_p=top_p)
                    d_id = int(d_tok.item())
                    ratio = (p_prob[0, d_id] / q_prob[0, d_id].clamp_min(1e-12)).clamp(max=1.0)
                    u = torch.rand((), device=input_ids.device, generator=generator)
                    if u <= ratio:
                        n_accepted += 1
                    else:
                        diff = (p_prob - q_prob).clamp_min(0.0)
                        diff_sum = diff.sum()
                        if diff_sum > 1e-12:
                            corrected_tok = torch.multinomial(diff / diff_sum, num_samples=1, generator=generator).squeeze(1)
                        else:
                            corrected_tok = torch.multinomial(p_prob, num_samples=1, generator=generator).squeeze(1)
                        break

            total_accepted += n_accepted

            # Emit accepted tokens (checking EOS)
            hit_eos = False
            if n_accepted > 0:
                if not do_sample:
                    for j in range(n_accepted):
                        generated[:, cur_len] = draft_tokens[:, j]
                        cur_len += 1
                        if eos_token_id is not None and d_list[j] == eos_token_id:
                            hit_eos = True
                            break
                else:
                    for j in range(n_accepted):
                        tok = draft_tokens_list[j]
                        generated[:, cur_len] = tok
                        cur_len += 1
                        if eos_token_id is not None and int(tok.item()) == eos_token_id:
                            hit_eos = True
                            break
            if hit_eos or cur_len >= max_total:
                break

            if n_accepted == gamma:
                # All gamma tokens accepted -> sample/argmax bonus token!
                if not do_sample:
                    bonus_tok = bonus_tok_greedy
                else:
                    bonus_tok = _sample_next(bonus_logits, temperature, top_k, top_p, None, generator, input_ids.device)
                generated[:, cur_len] = bonus_tok
                cur_len += 1
                if eos_token_id is not None and int(bonus_tok.item()) == eos_token_id:
                    break
                # Target cache already holds [..., d_0..d_{gamma-1}]; feed [d_{gamma-1}, bonus] to draft or set pending_token!
                # Wait: draft_cache only processed up to d_{gamma-2}; let draft catch up on d_{gamma-1} now
                with draft_ctx_fn():
                    _ = draft_runner(
                        draft_tokens_list[-1].unsqueeze(1),
                        past_key_values=draft_cache,
                        last_position_only=True,
                    )
                pending_token = bonus_tok.unsqueeze(1)
            else:
                # Rejected at n_accepted -> emit corrected_tok and rewind caches to base + n_accepted (+1 if pending_token was fed)
                assert corrected_tok is not None
                generated[:, cur_len] = corrected_tok
                cur_len += 1
                if eos_token_id is not None and int(corrected_tok.item()) == eos_token_id:
                    break
                valid_cache_len = cur_len - 1  # excludes corrected_tok
                accepted_prefix = draft_tokens[:, :n_accepted]
                replay_tokens = (
                    torch.cat([pending_token, accepted_prefix], dim=1)
                    if pending_token is not None
                    else accepted_prefix
                )
                if t_snap is not None:
                    _restore_cache(target_cache, t_snap, t_base_len)
                    if replay_tokens.numel() > 0:
                        _ = model(replay_tokens, past_key_values=target_cache, last_position_only=True)
                else:
                    target_cache._length = valid_cache_len
                    target_cache._pending = 0
                if d_snap is not None:
                    _restore_cache(draft_cache, d_snap, d_base_len)
                    if replay_tokens.numel() > 0:
                        with draft_ctx_fn():
                            _ = draft_runner(replay_tokens, past_key_values=draft_cache, last_position_only=True)
                else:
                    draft_cache._length = valid_cache_len
                    draft_cache._pending = 0
                pending_token = corrected_tok.unsqueeze(1)

        out = generated[:, :cur_len]
        if return_stats:
            stats = {
                "generated_tokens": cur_len - prompt_len,
                "total_drafted": total_drafted,
                "total_accepted": total_accepted,
                "acceptance_rate": total_accepted / max(1, total_drafted),
                "target_forward_calls": target_steps,
                "tokens_per_target_call": (cur_len - prompt_len) / max(1, target_steps),
            }
            return out, stats
        return out
    finally:
        model.train(was_training)
        if draft_model is not None:
            draft_model.train(draft_was_training)
