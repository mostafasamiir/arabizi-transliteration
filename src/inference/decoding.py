"""Greedy and beam-search decoding for autoregressive models (M3, M4).

Owner: Member 3. Rules from INTERFACES.md §7.1:

* during training M3/M4 are scored with **greedy** decoding;
* final decoding is **beam search, beam 5, length penalty 0.6**;
* the output of a chunk is at most ``floor(1.3 × chunk length + 10)``
  characters, so decoding always stops (:func:`max_output_length`).

The functions are model-agnostic. A model provides

``step(tokens, state) -> (log_probs, state)``
    one decoder step for ``N`` hypotheses: ``tokens`` is ``LongTensor[N]``
    (the previous output token), ``log_probs`` is ``[N, V]``;
``reorder(state, index) -> state``
    select / repeat hypotheses (``index`` is ``LongTensor[N']``), used by
    beam search to expand the batch to ``B × K`` and follow back-pointers.

Beam stopping (``stop``): ``k_finished`` (the team setting) ends an item once
``beam_size`` hypotheses have produced ``<eos>``; ``bounded`` ends it only when
no live path could still beat the best finished one. ``stats`` records why
each item stopped, and ``n_best`` returns ranked candidates.

Length penalty (GNMT, Wu et al. 2016): a finished hypothesis of length
``L`` (output characters + ``<eos>``) is ranked by
``log P / ((5 + L) / 6) ** alpha`` with ``alpha = 0.6``. Without it beam
search prefers short outputs, because every extra character lowers log P.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import torch

StepFn = Callable[[torch.Tensor, Any], tuple[torch.Tensor, Any]]
ReorderFn = Callable[[Any, torch.Tensor], Any]


def max_output_length(source_length: int) -> int:
    """INTERFACES §7.1 cap: ``floor(1.3 * n + 10)`` output characters.

    >>> max_output_length(0), max_output_length(100), max_output_length(256)
    (10, 140, 342)
    """
    return math.floor(1.3 * int(source_length) + 10)


def length_penalty(length: int, alpha: float = 0.6) -> float:
    """GNMT length normaliser ``((5 + L) / 6) ** alpha`` (1.0 for L = 1)."""
    return ((5.0 + length) / 6.0) ** alpha


def _ban(log_probs: torch.Tensor, banned_ids: Sequence[int]) -> torch.Tensor:
    log_probs = log_probs.float()
    if banned_ids:
        log_probs = log_probs.clone()
        log_probs[:, list(banned_ids)] = -math.inf
    return log_probs


@torch.no_grad()
def greedy_decode(step: StepFn, state: Any, *, max_lengths: Sequence[int], sos_id: int, eos_id: int,
                  device: torch.device | str = "cpu", banned_ids: Sequence[int] = ()) -> list[list[int]]:
    """Pick the most likely token at every step; returns IDs without ``<sos>``/``<eos>``."""
    batch = len(max_lengths)
    caps = [int(n) for n in max_lengths]
    tokens = torch.full((batch,), sos_id, dtype=torch.long, device=device)
    outputs: list[list[int]] = [[] for _ in range(batch)]
    done = [cap <= 0 for cap in caps]
    t = 0
    while not all(done):
        log_probs, state = step(tokens, state)
        best = _ban(log_probs, banned_ids).argmax(dim=-1)
        chosen = best.tolist()
        for b, token in enumerate(chosen):
            if done[b]:
                continue
            if token == eos_id:
                done[b] = True
            else:
                outputs[b].append(token)
                if len(outputs[b]) >= caps[b]:
                    done[b] = True
        tokens = best
        t += 1
    return outputs


STOP_MODES = ("k_finished", "bounded")


def _live_bound(raw_score: float, cap: int, alpha: float) -> float:
    """Best normalised score a live hypothesis could still reach.

    Log-probabilities are never positive, so a live path's raw score can only
    go down, and the length normaliser grows with length (``alpha >= 0``).
    The most it can gain is therefore to finish at the longest length the cap
    allows: ``raw / length_penalty(cap)``. (A positive raw score cannot come
    from log-softmax; it gets an infinite bound, so it never stops the search.)

    >>> round(_live_bound(-2.0, 10, 0.6), 4) == round(-2.0 / length_penalty(10, 0.6), 4)
    True
    """
    if raw_score > 0:
        return math.inf
    return raw_score / length_penalty(max(cap, 1), alpha)


@torch.no_grad()
def beam_search(step: StepFn, state: Any, reorder: ReorderFn, *, max_lengths: Sequence[int],
                sos_id: int, eos_id: int, beam_size: int = 5, alpha: float = 0.6,
                device: torch.device | str = "cpu", banned_ids: Sequence[int] = (),
                stop: str = "k_finished", stats: list | None = None,
                n_best: int | None = None) -> list:
    """Batched beam search with GNMT length penalty; returns the best IDs per item.

    ``state`` is the model state for the ``B`` items (not yet expanded).

    ``stop`` says when an item is finished:

    ``"k_finished"`` (default, the team setting in INTERFACES §7.1)
        once ``beam_size`` hypotheses have produced ``<eos>``. A path that is
        still alive can sometimes beat all of them (it has a longer length,
        so a larger normaliser); ``stats`` counts those cases.
    ``"bounded"``
        once the best finished score is at least the best score any live
        path could still reach (:func:`_live_bound`), so stopping never
        loses a better hypothesis that the beam still holds. Needs
        ``alpha >= 0``. It may take more steps.

    Either way an item also stops when no live path is left, or at its
    length cap (live paths are then finished as they are).

    ``stats``: if a list is given, one dict per item is appended (item
    order): ``reason`` (``k_finished``, ``bounded``, ``no_live`` or ``cap``),
    ``steps``, ``finished`` (hypotheses that ended), ``could_improve``
    (stopped while a live path's bound beat the best finished score; always
    False for ``bounded``), ``best_status`` (``eos`` or ``cap``) and
    ``best_length``.

    ``n_best``: return, per item, up to ``n_best`` distinct finished
    hypotheses, best first, as dicts ``{"ids", "log_prob", "score",
    "status"}`` (raw log-probability, normalised score, ``eos``/``cap``)
    instead of the single best ID list. It does not change the search.
    """
    if beam_size < 1:
        raise ValueError("beam_size must be at least 1")
    if stop not in STOP_MODES:
        raise ValueError(f"stop must be one of {STOP_MODES}")
    if stop == "bounded" and alpha < 0:
        raise ValueError("bounded stopping needs a nonnegative length-penalty alpha")
    if n_best is not None and n_best < 1:
        raise ValueError("n_best must be at least 1")
    batch, k = len(max_lengths), int(beam_size)
    caps = [int(n) for n in max_lengths]
    state = reorder(state, torch.arange(batch, device=device).repeat_interleave(k))
    tokens = torch.full((batch * k,), sos_id, dtype=torch.long, device=device)
    scores = torch.full((batch, k), -math.inf, device=device)
    scores[:, 0] = 0.0                       # all beams start identical: keep one alive
    history = torch.empty((batch, k, 0), dtype=torch.long, device=device)
    # finished[b]: (normalised score, ids, raw log-probability, "eos" | "cap")
    finished: list[list[tuple[float, list[int], float, str]]] = [[] for _ in range(batch)]
    done = [False] * batch
    reason = [""] * batch
    steps = [0] * batch
    could_improve = [False] * batch

    t = 0
    while True:
        # Finish items that hit their cap: alive beams are taken as they are.
        for b in range(batch):
            if not done[b] and t >= caps[b]:
                for j in range(k):
                    s = float(scores[b, j])
                    if s > -math.inf:
                        finished[b].append((s / length_penalty(t, alpha), history[b, j].tolist(), s, "cap"))
                done[b], reason[b], steps[b] = True, "cap", t
        if all(done):
            break

        log_probs, state = step(tokens, state)
        log_probs = _ban(log_probs, banned_ids)
        vocab = log_probs.shape[-1]
        cand = (scores.unsqueeze(-1) + log_probs.view(batch, k, vocab)).view(batch, k * vocab)
        top_scores, top_index = cand.topk(min(2 * k, k * vocab), dim=-1)
        top_scores_l, top_index_l = top_scores.tolist(), top_index.tolist()

        new_scores = torch.full((batch, k), -math.inf, device=device)
        parent = torch.zeros((batch, k), dtype=torch.long, device=device)
        new_tokens = torch.full((batch, k), eos_id, dtype=torch.long, device=device)
        for b in range(batch):
            if done[b]:
                continue
            filled = 0
            live: list[float] = []
            for s, flat in zip(top_scores_l[b], top_index_l[b]):
                if s == -math.inf:
                    break
                beam, token = divmod(flat, vocab)
                if token == eos_id:
                    finished[b].append((s / length_penalty(t + 1, alpha), history[b, beam].tolist(), s, "eos"))
                else:
                    new_scores[b, filled] = s
                    parent[b, filled] = beam
                    new_tokens[b, filled] = token
                    live.append(s)
                    filled += 1
                if filled == k:
                    break
            if filled == 0:
                done[b], reason[b] = True, "no_live"
            elif finished[b]:
                best_done = max(item[0] for item in finished[b])
                best_live = _live_bound(max(live), caps[b], alpha) if alpha >= 0 else math.inf
                if stop == "bounded":
                    if best_done >= best_live:
                        done[b], reason[b] = True, "bounded"
                elif len(finished[b]) >= k:
                    done[b], reason[b] = True, "k_finished"
                    could_improve[b] = best_live > best_done
            if done[b]:
                steps[b] = t + 1
        scores = new_scores
        history = torch.cat([history.gather(1, parent.unsqueeze(-1).expand(-1, -1, history.shape[-1])),
                             new_tokens.unsqueeze(-1)], dim=-1)
        flat_parent = (torch.arange(batch, device=device).unsqueeze(1) * k + parent).view(-1)
        state = reorder(state, flat_parent)
        tokens = new_tokens.view(-1)
        t += 1

    results: list = []
    for b in range(batch):
        ranked = sorted(finished[b], key=lambda item: item[0], reverse=True)
        if stats is not None:
            best = ranked[0] if ranked else None
            stats.append({"reason": reason[b], "steps": steps[b], "finished": len(ranked),
                          "could_improve": could_improve[b],
                          "best_status": best[3] if best else "none",
                          "best_length": len(best[1]) if best else 0})
        if n_best is None:
            results.append(ranked[0][1] if ranked else [])
            continue
        unique, seen = [], set()
        for score, ids, raw, status in ranked:
            key = tuple(ids)
            if key in seen:
                continue
            seen.add(key)
            unique.append({"ids": ids, "log_prob": raw, "score": score, "status": status})
            if len(unique) == n_best:
                break
        results.append(unique)
    return results
