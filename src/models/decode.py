"""Decoding and confidence for the CRNN.

- greedy_decode:  best path, collapse repeats, drop blanks (comparison point for E8).
- beam_decode:    grammar-constrained CTC prefix beam search (width 5). The country's plate formats
                  say what may follow a prefix (China: province, letter, then letters or digits);
                  only complete plates survive at the end.
- char_probs:     per-character probabilities from a Viterbi forced alignment of the decoded
                  string; plate confidence = their product (used for accept/review, E7).

All functions take log-probabilities of one plate as a (T, C) numpy array, blank = 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..countries import BLANK, DEFAULT, CountryProfile

NEG_INF = -math.inf


@dataclass
class Decoded:
    text: str
    ids: list[int]
    char_probs: list[float]

    @property
    def confidence(self) -> float:
        return float(np.prod(self.char_probs)) if self.char_probs else 0.0


def _logsumexp(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    m = max(a, b)
    return m + math.log1p(math.exp(-abs(a - b)))


def greedy_ids(log_probs: np.ndarray) -> list[int]:
    best = log_probs.argmax(axis=1)
    out, prev = [], BLANK
    for k in best:
        k = int(k)
        if k != BLANK and k != prev:
            out.append(k)
        prev = k
    return out


def beam_ids(log_probs: np.ndarray, beam_width: int = 5, prune: float = 1e-4, lengths: tuple[int, ...] | None = None,
             profile: CountryProfile = DEFAULT) -> list[int] | None:
    """CTC prefix beam search. Returns the best complete prefix, or None if none is complete.
    `lengths` limits the plate lengths, e.g. (7, 8) for blue and green plates; the default is the
    profile's (China: 7, all formats elsewhere)."""
    grammar = profile.grammar(lengths or profile.default_lengths)
    T, C = log_probs.shape
    log_prune = math.log(prune)
    # beams: prefix -> (log P ending in blank, log P ending in non-blank)
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG_INF)}
    for t in range(T):
        lp = log_probs[t]
        cand = [int(c) for c in np.nonzero(lp > log_prune)[0] if c != BLANK]
        nxt: dict[tuple[int, ...], list[float]] = {}

        def add(prefix, pb, pnb):
            cur = nxt.setdefault(prefix, [NEG_INF, NEG_INF])
            cur[0] = _logsumexp(cur[0], pb)
            cur[1] = _logsumexp(cur[1], pnb)

        for prefix, (pb, pnb) in beams.items():
            total = _logsumexp(pb, pnb)
            add(prefix, total + float(lp[BLANK]), NEG_INF)          # emit blank
            if prefix:                                                 # repeat last char, no new char
                add(prefix, NEG_INF, pnb + float(lp[prefix[-1]]))
            if len(prefix) >= grammar.max_len:
                continue
            allowed = grammar.allowed(prefix)
            for c in cand:
                if c not in allowed:
                    continue
                p = float(lp[c])
                if prefix and c == prefix[-1]:
                    add(prefix + (c,), NEG_INF, pb + p)               # repeated char needs a blank between
                else:
                    add(prefix + (c,), NEG_INF, total + p)
        ranked = sorted(nxt.items(), key=lambda kv: _logsumexp(*kv[1]), reverse=True)
        beams = {k: (v[0], v[1]) for k, v in ranked[:max(beam_width, 1)]}
    complete = [(k, _logsumexp(*v)) for k, v in beams.items() if grammar.complete(k)]
    if not complete:
        return None
    return list(max(complete, key=lambda kv: kv[1])[0])


def forced_align(log_probs: np.ndarray, ids: list[int]) -> list[int]:
    """Viterbi alignment of `ids` to the frames; returns the frame index used for each char."""
    if not ids:
        return []
    T = log_probs.shape[0]
    ext = [BLANK]
    for c in ids:
        ext += [c, BLANK]
    S = len(ext)
    dp = np.full((T, S), NEG_INF)
    back = np.zeros((T, S), dtype=np.int64)
    dp[0, 0] = log_probs[0, ext[0]]
    if S > 1:
        dp[0, 1] = log_probs[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            best, arg = dp[t - 1, s], s
            if s >= 1 and dp[t - 1, s - 1] > best:
                best, arg = dp[t - 1, s - 1], s - 1
            if s >= 2 and ext[s] != BLANK and ext[s] != ext[s - 2] and dp[t - 1, s - 2] > best:
                best, arg = dp[t - 1, s - 2], s - 2
            dp[t, s] = best + log_probs[t, ext[s]]
            back[t, s] = arg
    s = S - 1 if S == 1 or dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    path = [s]
    for t in range(T - 1, 0, -1):
        s = back[t, s]
        path.append(s)
    path.reverse()
    # for each label position pick the frame with the highest probability of that label
    frames: list[int] = []
    for k in range(len(ids)):
        state = 2 * k + 1
        ts = [t for t, st in enumerate(path) if st == state]
        if not ts:  # cannot happen for a valid path, but stay safe
            ts = [int(np.argmax(log_probs[:, ids[k]]))]
        frames.append(max(ts, key=lambda t: log_probs[t, ids[k]]))
    return frames


def char_probs(log_probs: np.ndarray, ids: list[int]) -> list[float]:
    frames = forced_align(log_probs, ids)
    return [float(np.exp(log_probs[t, c])) for t, c in zip(frames, ids)]


def greedy_decode(log_probs: np.ndarray, profile: CountryProfile = DEFAULT) -> Decoded:
    ids = greedy_ids(log_probs)
    return Decoded(profile.decode_ids(ids), ids, char_probs(log_probs, ids))


def beam_decode(log_probs: np.ndarray, beam_width: int = 5, lengths: tuple[int, ...] | None = None,
                profile: CountryProfile = DEFAULT) -> Decoded:
    ids = beam_ids(log_probs, beam_width, lengths=lengths, profile=profile)
    if ids is None:  # no path is a valid plate: fall back to greedy, confidence will be low
        return greedy_decode(log_probs, profile)
    return Decoded(profile.decode_ids(ids), ids, char_probs(log_probs, ids))


def multihead_decode(log_probs: np.ndarray, grammar: bool = True) -> Decoded:
    """Decode the (L, C) output of MultiHeadRecognizer, masking classes by position. Course ablation, China only."""
    ids, probs = [], []
    for pos, row in enumerate(log_probs):
        row = row.copy()
        row[BLANK] = NEG_INF
        if grammar:
            mask = np.full_like(row, NEG_INF)
            idx = list(DEFAULT.grammar(DEFAULT.default_lengths).allowed(tuple(ids)))
            mask[idx] = 0.0
            row = row + mask
        k = int(np.argmax(row))
        ids.append(k)
        probs.append(float(np.exp(log_probs[pos, k])))
    return Decoded(DEFAULT.decode_ids(ids), ids, probs)


def decode_batch(log_probs: np.ndarray, method: str = "beam", beam_width: int = 5,
                 lengths: tuple[int, ...] | None = None, profile: CountryProfile = DEFAULT) -> list[Decoded]:
    """Decode a batch (N, T, C). method: beam | greedy | multihead. `lengths`: allowed plate lengths
    for the beam search (China: default 7, the blue plate; the product model also allows 8, green plates)."""
    if method == "multihead":
        return [multihead_decode(lp) for lp in log_probs]
    if method == "greedy":
        return [greedy_decode(lp, profile) for lp in log_probs]
    return [beam_decode(lp, beam_width, lengths, profile) for lp in log_probs]
