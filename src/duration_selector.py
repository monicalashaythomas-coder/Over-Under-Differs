"""
Monte-Carlo-guided duration selection, generalized with an arbitrary
`hit_fn(digit) -> bool` instead of a hardcoded even/odd or over/under
check -- one bootstrap routine now serves all three lanes (Over 2, Under
7, Digit Differs), each passing in its own win condition:

- Over 2:   hit_fn = lambda d: d > 2
- Under 7:  hit_fn = lambda d: d < 7
- Differs:  hit_fn = lambda d: d != picked_digit
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable


@dataclass
class DurationChoice:
    duration_ticks: int
    win_prob: float
    per_candidate: dict[int, float]


def select_duration(
    digits_window: list[int],
    candidates: list[int],
    hit_fn: Callable[[int], bool],
    n_samples: int = 500,
    block_size: int = 10,
    rng: random.Random | None = None,
) -> DurationChoice | None:
    """Block-bootstrap the recent digit window forward `n_samples` times and
    pick whichever candidate duration has the highest simulated P(win)
    under `hit_fn`. Returns None if the window is too short to bootstrap
    meaningfully (the caller should fall back to a fixed default duration)."""
    if not candidates:
        return None
    max_k = max(candidates)
    if block_size < 1 or len(digits_window) < max(2 * block_size, max_k, 1):
        return None

    rng = rng or random.Random()
    hits = {k: 0 for k in candidates}

    for _ in range(n_samples):
        path: list[int] = []
        while len(path) < max_k:
            start = rng.randrange(0, len(digits_window) - block_size + 1)
            path.extend(digits_window[start : start + block_size])
        for k in candidates:
            if hit_fn(path[k - 1]):
                hits[k] += 1

    per_candidate = {k: hits[k] / n_samples for k in candidates}
    best_k = max(per_candidate, key=per_candidate.get)
    return DurationChoice(duration_ticks=best_k, win_prob=per_candidate[best_k], per_candidate=per_candidate)
