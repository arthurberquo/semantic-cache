"""Decide when an old answer may be reused, and how strict that decision should be."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Operating:
    """What happens at one threshold, as shares of all requests."""

    threshold: float
    hit_rate: float
    wrong_rate: float


def best_match(query: np.ndarray, stored: np.ndarray, threshold: float) -> int | None:
    """Return the row of `stored` most similar to `query`, or None if none is close enough.

    - `query` has shape (d,) and `stored` has shape (n, d). All vectors have length 1, so
      the cosine similarity is just the dot product
    - a similarity equal to the threshold is a match
    - with n = 0 there is no match
    - on a tie, return the lowest row
    """
    raise NotImplementedError("best_match, in src/semantic_cache/matching.py")


def pick_threshold(curve: Sequence[Operating], max_wrong_rate: float) -> Operating | None:
    """Return the point with the highest hit rate whose wrong rate is within the limit.

    If two points have the same hit rate, prefer the higher threshold, which is the more
    careful one. Return None when no point respects the limit: having no cache is better
    than having one that breaks the promise.
    """
    raise NotImplementedError("pick_threshold, in src/semantic_cache/matching.py")
