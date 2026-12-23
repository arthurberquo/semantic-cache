import numpy as np
import pytest

from semantic_cache.matching import Operating, best_match, pick_threshold

STORED = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])


def test_most_similar_row_wins():
    assert best_match(np.array([0.0, 1.0]), STORED, 0.9) == 2


def test_nothing_close_enough_is_a_miss():
    assert best_match(np.array([-1.0, 0.0]), STORED, 0.5) is None


def test_similarity_equal_to_the_threshold_counts():
    assert best_match(np.array([1.0, 0.0]), STORED, 1.0) == 0


def test_empty_cache_is_a_miss():
    assert best_match(np.array([1.0, 0.0]), np.empty((0, 2)), 0.5) is None


def test_tie_returns_the_lowest_row():
    twins = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    assert best_match(np.array([1.0, 0.0]), twins, 0.5) == 1


CURVE = [
    Operating(0.80, 0.60, 0.050),
    Operating(0.90, 0.30, 0.010),
    Operating(0.95, 0.10, 0.001),
]


def test_highest_hit_rate_within_the_limit():
    assert pick_threshold(CURVE, 0.01) == CURVE[1]


def test_order_of_the_curve_does_not_matter():
    assert pick_threshold(CURVE[::-1], 0.01) == CURVE[1]


def test_same_hit_rate_prefers_the_careful_threshold():
    curve = [Operating(0.96, 0.10, 0.0), Operating(0.97, 0.10, 0.0)]
    assert pick_threshold(curve, 0.01).threshold == 0.97


@pytest.mark.parametrize("curve", [[], CURVE[:1]])
def test_no_safe_point_means_no_cache(curve):
    assert pick_threshold(curve, 0.01) is None
