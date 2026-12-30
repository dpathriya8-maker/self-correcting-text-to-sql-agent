"""Tests for src/metrics.py: the maths behind every number on the CV."""
import math

import pytest

from src.metrics import (execution_accuracy, pass_at_k, pass_hat_k, r_ves, r_ves_reward,
                         results_match, results_match_lenient, results_match_multiset,
                         results_match_ordered, soft_f1, time_ratio, ves_original)


# ---------------- pass@k: at least one of k is right
@pytest.mark.parametrize("n, c, k, expected", [
    (5, 0, 1, 0.0), (5, 1, 5, 1.0), (5, 2, 2, 0.7),
    (5, 1, 2, 0.4), (5, 3, 3, 1.0), (10, 1, 3, 0.3), (4, 1, 2, 0.5),
])
def test_pass_at_k(n, c, k, expected):
    assert pass_at_k(n, c, k) == pytest.approx(expected)


# ---------------- pass^k: all k are right
@pytest.mark.parametrize("n, c, k, expected", [
    (5, 5, 5, 1.0), (5, 4, 5, 0.0), (5, 3, 2, 0.3), (5, 4, 2, 0.6),
    (5, 4, 3, 0.4), (10, 5, 2, 10 / 45),
])
def test_pass_hat_k(n, c, k, expected):
    assert pass_hat_k(n, c, k) == pytest.approx(expected)


@pytest.mark.parametrize("n, c", [(5, 1), (5, 3), (5, 5)])
def test_pass_hat_never_above_pass_at(n, c):
    for k in range(1, n + 1):
        assert pass_hat_k(n, c, k) <= pass_at_k(n, c, k) + 1e-12


@pytest.mark.parametrize("n, c", [(5, 2), (8, 6)])
def test_k_equal_1_both_are_accuracy(n, c):
    assert pass_at_k(n, c, 1) == pytest.approx(c / n) == pytest.approx(pass_hat_k(n, c, 1))


def test_k_larger_than_n_raises():
    with pytest.raises(ValueError):
        pass_at_k(3, 1, 5)


# ---------------- result comparison
@pytest.mark.parametrize("pred, gold, expected", [
    ([("Delhi", 1500)], [("Delhi", 1500)], True),
    ([("Delhi", 1500)], [("Delhi", 1500.0)], True),          # 1500 == 1500.0 in Python
    ([(1,), (2,)], [(2,), (1,)], True),                      # order ignored
    ([(1,), (1,)], [(1,)], True),                            # duplicates ignored (false-positive risk)
    ([(1500, "Delhi")], [("Delhi", 1500)], False),           # column order matters (false-negative risk)
    ([("delhi", 1500)], [("Delhi", 1500)], False),           # case matters
])
def test_results_match_set_rule(pred, gold, expected):
    assert results_match(pred, gold) is expected


def test_multiset_counts_duplicates():
    assert results_match_multiset([(1,), (1,)], [(1,)]) is False


def test_ordered_cares_about_order():
    assert results_match_ordered([(1,), (2,)], [(2,), (1,)]) is False


@pytest.mark.parametrize("pred, gold", [
    ([(1500, "Delhi")], [("Delhi", 1500)]),                  # column order
    ([(0.33333333,)], [(0.3333,)]),                           # rounding
    ([("1500",)], [(1500,)]),                                 # type
])
def test_lenient_finds_false_negatives(pred, gold):
    assert results_match(pred, gold) is False and results_match_lenient(pred, gold) is True


# ---------------- EX
@pytest.mark.parametrize("flags, expected", [
    ([True, False, True, True], 0.75), ([], 0.0), ([True] * 31 + [False] * 19, 0.62)])
def test_execution_accuracy(flags, expected):
    assert execution_accuracy(flags) == pytest.approx(expected)


# ---------------- VES
@pytest.mark.parametrize("ratio, correct, reward", [
    (2.0, True, 1.25), (0.7, True, 0.75),
    (0.3, True, 0.5), (0.1, True, 0.25), (5.0, False, 0.0), (0.0, True, 0.0),
])
def test_r_ves_reward_buckets(ratio, correct, reward):
    assert r_ves_reward(ratio, correct) == reward


def test_r_ves_all_equal_speed_is_100():
    assert r_ves([1.0, 1.0, 1.0]) == pytest.approx(100.0)


def test_r_ves_mixed():
    # sqrt(1.25)=1.118, sqrt(1)=1, sqrt(0)=0 -> 100 * 2.118 / 3
    assert r_ves([1.25, 1.0, 0.0]) == pytest.approx(100 * (math.sqrt(1.25) + 1) / 3)


def test_ves_original():
    assert ves_original([True, False], [4.0, 9.0]) == pytest.approx(100 * 2 / 2)


def test_time_ratio_faster_prediction_above_one():
    assert time_ratio([0.2, 0.2], [0.1, 0.1]) == pytest.approx(2.0)


# ---------------- Soft-F1
def test_soft_f1_perfect():
    assert soft_f1([("a", 1)], [("a", 1)]) == pytest.approx(1.0)


def test_soft_f1_column_order_still_perfect():
    assert soft_f1([(1, "a")], [("a", 1)]) == pytest.approx(1.0)


def test_soft_f1_partial():
    # pred row has cells {a, 1, x}, gold {a, 1, y}: tp=2, fp=1, fn=1 -> F1 = 2/3
    assert soft_f1([("a", 1, "x")], [("a", 1, "y")]) == pytest.approx(2 / 3)
