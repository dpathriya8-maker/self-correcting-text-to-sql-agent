"""Evaluation metrics: execution accuracy, pass@k, pass^k, VES / R-VES, Soft-F1.

EX  = Execution Accuracy        : share of questions whose predicted rows == gold rows
VES = Valid Efficiency Score    : EX that also rewards fast queries (original BIRD paper)
R-VES = Reward-based VES        : the BIRD Mini-Dev version with time-ratio buckets
"""
import math                         # [library] comb() and sqrt()
from collections import Counter     # [library] multiset (counts duplicates)

import numpy as np                  # [library] mean / std for outlier cleaning


# ---------------------------------------------------------------- result comparison
def results_match(predicted_rows, gold_rows):
    """Official BIRD rule: compare as SETS of row tuples.

    Ignores row order and duplicate rows. Column order still matters:
    (city, total) != (total, city).
    """
    return set(map(tuple, predicted_rows)) == set(map(tuple, gold_rows))


def results_match_multiset(predicted_rows, gold_rows):
    """Stricter: duplicates count (Counter = multiset), order ignored."""
    return Counter(map(tuple, predicted_rows)) == Counter(map(tuple, gold_rows))


def results_match_ordered(predicted_rows, gold_rows):
    """Strictest: exact same rows in exact same order (needed when the question says 'top 3 in order')."""
    return [tuple(r) for r in predicted_rows] == [tuple(r) for r in gold_rows]


def _normalise_value(value, digits=4):
    """1500 / 1500.0 / '1500' -> '1500'; 0.333333 -> '0.3333' (used only for false-negative checks)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return format(round(float(value), digits), "g")
    return str(value).strip()


def results_match_lenient(predicted_rows, gold_rows):
    """Lenient: ignore column order and tiny rounding/type differences.

    Used to FIND false negatives: a query BIRD marks wrong that a human would mark right.
    """
    def canon(rows):
        return set(tuple(sorted(_normalise_value(v) for v in row)) for row in rows)
    return canon(predicted_rows) == canon(gold_rows)


# ---------------------------------------------------------------- execution accuracy
def execution_accuracy(correct_flags):
    """[True, False, True, True] -> 0.75"""
    correct_flags = list(correct_flags)
    return sum(bool(x) for x in correct_flags) / len(correct_flags) if correct_flags else 0.0


# ---------------------------------------------------------------- pass@k and pass^k
def pass_at_k(n, c, k):
    """Chance that AT LEAST ONE of k attempts is correct (unbiased estimator, Chen et al. 2021).

    n attempts were made, c of them correct.  pass@k = 1 - C(n-c, k) / C(n, k)
    Rewards luck: one right answer out of k is enough.
    """
    if k > n:
        raise ValueError("k cannot be larger than n")
    if n - c < k:                    # not enough wrong attempts to fill k slots -> a right one is certain
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(n, c, k):
    """Chance that ALL k attempts are correct (pass^k, tau-bench, Yao et al. 2024).

    pass^k = C(c, k) / C(n, k)
    Measures reliability: a user who asks the same question k times gets the right answer every time.
    """
    if k > n:
        raise ValueError("k cannot be larger than n")
    return math.comb(c, k) / math.comb(n, k)


def mean_over_questions(metric, n_list, c_list, k):
    """Average pass@k or pass^k over questions: [(n=5,c=5), (n=5,c=2)] -> mean."""
    values = [metric(n, c, k) for n, c in zip(n_list, c_list)]
    return sum(values) / len(values) if values else 0.0


# ---------------------------------------------------------------- efficiency (VES)
def clean_abnormal(ratios):
    """Drop values more than 3 standard deviations from the mean (same as BIRD's script)."""
    ratios = np.asarray(ratios, dtype=float)
    mean, std = ratios.mean(), ratios.std()
    kept = [x for x in ratios if mean - 3 * std <= x <= mean + 3 * std]
    return kept or list(ratios)


def time_ratio(gold_times, predicted_times):
    """Average of gold_time / predicted_time after outlier cleaning. > 1 means OUR query is faster."""
    ratios = [g / p for g, p in zip(gold_times, predicted_times) if p > 0]
    if not ratios:
        return 0.0
    kept = clean_abnormal(ratios)
    return sum(kept) / len(kept)


def r_ves_reward(ratio, correct=True):
    """BIRD Mini-Dev reward buckets (copied from evaluation_ves.py).

    wrong -> 0 | ratio >= 2 -> 1.25 | 1-2 -> 1 | 0.5-1 -> 0.75 | 0.25-0.5 -> 0.5 | < 0.25 -> 0.25
    """
    if not correct or ratio <= 0:
        return 0.0
    if ratio >= 2:
        return 1.25
    if ratio >= 1:
        return 1.0
    if ratio >= 0.5:
        return 0.75
    if ratio >= 0.25:
        return 0.5
    return 0.25


def r_ves(rewards):
    """Mini-Dev R-VES = 100 * mean( sqrt(reward) ).  All correct + equal speed -> 100."""
    rewards = list(rewards)
    return 100.0 * sum(math.sqrt(r) for r in rewards) / len(rewards) if rewards else 0.0


def ves_original(correct_flags, ratios):
    """Original BIRD paper VES = 100 * mean( correct * sqrt(gold_time / pred_time) )."""
    pairs = list(zip(correct_flags, ratios))
    if not pairs:
        return 0.0
    return 100.0 * sum(math.sqrt(r) if ok and r > 0 else 0.0 for ok, r in pairs) / len(pairs)


# ---------------------------------------------------------------- Soft-F1 (Mini-Dev, lenient)
def soft_f1(predicted_rows, gold_rows):
    """Cell-level F1 between two result tables, ignoring column order (BIRD Mini-Dev Soft-F1 idea).

    Row i of each table is compared as a multiset of cells:
    tp = cells in both, fp = only in predicted, fn = only in gold.
    """
    if not predicted_rows and not gold_rows:
        return 1.0
    tp = fp = fn = 0
    for i in range(max(len(predicted_rows), len(gold_rows))):
        predicted_cells = Counter(predicted_rows[i]) if i < len(predicted_rows) else Counter()
        gold_cells = Counter(gold_rows[i]) if i < len(gold_rows) else Counter()
        overlap = sum((predicted_cells & gold_cells).values())
        tp += overlap
        fp += sum(predicted_cells.values()) - overlap
        fn += sum(gold_cells.values()) - overlap
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0
