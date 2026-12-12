import numpy as np
from src.metrics import average_precision, brier, roc_auc, stratified_split


def test_auc_perfect_and_random():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5  # ties


def test_auc_known_value():
    # 3 of the 4 (pos, neg) pairs are ranked correctly -> 0.75
    assert roc_auc([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9]) == 0.75


def test_average_precision_known_value():
    # ranking: pos, neg, pos -> precision at hits = 1/1 and 2/3 -> (1 + 2/3)/2
    assert abs(average_precision([1, 0, 1], [0.9, 0.8, 0.7]) - (1 + 2 / 3) / 2) < 1e-12


def test_brier():
    assert brier([1, 0], [1.0, 0.0]) == 0.0
    assert brier([1, 0], [0.0, 1.0]) == 1.0


def test_stratified_split_keeps_ratio_and_is_disjoint():
    y = np.array([0] * 80 + [1] * 20)
    tr, te = stratified_split(y, 0.25, 1)
    assert not set(tr) & set(te)
    assert abs(y[te].mean() - 0.2) < 0.01
