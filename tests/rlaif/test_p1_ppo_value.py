"""Check the offline value probe without model weights or private rollouts."""

import numpy as np
import pytest


def test_dual_ridge_uses_only_training_rows():
    pytest.importorskip("torch")
    from tools.rlaif.p1_ppo_value import RIDGE, predict

    x = np.array([[1, 2], [4, 3], [2, 1], [3, 2], [0, 1]], dtype=float)
    y = np.array([1, 0, 0, 1, 0], dtype=float)
    train = np.array([True, False, True, True, False])
    center = x[train].mean(axis=0)
    features = x[train] - center
    mean = y[train].mean()
    weights = np.linalg.solve(
        features.T @ features + RIDGE * np.eye(2), features.T @ (y[train] - mean)
    )
    expected = np.clip(mean + (x[~train] - center) @ weights, 0, 1)
    y[~train] = np.nan
    np.testing.assert_allclose(predict(x @ x.T, y, train, ~train), expected)
