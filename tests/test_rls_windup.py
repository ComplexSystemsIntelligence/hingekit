"""The recursive updater must survive long steady operation."""

from __future__ import annotations

import numpy as np
import pytest

from hingekit import AdditiveHingeRegressor, HingingHyperplaneTree
from hingekit.mlops import RecursiveUpdater

W = np.array([1.0, 2.0, -1.0])


@pytest.mark.parametrize("make", [
    lambda: HingingHyperplaneTree(max_depth=1, random_state=0),
    lambda: AdditiveHingeRegressor(random_state=0),
])
def test_constant_inputs_do_not_spoil_the_model(make):
    r = np.random.default_rng(0)
    X = r.normal(size=(300, 3))
    y = np.maximum(X @ W, 0) + 0.05 * r.normal(size=300)
    C = np.full((1000, 3), 0.5)
    Xt = r.normal(size=(500, 3))
    model = make().fit(X, y)
    before = np.sqrt(np.mean((model.predict(Xt) - np.maximum(Xt @ W, 0)) ** 2))
    updater = RecursiveUpdater(model, forgetting=0.95, X_reference=X)
    updater.partial_fit(C, np.maximum(C @ W, 0) + 0.05 * r.normal(size=1000))
    after = np.sqrt(np.mean((model.predict(Xt) - np.maximum(Xt @ W, 0)) ** 2))
    assert after < before + 0.1
    for P in updater._P.values():
        assert np.trace(P) <= 10 * len(P) / 0.95
        np.testing.assert_array_equal(P, P.T)


def test_invalid_max_trace() -> None:
    X = np.random.default_rng(0).normal(size=(50, 2))
    model = HingingHyperplaneTree(max_depth=1, random_state=0).fit(X, X[:, 0])
    with pytest.raises(ValueError, match="max_trace"):
        RecursiveUpdater(model, max_trace="on")
