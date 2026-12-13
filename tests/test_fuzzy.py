import numpy as np
import pytest
from scipy.special import expit

from hingekit import fuzzy


def test_interactive_or_matches_definition():
    a, b = 0.3, 0.8
    assert fuzzy.interactive_or(a, b) == pytest.approx(a * b / ((1 - a) * (1 - b) + a * b))


def test_interactive_or_is_commutative_and_associative(rng):
    a, b, c = rng.uniform(0.05, 0.95, size=(3, 50))
    assert np.allclose(fuzzy.interactive_or(a, b), fuzzy.interactive_or(b, a))
    left = fuzzy.interactive_or(fuzzy.interactive_or(a, b), c)
    right = fuzzy.interactive_or(a, fuzzy.interactive_or(b, c))
    assert np.allclose(left, right)


def test_interactive_or_neutral_element_and_corner_cases():
    a = np.linspace(0.01, 0.99, 9)
    assert np.allclose(fuzzy.interactive_or(a, 0.5), a)
    assert fuzzy.interactive_or(0.0, 1.0) == 0.5
    assert fuzzy.interactive_or(1.0, 1.0) == 1.0
    assert fuzzy.interactive_or(0.0, 0.0) == 0.0


def test_interactive_or_of_sigmoids_is_sigmoid_of_sum(rng):
    u = rng.normal(size=(40, 4))
    assert np.allclose(fuzzy.interactive_or_reduce(expit(u), axis=1), expit(u.sum(axis=1)))


def test_membership_functions():
    assert fuzzy.gaussian_membership(2.0, 2.0, 0.5) == pytest.approx(1.0)
    assert fuzzy.gaussian_membership(3.0, 2.0, 1.0) == pytest.approx(np.exp(-0.5))
    assert fuzzy.sigmoid_membership(0.0, 3.0, 0.0) == pytest.approx(0.5)


def test_jaccard_similarity_bounds():
    grid = np.linspace(-5, 5, 501)
    a = fuzzy.gaussian_membership(grid, -3.0, 0.3)
    b = fuzzy.gaussian_membership(grid, 3.0, 0.3)
    assert fuzzy.jaccard_similarity(a, a) == pytest.approx(1.0)
    assert fuzzy.jaccard_similarity(a, b) < 1e-6
    assert fuzzy.jaccard_similarity(np.zeros(5), np.zeros(5)) == 1.0
    with pytest.raises(ValueError, match="Shape mismatch"):
        fuzzy.jaccard_similarity(np.zeros(5), np.zeros(4))


def test_gaussian_similarity():
    assert fuzzy.gaussian_similarity(1.0, 0.5, 1.0, 0.5) == pytest.approx(1.0)
    assert fuzzy.gaussian_similarity(0.0, 1.0, 3.0, 5.0) == pytest.approx(1.0 / 6.0)


def test_merge_similar_values_groups_and_weights():
    values = np.array([0.0, 0.05, 0.05, 1.0, 1.04, 3.0])
    merged = fuzzy.merge_similar_values(values, 0.1)
    assert merged.shape == values.shape
    assert len(np.unique(merged)) == 3
    assert merged[0] == pytest.approx((0.0 + 0.05 + 0.05) / 3)
    assert merged[-1] == 3.0


def test_merge_similar_values_zero_distance_keeps_everything():
    values = np.array([0.0, 0.5, 1.0])
    assert np.array_equal(fuzzy.merge_similar_values(values, 0.0), values)
    with pytest.raises(ValueError, match="non-negative"):
        fuzzy.merge_similar_values(values, -1.0)


def test_interactive_or_reduce_is_exact_for_small_memberships_and_limited_near_one():
    # QA M3: the docstring promised accuracy under saturation.  A membership within
    # rounding error of 1 is stored as 1 and has lost its logit; that limit is documented.
    from scipy.special import expit

    from hingekit.fuzzy import interactive_or_reduce

    small = expit(np.array([-40.0, -38.0]))
    np.testing.assert_allclose(interactive_or_reduce(small), expit(-78.0), rtol=1e-12)
    moderate = expit(np.array([20.0, -18.0]))
    np.testing.assert_allclose(interactive_or_reduce(moderate), expit(2.0), rtol=1e-6)
    saturated = expit(np.array([40.0, -38.0]))
    assert saturated[0] == 1.0  # the logit of 40 is gone
    assert abs(interactive_or_reduce(saturated) - expit(2.0)) > 0.1
