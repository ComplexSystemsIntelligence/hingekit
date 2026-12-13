import numpy as np
import pytest
from sklearn.svm import SVR

from hingekit import (
    GaussianRuleBase,
    InterpretableSVR,
    gaussian_kernel,
    merge_fuzzy_sets,
    reduced_set,
    refit_consequents,
    select_rules,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(120, 1))
    y = np.sinc(X[:, 0]) + 0.02 * rng.normal(size=120)
    return X, y


@pytest.fixture
def rule_base(data):
    X, y = data
    svr = SVR(kernel="rbf", C=10.0, epsilon=0.01, gamma=1.0 / (2 * 0.4**2)).fit(X, y)
    return GaussianRuleBase.from_svr(svr), svr


def test_gaussian_kernel_values():
    K = gaussian_kernel([[0.0], [1.0]], [[0.0]], 1.0)
    assert K[:, 0] == pytest.approx([1.0, np.exp(-0.5)])
    assert gaussian_kernel(np.empty((0, 2)), np.zeros((3, 2)), 1.0).shape == (0, 3)


def test_rule_base_reproduces_the_svr(data, rule_base):
    X, _ = data
    rules, svr = rule_base
    assert rules.sigma == pytest.approx(0.4)
    assert rules.n_rules == svr.support_vectors_.shape[0]
    assert np.allclose(rules.predict(X), svr.predict(X))
    assert rules.firing_strengths(X).shape == (X.shape[0], rules.n_rules)
    assert rules.n_fuzzy_sets == rules.n_rules  # one input, all centres distinct
    text = rules.rules(["u"])
    assert text[0].startswith("R1: IF u is about ")


def test_from_svr_validation(data):
    X, y = data
    with pytest.raises(ValueError, match="rbf"):
        GaussianRuleBase.from_svr(SVR(kernel="linear").fit(X, y))
    with pytest.raises(ValueError, match="not fitted"):
        GaussianRuleBase.from_svr(SVR())
    scaled = GaussianRuleBase.from_svr(SVR(kernel="rbf", gamma="scale").fit(X, y))
    assert scaled.sigma > 0
    with pytest.raises(ValueError, match="sigma"):
        GaussianRuleBase(np.zeros((1, 1)), 0.0, np.zeros(1))
    with pytest.raises(ValueError, match="consequents"):
        GaussianRuleBase(np.zeros((2, 1)), 1.0, np.zeros(1))


@pytest.mark.parametrize(
    ("init", "bound"),
    [("residual", 0.1), ("random", 0.1), ("mean", 0.3)],  # "mean" is the weaker start
)
def test_reduced_set_approximates_the_expansion(data, rule_base, init, bound):
    X, _ = data
    rules, _ = rule_base
    small = reduced_set(rules, 8, init=init, random_state=0)
    assert small.n_rules == 8
    assert small.bias == rules.bias
    assert len(np.unique(np.round(small.centers, 8), axis=0)) == 8  # no duplicate rules
    error = np.sqrt(np.mean((small.predict(X) - rules.predict(X)) ** 2))
    assert error < bound
    assert reduced_set(rules, rules.n_rules + 5) is rules


def test_reduced_set_error_shrinks_with_more_rules(data, rule_base):
    X, _ = data
    rules, _ = rule_base
    errors = [
        np.sqrt(np.mean((reduced_set(rules, k).predict(X) - rules.predict(X)) ** 2))
        for k in (2, 6, 12)
    ]
    assert errors[2] < errors[0]
    with pytest.raises(ValueError, match="n_rules"):
        reduced_set(rules, 0)
    with pytest.raises(ValueError, match="init"):
        reduced_set(rules, 3, init="kmeans")


def test_merge_fuzzy_sets_combines_close_centres():
    rules = GaussianRuleBase(
        np.array([[0.0, 1.0], [0.02, 1.0], [2.0, 3.0]]), 0.5, np.array([1.0, 2.0, -1.0]), 0.1
    )
    merged = merge_fuzzy_sets(rules, 0.9)
    assert merged.n_rules == 2  # the first two rules became identical
    assert merged.consequents.sum() == pytest.approx(2.0)
    assert merged.n_fuzzy_sets == 4
    assert merge_fuzzy_sets(rules, 1.0).n_rules == 3
    with pytest.raises(ValueError, match="similarity_threshold"):
        merge_fuzzy_sets(rules, 0.0)


def test_refit_and_select_rules(data, rule_base):
    X, _ = data
    rules, svr = rule_base
    target = svr.predict(X)
    perturbed = GaussianRuleBase(rules.centers, rules.sigma, np.zeros(rules.n_rules), rules.bias)
    refit = refit_consequents(perturbed, X, target)
    assert np.allclose(refit.predict(X), target, atol=1e-6)
    selected, ranking = select_rules(rules, X, target, 6)
    assert selected.n_rules == 6
    assert len(ranking.order) == 6
    worse = np.sqrt(np.mean((selected.predict(X) - target) ** 2))
    fewer, _ = select_rules(rules, X, target, 3)
    assert np.sqrt(np.mean((fewer.predict(X) - target) ** 2)) >= worse - 1e-12
    with pytest.raises(ValueError, match="n_rules"):
        select_rules(rules, X, target, 0)


def test_estimator_without_reduction_equals_svr(data):
    X, y = data
    model = InterpretableSVR(C=10.0, epsilon=0.05, sigma=0.4).fit(X, y)
    assert np.allclose(model.predict(X), model.svr_.predict(X))
    assert [row["stage"] for row in model.report_] == ["svr"]
    assert model.sigma_ == pytest.approx(0.4)


def test_estimator_three_step_reduction(data):
    X, y = data
    model = InterpretableSVR(
        C=10.0,
        epsilon=0.01,
        sigma=0.4,
        n_reduced="auto",
        similarity_threshold=0.9,
        n_rules=4,
        random_state=0,
    ).fit(X, y)
    stages = [row["stage"] for row in model.report_]
    assert stages == ["svr", "reduced_set", "merged", "ols"]
    counts = [row["n_rules"] for row in model.report_]
    assert counts == sorted(counts, reverse=True)
    assert model.rule_base_.n_rules <= 4
    assert model.rule_base_ is model.stages_["ols"]
    assert hasattr(model, "ranking_")
    assert model.score(X, y) > 0.7
    assert len(model.rules()) == model.rule_base_.n_rules
    data_fit = InterpretableSVR(
        C=10.0, epsilon=0.05, sigma=0.4, n_reduced=6, refit_target="data", random_state=0
    ).fit(X, y)
    assert data_fit.report_[-1]["n_rules"] == 6


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"sigma": -1.0}, "sigma must be positive"),
        ({"sigma": "auto"}, "sigma must be"),
        ({"n_reduced": "tenth"}, "n_reduced must be"),
        ({"refit_target": "both"}, "refit_target must be"),
        ({"similarity_threshold": 1.5}, "similarity_threshold"),
    ],
)
def test_estimator_validates_parameters(data, kwargs, match):
    X, y = data
    with pytest.raises(ValueError, match=match):
        InterpretableSVR(**kwargs).fit(X, y)


def test_estimator_handles_a_model_without_support_vectors():
    X = np.linspace(0, 1, 30)[:, None]
    y = np.full(30, 2.0)
    model = InterpretableSVR(
        epsilon=1.0, sigma=0.3, n_reduced=3, similarity_threshold=0.9, n_rules=2
    )
    model.fit(X, y)
    assert model.rule_base_.n_rules == 0
    assert np.allclose(model.predict(X), model.svr_.predict(X))


def test_reduced_set_has_no_near_duplicate_rules():
    # QA H3: the fixed-point iteration kept returning to the same place; centres 2e-4
    # apart counted as new and got consequents of +-4e4 (the SVR of examples/07).
    from sklearn.svm import SVR

    rng = np.random.default_rng(0)
    X = np.linspace(-3.0, 3.0, 61)[:, None]
    y = np.sinc(X[:, 0]) + 0.05 * rng.standard_normal(61)
    svr = SVR(C=100.0, epsilon=0.05, gamma=1.0 / (2.0 * 0.5**2)).fit(X, y)
    full = GaussianRuleBase.from_svr(svr)
    spread = np.abs(full.consequents).max()
    for init in ("residual", "mean", "random"):
        for n_rules in (6, 8, 12):
            reduced = reduced_set(full, n_rules, init=init, random_state=0)
            centres = reduced.centers[:, 0]
            gaps = np.abs(centres[:, None] - centres[None, :])[~np.eye(reduced.n_rules, dtype=bool)]
            assert gaps.min() >= 0.5 * reduced.sigma - 1e-12  # half a kernel width apart
            assert centres.min() >= -3.0 and centres.max() <= 3.0  # inside the data
            assert np.abs(reduced.consequents).max() <= 5.0 * spread
            kernel = np.exp(
                -((centres[:, None] - centres[None, :]) ** 2) / (2.0 * reduced.sigma**2)
            )
            assert np.linalg.cond(kernel) < 1e4
    eight = reduced_set(full, 8)
    assert np.sqrt(np.mean((eight.predict(X) - svr.predict(X)) ** 2)) < 0.035  # was 0.047


def test_reduced_set_returns_fewer_rules_when_there_is_no_room():
    full = GaussianRuleBase(np.linspace(0.0, 1.0, 30)[:, None], 1.0, np.ones(30))
    reduced = reduced_set(full, 10, min_separation=0.5)
    assert 1 <= reduced.n_rules <= 3  # the centres span one kernel width
    np.testing.assert_allclose(reduced.predict(full.centers), full.predict(full.centers), rtol=0.05)
    with pytest.raises(ValueError, match="min_separation must be positive"):
        reduced_set(full, 3, min_separation=0.0)


def test_ranking_of_an_earlier_fit_does_not_survive_a_refit():
    # QA L2.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = X[:, 0] ** 2
    model = InterpretableSVR(n_rules=3).fit(X, y)
    assert hasattr(model, "ranking_")
    model.set_params(n_rules=None).fit(X, y)
    assert list(model.stages_) == ["svr"] and not hasattr(model, "ranking_")


def test_support_vector_solver_runs_until_the_rules_have_settled():
    # With scikit-learn's default tolerance of 1e-3 the solver stopped early: the model
    # of examples/07 had 20 support vectors on one machine and 19 on another, and 16
    # once the solver had converged.  Every support vector is a rule.
    from hingekit import narx_regressors
    from hingekit.datasets import make_hammerstein

    system = make_hammerstein(500, random_state=0)
    X, y = narx_regressors(system.y, system.u, n_y=1, n_u=1, delay=1)
    X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))
    y = (y - y.min()) / (y.max() - y.min())
    counts = {
        tol: InterpretableSVR(C=100.0, epsilon=0.02, sigma=0.3, tol=tol)
        .fit(X, y)
        .rule_base_.n_rules
        for tol in (1e-3, 1e-5, 1e-8)
    }
    assert InterpretableSVR().tol == 1e-5
    assert counts[1e-5] == counts[1e-8] == 16
    assert counts[1e-3] > counts[1e-5]
