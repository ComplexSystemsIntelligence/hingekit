import numpy as np
import pytest
from sklearn.neural_network import MLPRegressor

from hingekit import (
    NeuralRuleBase,
    SigmoidNetwork,
    SigmoidNetworkRegressor,
    classical_mds,
    train_sigmoid_network,
)
from hingekit.fuzzy import interactive_or_reduce


@pytest.fixture
def network():
    rng = np.random.default_rng(1)
    return SigmoidNetwork(rng.normal(size=(4, 3)), rng.normal(size=4), rng.normal(size=4), 0.3)


@pytest.fixture
def data():
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 1, size=(300, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    return X, y


def test_network_shapes_and_validation(network):
    X = np.random.default_rng(0).uniform(size=(10, 3))
    assert network.n_hidden == 4 and network.n_inputs == 3
    assert network.hidden(X).shape == (10, 4)
    assert network.predict(X).shape == (10,)
    assert network.subset([0, 2]).n_hidden == 2
    with pytest.raises(ValueError, match="Inconsistent"):
        SigmoidNetwork(np.zeros((3, 2)), np.zeros(2), np.zeros(3))


def test_rule_base_equals_network(network):
    X = np.random.default_rng(0).uniform(-1, 1, size=(50, 3))
    rules = NeuralRuleBase(network)
    assert np.allclose(rules.firing_strengths(X), network.hidden(X))
    assert np.allclose(rules.predict(X), network.predict(X))
    # the i-or of the univariate memberships is the neuron output
    assert np.allclose(interactive_or_reduce(rules.memberships(X), axis=2), network.hidden(X))


def test_rule_base_stays_exact_for_saturated_neurons():
    net = SigmoidNetwork(np.array([[300.0, -250.0]]), np.array([20.0]), np.array([1.0]))
    X = np.array([[0.5, 0.5], [0.9, 0.1], [0.1, 0.9]])
    assert np.allclose(NeuralRuleBase(net).predict(X), net.predict(X))


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_from_sklearn_matches_the_regressor(data):
    X, y = data
    mlp = MLPRegressor(
        hidden_layer_sizes=(5,), activation="logistic", solver="lbfgs", max_iter=500, random_state=0
    ).fit(X, y)
    net = SigmoidNetwork.from_sklearn(mlp)
    assert np.allclose(net.predict(X), mlp.predict(X))
    with pytest.raises(ValueError, match="logistic"):
        SigmoidNetwork.from_sklearn(MLPRegressor(hidden_layer_sizes=(3,), max_iter=50).fit(X, y))
    with pytest.raises(ValueError, match="one hidden layer"):
        SigmoidNetwork.from_sklearn(
            MLPRegressor(hidden_layer_sizes=(3, 3), activation="logistic", max_iter=50).fit(X, y)
        )
    with pytest.raises(ValueError, match="not fitted"):
        SigmoidNetwork.from_sklearn(MLPRegressor())
    with pytest.raises(TypeError, match="SigmoidNetwork"):
        NeuralRuleBase(mlp)


def test_training_fits_a_smooth_function(data):
    X, y = data
    net = train_sigmoid_network(X, y, 4, n_restarts=2, random_state=0)
    assert np.mean((net.predict(X) - y) ** 2) < 1e-3
    again = train_sigmoid_network(X, y, 4, n_restarts=2, random_state=0)
    assert np.allclose(net.predict(X), again.predict(X))
    with pytest.raises(ValueError, match="at least 1"):
        train_sigmoid_network(X, y, 0)


def test_similarity_matrix_properties(network):
    S = NeuralRuleBase(network).similarity(-1.0, 1.0)
    assert S.shape == (4, 4)
    assert np.allclose(S, S.T)
    assert np.allclose(np.diag(S), 1.0)
    assert np.all((S >= 0) & (S <= 1 + 1e-12))
    for aggregate in ("min", "mean"):
        other = NeuralRuleBase(network).similarity(-1.0, 1.0, aggregate=aggregate)
        assert np.all(other >= S - 1e-12)
    with pytest.raises(ValueError, match="aggregate"):
        NeuralRuleBase(network).similarity(aggregate="max")
    with pytest.raises(ValueError, match="upper"):
        NeuralRuleBase(network).similarity(1.0, 0.0)


def test_duplicate_neurons_are_maximally_similar_and_coincide_on_the_map():
    W = np.array([[2.0, -1.0], [2.0, -1.0], [-4.0, 3.0]])
    net = SigmoidNetwork(W, np.array([0.1, 0.1, -0.5]), np.ones(3))
    rules = NeuralRuleBase(net)
    S = rules.similarity()
    assert S[0, 1] == pytest.approx(1.0)
    assert S[0, 2] < 0.9
    coords = rules.neuron_map(S)
    assert coords.shape == (3, 2)
    assert np.linalg.norm(coords[0] - coords[1]) < 1e-6
    assert np.linalg.norm(coords[0] - coords[2]) > 0.05


def test_classical_mds_recovers_planar_distances(rng):
    points = rng.normal(size=(8, 2))
    D = np.linalg.norm(points[:, None] - points[None], axis=2)
    coords = classical_mds(D, 2)
    assert np.allclose(np.linalg.norm(coords[:, None] - coords[None], axis=2), D, atol=1e-8)
    assert classical_mds(D, 3).shape == (8, 3)
    with pytest.raises(ValueError, match="square"):
        classical_mds(np.zeros((3, 2)))


def test_ranking_finds_the_useless_neuron():
    rng = np.random.default_rng(5)
    X = rng.uniform(0, 1, size=(400, 2))
    net = SigmoidNetwork(
        np.array([[6.0, -2.0], [-3.0, 5.0], [1.5, 4.0]]),
        np.array([-2.0, -1.0, -3.0]),
        np.array([2.0, -1.0, 0.0]),  # the third neuron does not contribute
        0.3,
    )
    y = net.predict(X)
    rules = NeuralRuleBase(net)
    ranking = rules.rank(X, y)
    assert set(ranking.order[:2]) == {0, 1}
    assert ranking.err[:2].sum() == pytest.approx(1.0)
    assert len(ranking.order) == 2 or ranking.err[2] < 1e-12
    sequential = rules.rank(X, y, method="sequential", center=False)
    assert sorted(sequential.order) == [0, 1, 2]
    pruned = rules.prune(X, y, n_remove=1)
    assert pruned.network.n_hidden == 2
    assert np.allclose(pruned.predict(X), y, atol=1e-8)
    with pytest.raises(ValueError, match="method"):
        rules.rank(X, y, method="backward")


def test_refit_never_increases_training_error(network):
    rng = np.random.default_rng(3)
    X = rng.uniform(-1, 1, size=(200, 3))
    y = rng.normal(size=200)
    rules = NeuralRuleBase(network)
    before = np.mean((rules.predict(X) - y) ** 2)
    after = np.mean((rules.refit_output(X, y).predict(X) - y) ** 2)
    assert after <= before + 1e-12


def test_prune_arguments(network):
    rng = np.random.default_rng(4)
    X = rng.uniform(-1, 1, size=(100, 3))
    y = network.predict(X)
    rules = NeuralRuleBase(network)
    kept = rules.prune(X, y, keep=[0, 3])
    assert kept.network.n_hidden == 2
    with pytest.raises(ValueError, match="exactly one"):
        rules.prune(X, y)
    with pytest.raises(ValueError, match="exactly one"):
        rules.prune(X, y, n_remove=1, keep=[0])
    with pytest.raises(ValueError, match="n_remove"):
        rules.prune(X, y, n_remove=4)


def test_rules_text(network):
    text = NeuralRuleBase(network).rules(["a", "b", "c"])
    assert len(text) == 4
    assert (
        text[0].startswith("R1: IF a is sigm(") and " i-or " in text[0] and "THEN y +=" in text[0]
    )
    with pytest.raises(ValueError, match="feature names"):
        NeuralRuleBase(network).rules(["a"])


def test_local_models_are_the_tangent_planes(network):
    X = np.random.default_rng(3).uniform(-1.0, 1.0, size=(20, 3))
    coef, intercept = network.local_models(X)
    assert coef.shape == (20, 3) and intercept.shape == (20,)
    assert np.allclose((coef * X).sum(axis=1) + intercept, network.predict(X))
    step = 1e-6
    for j in range(3):
        shift = np.zeros(3)
        shift[j] = step
        numeric = (network.predict(X + shift) - network.predict(X - shift)) / (2 * step)
        assert np.allclose(numeric, coef[:, j], atol=1e-6)


def test_regressor_folds_the_scaling_into_the_network(data):
    X, y = data
    X_raw = X * [200.0, 0.01] + [1000.0, 5.0]  # badly scaled inputs
    y_raw = 40.0 * y + 300.0
    model = SigmoidNetworkRegressor(4, random_state=0).fit(X_raw, y_raw)
    assert model.score(X_raw, y_raw) > 0.99
    # network_ works on the original variables without any preprocessing
    assert np.allclose(model.network_.predict(X_raw), model.predict(X_raw))
    assert np.allclose(NeuralRuleBase(model.network_).predict(X_raw), model.predict(X_raw))
    coef, intercept = model.local_models(X_raw[:5])
    assert np.allclose((coef * X_raw[:5]).sum(axis=1) + intercept, model.predict(X_raw[:5]))


def test_firing_strengths_stay_exact_where_memberships_saturate():
    # QA M3: the rule base adds the arguments of the sigmoids, so saturation costs nothing;
    # combining the stored memberships cannot do that.
    from scipy.special import expit

    from hingekit.fuzzy import interactive_or_reduce

    network = SigmoidNetwork([[40.0, -40.0]], [0.0], [1.0])
    rules = NeuralRuleBase(network)
    X = np.array([[1.0, 0.95]])
    np.testing.assert_allclose(rules.firing_strengths(X), [[expit(2.0)]], rtol=1e-12)
    assert abs(interactive_or_reduce(rules.memberships(X), axis=2)[0, 0] - expit(2.0)) > 0.1


def test_similarity_treats_negligible_sets_as_empty_and_checks_the_grid():
    # QA M5, L6: two memberships of about 1e-5 over the whole range gave a similarity
    # equal to their ratio; a grid of zero points gave a matrix of ones.
    rules = NeuralRuleBase(SigmoidNetwork([[0.0, 3.0], [0.0, 3.0]], [-24.0, -22.0], [1.0, 1.0]))
    # Input 1 has weight zero: both sets are flat at sigmoid(-12) and sigmoid(-11).
    assert rules.memberships(np.array([[0.5, 0.5]]))[0, :, 0].max() < 2e-5
    plain = rules.similarity(empty=0.0, aggregate="min")[0, 1]
    assert 0.3 < plain < 0.4  # the ratio exp(-1) of two negligible memberships
    assert rules.similarity(aggregate="min")[0, 1] > plain  # input 1 no longer decides
    apart = NeuralRuleBase(SigmoidNetwork([[5.0], [-5.0]], [0.0, 0.0], [1.0, 1.0]))
    np.testing.assert_allclose(apart.similarity()[0, 1], 0.159, atol=1e-3)  # unchanged
    with pytest.raises(ValueError, match="n_grid must be at least 2"):
        apart.similarity(n_grid=0)
    with pytest.raises(ValueError, match="n_grid must be an integer"):
        apart.similarity(n_grid=10.5)
    with pytest.raises(ValueError, match="empty must not be negative"):
        apart.similarity(empty=-1.0)


def test_neuron_map_reports_how_much_structure_two_axes_keep():
    # QA M5: two rules that are equally far from all others fall on one spot.
    S = np.eye(6)
    S[3, 4] = S[4, 3] = 0.25
    rules = NeuralRuleBase(SigmoidNetwork(np.ones((6, 1)), np.zeros(6), np.ones(6)))
    coords, share = rules.neuron_map(S, return_share=True)
    assert coords.shape == (6, 2) and 0.2 < share < 0.6  # most of the structure is left out
    np.testing.assert_allclose(rules.neuron_map(S), coords)
    line = classical_mds(
        np.abs(np.subtract.outer(np.arange(5.0), np.arange(5.0))), return_share=True
    )
    np.testing.assert_allclose(line[1], 1.0, atol=1e-12)  # points on a line need one axis


def test_training_and_pruning_reject_values_that_cannot_work():
    # QA L7, L8.
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(60, 1))
    y = np.sin(3.0 * X[:, 0])
    for scale in (0.0, -1.0):
        with pytest.raises(ValueError, match="init_scale must be positive"):
            SigmoidNetworkRegressor(n_hidden=3, init_scale=scale, random_state=0).fit(X, y)
    rules = NeuralRuleBase(SigmoidNetworkRegressor(n_hidden=3, random_state=0).fit(X, y).network_)
    for keep in ([], [-1], [0, 0], [3], [0.5]):
        with pytest.raises(ValueError, match="keep must hold different rule indices"):
            rules.prune(X, y, keep=keep)
    assert rules.prune(X, y, keep=[2, 0]).network.n_hidden == 2


def test_regressor_says_whether_the_training_converged():
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(80, 1))
    y = np.tanh(4.0 * X[:, 0] - 2.0)
    cut_short = SigmoidNetworkRegressor(n_hidden=2, max_nfev=5, random_state=0).fit(X, y)
    assert cut_short.converged_ is False
    default = SigmoidNetworkRegressor(n_hidden=2, random_state=0).fit(X, y)
    assert isinstance(default.converged_, bool)
    error = lambda model: float(np.sqrt(np.mean((y - model.predict(X)) ** 2)))  # noqa: E731
    assert error(default) < error(cut_short)
    network, converged = train_sigmoid_network(
        X, y, 2, max_nfev=5, random_state=0, return_converged=True
    )
    assert isinstance(network, SigmoidNetwork) and converged is False
