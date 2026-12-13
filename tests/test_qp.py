"""The quadratic-programme solver: exact for any number of rows, and honest about infeasibility."""

import numpy as np
import pytest
from scipy.optimize import nnls

import hingekit._qp as qp
from hingekit._qp import InfeasibleConstraintsError, solve_qp


def _random_programme(rng, n, m):
    B = rng.normal(size=(3 * n, n))
    H = B.T @ B
    c = rng.normal(size=n) * 10.0 ** rng.uniform(-2, 2)
    A = rng.normal(size=(m, n)) * 10.0 ** rng.uniform(-2, 2, size=(m, 1))
    inside = rng.normal(size=n)
    slack = rng.uniform(0, 1, size=m) * rng.choice([0.0, 1.0], size=m)
    return H, c, A, A @ inside + slack * np.linalg.norm(A, axis=1)


@pytest.mark.parametrize("seed", range(40))
def test_solution_is_feasible_and_optimal_for_any_number_of_rows(seed):
    # QA M1: with more than eight rows an unchecked SLSQP result was returned.
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(1, 9)), int(rng.integers(1, 25))
    H, c, A, b = _random_programme(rng, n, m)
    theta = solve_qp(H, c, A, b)
    rows = np.linalg.norm(A, axis=1)
    slack = (b - A @ theta) / rows
    size = 1.0 + np.abs(b / rows).max() + np.abs(theta).max()
    assert slack.min() >= -1e-9 * size
    # Optimality: the gradient is a non-negative combination of the active rows.
    active = slack <= 1e-7 * size
    gradient = H @ theta - c
    residual = np.linalg.norm(gradient)
    if active.any():
        cone = -(A[active] / rows[active, None]).T
        residual = np.linalg.norm(cone @ qp._nnls(cone, gradient) - gradient)
    assert residual <= 1e-6 * (np.linalg.norm(gradient) + np.linalg.norm(c))


def test_rows_that_contradict_each_other_are_reported():
    # QA H1: a point that breaks the constraints used to be returned without a word.
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(InfeasibleConstraintsError, match="cannot all be satisfied"):
        solve_qp(np.eye(2), np.ones(2), A, np.array([0.0, -1.0, 5.0]))  # x <= 0 and x >= 1
    many = np.vstack([A, np.random.default_rng(0).normal(size=(12, 2))])
    with pytest.raises(InfeasibleConstraintsError):
        solve_qp(np.eye(2), np.ones(2), many, np.r_[0.0, -1.0, 5.0, np.full(12, 50.0)])
    assert issubclass(InfeasibleConstraintsError, ValueError)


def test_equalities_that_contradict_each_other_are_reported():
    A_eq = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    with pytest.raises(InfeasibleConstraintsError, match="equality constraints contradict"):
        solve_qp(np.eye(4), np.ones(4), None, None, A_eq, np.array([0.0, 1.0]))
    # The same row twice with the same right-hand side is no contradiction.
    theta = solve_qp(np.eye(4), np.ones(4), None, None, A_eq, np.array([0.5, 0.5]))
    np.testing.assert_allclose(theta, [0.5, 1.0, 1.0, 1.0], atol=1e-12)


def test_touching_and_repeated_rows_are_handled():
    # x <= 0 and x >= 0 leave x = 0; a repeated row and a row of zeros change nothing.
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    theta = solve_qp(np.eye(2), np.array([1.0, 1.0]), A, np.zeros(4))
    np.testing.assert_allclose(theta, [0.0, 1.0], atol=1e-12)
    with pytest.raises(InfeasibleConstraintsError):
        solve_qp(np.eye(2), np.ones(2), np.zeros((1, 2)), np.array([-1.0]))  # 0 <= -1


def test_a_minimiser_that_breaks_rows_by_rounding_error_only_is_kept():
    # The programme of a hinge whose two planes have the same weights: the minimiser is one
    # plane twice, and the crossing constraint of two cluster centres that coincide is a
    # row and its opposite.  The minimiser broke one of them by a rounding error; measured
    # in units of that violation the least-distance problem had no usable solution, and
    # the fit of a tree stopped with "array must not contain infs or NaNs".
    H = np.array(
        [
            [15.249999999999883, 4.5434403139734575e-13, 0.0, 0.0],
            [4.548583731889266e-13, 15.24999999999985, 0.0, 0.0],
            [0.0, 0.0, 15.250000000000115, -4.525676745579455e-13],
            [0.0, 0.0, -4.526379271396763e-13, 15.25000000000015],
        ]
    )
    c = np.array([16.84610261360377, 31.394303352529406, 16.846102613602216, 31.39430335252903])
    A = np.array(
        [
            [-2.979305123917051e-14, -1.0, 2.979305123917051e-14, 1.0],
            [-2.9676568823471545e-14, 1.0, 2.9676568823471545e-14, -1.0],
        ]
    )
    theta = solve_qp(H, c, A, np.zeros(2))
    np.testing.assert_allclose(theta, np.linalg.solve(H, c), rtol=1e-9)
    assert (A @ theta).max() <= 1e-12


def test_many_rows_through_one_point():
    # Twenty rows that all pass through the solution: more active rows than unknowns.
    rng = np.random.default_rng(3)
    corner = np.array([0.3, -0.7, 1.1])
    A = rng.normal(size=(20, 3))
    A[A @ (np.ones(3) - corner) < 0] *= -1.0  # every row turns (1, 1, 1) away
    theta = solve_qp(np.eye(3), np.ones(3), A, A @ corner)
    np.testing.assert_allclose(theta, corner, atol=1e-9)


def test_nearly_singular_hessian_far_unconstrained_optimum():
    # The unconstrained optimum lies ten orders of magnitude away from the feasible set.
    H = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-9]])
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    b = np.ones(4)
    theta = solve_qp(H, np.array([1.0, 2.0]), A, b)
    assert np.all(A @ theta - b <= 1e-12)
    # 0.5 * (t1 + t2)**2 - t1 - 2 * t2 on the square: t2 = 1, then t1 = 0.
    np.testing.assert_allclose(theta, [0.0, 1.0], atol=1e-6)


# --- the non-negative least squares behind the solver ------------------------------------
def _nnls_problem(rng, kind):
    m, n = int(rng.integers(1, 9)), int(rng.integers(1, 25))
    E = rng.standard_normal((m, n))
    f = rng.standard_normal(m)
    if kind == "repeated columns":
        E[:, rng.integers(0, n)] = E[:, rng.integers(0, n)]
    elif kind == "least distance":  # the shape that the solver poses
        E = np.vstack([E[:-1] / np.linalg.norm(E[:-1], axis=0), rng.uniform(-3, 3, size=(1, n))])
        f = np.r_[np.zeros(m - 1), 1.0]
    return E, f


@pytest.mark.parametrize("kind", ["plain", "repeated columns", "least distance"])
def test_own_non_negative_least_squares_meets_the_optimality_conditions(kind):
    rng = np.random.default_rng(0)
    for _ in range(300):
        E, f = _nnls_problem(rng, kind)
        u = qp._nnls(E, f)
        assert np.all(u >= 0.0)
        assert qp._is_nnls_solution(E, f, u)
        r = f - E @ u
        if np.linalg.norm(r) <= 1e-9 * np.linalg.norm(f):
            continue  # solved exactly: nothing is left to reduce
        w = E.T @ r
        size = np.linalg.norm(E, axis=0) * np.linalg.norm(r)
        assert np.all(w <= 1e-8 * size)  # no column reduces the residual further
        assert np.all(np.abs(w[u > 0.0]) <= 1e-8 * size[u > 0.0])  # columns in use: orthogonal


def test_a_point_that_is_not_a_solution_is_recognised():
    rng = np.random.default_rng(1)
    E, f = _nnls_problem(rng, "plain")
    while not np.any(qp._nnls(E, f) > 0.0):
        E, f = _nnls_problem(rng, "plain")
    u = qp._nnls(E, f)
    assert qp._is_nnls_solution(E, f, u)
    assert not qp._is_nnls_solution(E, f, np.zeros_like(u))  # a column still helps
    assert not qp._is_nnls_solution(E, f, 1.01 * u)  # columns in use not orthogonal
    assert not qp._is_nnls_solution(E, f, -u)
    # SciPy 1.15 returned points like this one: huge, worse than zero, and with columns
    # that are orthogonal to the residual to nine digits.
    far = u + 1e6 * np.abs(rng.standard_normal(u.size))
    assert not qp._is_nnls_solution(E, f, far)


@pytest.mark.parametrize("wrong", ["zero", "scaled", "raises"])
def test_a_wrong_answer_of_the_library_routine_does_not_reach_the_result(monkeypatch, wrong):
    # The solver of 0.4.1 returned what SLSQP gave it without a look (QA M1).  The exact
    # solver must not repeat that with the routine it relies on: the non-negative least
    # squares of SciPy 1.15 returns points that are not solutions for some problems.
    rng = np.random.default_rng(3)
    programmes = [_random_programme(rng, int(rng.integers(2, 7)), 14) for _ in range(25)]
    expected = [solve_qp(*programme) for programme in programmes]

    def broken(E, f, *args, **kwargs):
        if wrong == "raises":
            raise RuntimeError("Maximum number of iterations reached.")
        u, _ = nnls(E, f, *args, **kwargs)
        return (np.zeros_like(u) if wrong == "zero" else 3.0 * u), 0.0

    monkeypatch.setattr(qp, "nnls", broken)
    for programme, theta in zip(programmes, expected, strict=True):
        np.testing.assert_allclose(solve_qp(*programme), theta, rtol=1e-7, atol=1e-9)
    A = np.array([[1.0, 0.0], [-1.0, 0.0]])
    with pytest.raises(InfeasibleConstraintsError):
        solve_qp(np.eye(2), np.ones(2), A, np.array([0.0, -1.0]))


def test_move_limits_of_a_controller_with_three_free_moves():
    # This programme of the predictive controller (twelve rows: bounds on the input and
    # on each move) was answered with "the constraints contradict each other" under
    # SciPy 1.15.3, whose non-negative least squares returned a point that is none.
    H = np.array(
        [
            [140.40057997056772, 107.90759642788467, 76.9693086177202],
            [107.90759642788467, 84.20165677276012, 61.02888773842464],
            [76.9693086177202, 61.02888773842464, 45.097467522440326],
        ]
    )
    c = np.array([102.26196543603776, 81.02332198538112, 61.067046847613874])
    cumulative = np.tril(np.ones((3, 3)))
    A = np.vstack([cumulative, -cumulative, np.eye(3), -np.eye(3)])
    b = np.r_[np.full(3, 0.519), np.full(3, 0.481), np.full(6, 0.001)]
    np.testing.assert_allclose(solve_qp(H, c, A, b), [0.001, 0.001, 0.001], atol=1e-12)
