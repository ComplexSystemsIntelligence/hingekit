"""A sigmoid neural network read, ranked and pruned as a fuzzy rule base.

A NARX model of the simulated water heater,

    y(k) = f(y(k-1), y(k-2), u(k-3), u(k-4)),

is trained as a network with six hidden neurons.  Every neuron is one fuzzy rule.  The
rules are ranked by their contribution, the least important ones are removed, and the
similarity of the remaining rules is measured.

Run:  python examples/06_neural_network_rules.py [--plot]
"""

from __future__ import annotations

import sys

import numpy as np

from hingekit import NeuralRuleBase, SigmoidNetworkRegressor, free_run, narx_regressors, rmse
from hingekit.datasets import make_water_heater

N_Y, N_U, DELAY = 2, 2, 3
NAMES = ["y(k-1)", "y(k-2)", "u(k-3)", "u(k-4)"]
train = make_water_heater(1000, random_state=0)
test = make_water_heater(1000, random_state=1)
X_train, y_train = narx_regressors(train.y, train.u, n_y=N_Y, n_u=N_U, delay=DELAY)
X_test, y_test = narx_regressors(test.y, test.u, n_y=N_Y, n_u=N_U, delay=DELAY)
lag = len(test.y) - len(y_test)


def free_run_error(model) -> float:
    simulated = free_run(
        model.predict, test.y[:lag], test.u, n_y=N_Y, n_u=N_U, delay=DELAY, clip=(0.0, 60.0)
    )
    return rmse(test.y[lag:], simulated[lag:])


network = SigmoidNetworkRegressor(n_hidden=6, random_state=0).fit(X_train, y_train).network_
rules = NeuralRuleBase(network)
difference = np.abs(rules.predict(X_test) - network.predict(X_test)).max()
# The difference is rounding error; its exact size depends on the machine.
print(
    f"The rule base gives the same values as the network: {'yes' if difference < 1e-10 else 'NO'}"
)

print(f"\n{'Model':30s} {'train':>8s} {'test':>8s} {'free run':>9s}   (RMSE, degrees Celsius)")
for name, model in [
    ("Network, 6 neurons", network),
    ("One rule removed", rules.prune(X_train, y_train, n_remove=1)),
    ("Two rules removed", rules.prune(X_train, y_train, n_remove=2)),
    ("Three rules removed", rules.prune(X_train, y_train, n_remove=3)),
]:
    print(
        f"{name:30s} {rmse(y_train, model.predict(X_train)):8.4f}"
        f" {rmse(y_test, model.predict(X_test)):8.4f} {free_run_error(model):9.3f}"
    )

ranking = rules.rank(X_train, y_train)
spread = float(np.std(y_train))
print("\nRules in order of importance: the error reduction ratio, and what it stands for in")
print(f"degrees (its square root times the spread of the output, {spread:.2f} degrees)")
for neuron, err in zip(ranking.order, ranking.err, strict=True):
    print(f"  rule {neuron + 1}: {err:.2e}  {np.sqrt(err) * spread:6.3f}")

similarity = rules.similarity(X_train.min(axis=0), X_train.max(axis=0))
i, j = np.unravel_index(np.argmax(similarity - np.eye(len(similarity))), similarity.shape)
print(f"\nMost similar pair of rules: {i + 1} and {j + 1} (similarity {similarity[i, j]:.2f})")
coords, share = rules.neuron_map(similarity, return_share=True)
print(f"A map with two axes keeps {100.0 * share:.0f} % of the structure of the similarity matrix")
distance = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
print("Rules that share a spot on the map, and how similar they are:")
for first in range(len(coords)):
    for second in range(first + 1, len(coords)):
        if distance[first, second] < 0.05:
            print(f"  rules {first + 1} and {second + 1}: {similarity[first, second]:.2f}")

print("\nThe most important rule:")
print(" ", rules.rules(NAMES)[ranking.order[0]])

if "--plot" in sys.argv:
    import matplotlib.pyplot as plt

    from hingekit import plotting

    low, high = X_train.min(axis=0), X_train.max(axis=0)
    names = [f"rule {j + 1}" for j in range(network.n_hidden)]
    with plotting.style():
        plotting.plot_memberships(rules, low, high, feature_names=NAMES).savefig(
            "nn_memberships.png", dpi=150
        )
        plotting.plot_neuron_map(coords, names, share=share).figure.savefig(
            "nn_rule_map.png", dpi=150
        )
        plotting.plot_error_reduction(ranking).figure.savefig("nn_ranking.png", dpi=150)
    plt.close("all")
    print("\nSaved nn_memberships.png, nn_rule_map.png and nn_ranking.png")
