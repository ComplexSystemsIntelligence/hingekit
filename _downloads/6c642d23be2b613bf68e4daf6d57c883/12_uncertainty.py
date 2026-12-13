"""
How far to trust a prediction: intervals by region and monitoring of the error
==============================================================================

Run:  python examples/12_uncertainty.py [--plot]

.. admonition:: In the book

   `Chapter 11 of the book <../book/11-how-far-to-trust-a.html>`__, *How far to trust a prediction*, explains the method. Its worked example, :ref:`sphx_glr_auto_examples_book_ch11_trust.py`, goes through the functions and their parameters step by step.
"""

from __future__ import annotations

import sys

import numpy as np

import hingekit as hk

# The noise is ten times larger on the right-hand side of the hinge.
rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (4000, 1))
y = np.abs(X[:, 0]) + np.where(X[:, 0] > 0, 0.4, 0.04) * rng.normal(size=4000)
fit, cal, test = slice(0, 1500), slice(1500, 3000), slice(3000, 4000)
tree = hk.HingingHyperplaneTree(max_depth=0, random_state=0).fit(X[fit], y[fit])

# Split conformal prediction: one width for all data, or one per linear region.
left, right = X[test, 0] < 0, X[test, 0] > 0
print("90 % prediction intervals     width left  width right  coverage left  coverage right")
for label, by_region in (("one width", False), ("width by region", True)):
    ci = hk.ConformalIntervals(tree, alpha=0.1, by_region=by_region).fit(X[cal], y[cal])
    w = ci.widths(np.array([[-0.5], [0.5]]))
    _, low, high = ci.predict(X[test])
    inside = (y[test] >= low) & (y[test] <= high)
    print(f"  {label:26s}  {w[0]:10.3f}  {w[1]:11.3f}  {inside[left].mean():13.3f}"
          f"  {inside[right].mean():14.3f}")

# Confidence band of the local planes: narrow, because it is about the mean.
band = hk.local_confidence_band(tree, X[fit], y[fit], np.array([[-0.5], [0.5]]))
print(f"\n95 % confidence band of the local plane: +-{band[0]:.3f} (left), +-{band[1]:.3f} (right)")

# Monitoring the error once labels arrive: the process changes on the left side only.
monitor = hk.PerformanceMonitor(tree).fit(X[cal], y[cal])
changed = y[test] + 0.3 * (X[test, 0] < 0)
report = monitor.check(X[test], changed)
print(f"\nError after the change: {report['rmse']:.3f} against {report['reference_rmse']:.3f}"
      f" before; overall alarm: {report['degraded']}")
for row in report["regions"]:
    print(f"  region {row['region']}: RMSE {row['reference_rmse']:.3f} -> {row['rmse']:.3f}"
          f"  (x{row['ratio']:.1f}){'  FLAGGED' if row['flag'] else ''}")
monitor.update(X[cal][:300], y[cal][:300])
monitor.update(X[test], changed)
print(f"Page-Hinkley alarm after {monitor.alarm_at_ - 300} samples of the changed process")

if "--plot" in sys.argv:
    from hingekit import plotting

    ci = hk.ConformalIntervals(tree).fit(X[cal], y[cal])
    centre, low, high = ci.predict(X[test])
    with plotting.style():
        ax = plotting.plot_intervals(X[test, 0], centre, low, high, y[test])
        ax.figure.savefig("intervals.png", dpi=150)
