"""
Intervals and error monitoring on a process model
=================================================

The tools of `Chapter 11 of the book <../../book/11-how-far-to-trust-a.html>`__ applied to a regression problem whose noise depends on
the operating region: prediction intervals with and without the regions, the
effect of the calibration size and of the miscoverage level, the confidence
band of the local planes, and a monitor that finds the region in which a
process has changed.

.. admonition:: In the book

   This page is the worked example of `Chapter 11 of the book <../../book/11-how-far-to-trust-a.html>`__, *How far to trust a prediction*, which gives the theory, the algorithms and the parameters behind it. The same code and output close the chapter in the `web edition <../../book/11-how-far-to-trust-a.html#worked-example>`__ and in the `PDF <../../hingekit-book.pdf>`__. Every function used below links to its page in the API reference.
"""

# %%
# A model whose error differs by region
# -------------------------------------
# The output is :math:`y = \sin(x_1)\,x_2`, and the measurement noise is four
# times larger for positive :math:`x_1` than for negative. A hinge tree is
# fitted to 1500 samples; 1500 more are kept for calibration and 2000 for
# testing. The tree does not know about the noise, but its regions happen to
# separate the two halves, since its root hinge runs close to :math:`x_1 = 0`.
import numpy as np

import hingekit as hk

rng = np.random.default_rng(0)
X = rng.uniform(-2, 2, (5000, 2))
noise = np.where(X[:, 0] > 0, 0.4, 0.1)
y = np.sin(X[:, 0]) * X[:, 1] + noise * rng.normal(size=5000)
fit, cal, test = slice(0, 1500), slice(1500, 3000), slice(3000, 5000)
tree = hk.HingingHyperplaneTree(2, random_state=0).fit(X[fit], y[fit])
ids = hk.region_ids(tree, X[test])
residual = y[test] - tree.predict(X[test])
print("region  samples  share with x1 > 0  RMSE")
for key in np.unique(ids):
    part = ids == key
    print(
        f"{key:>6s}  {part.sum():7d}  {np.mean(X[test][part, 0] > 0):17.2f}  "
        f"{np.sqrt(np.mean(residual[part] ** 2)):.3f}"
    )

# %%
# Intervals with one width and with a width per region
# ----------------------------------------------------
# ``ConformalIntervals`` is calibrated on the held-out set. With
# ``by_region=False`` one half-width serves all predictions; it gives the right
# coverage overall, but covers the quiet half almost always and the noisy half
# too rarely. With ``by_region=True`` each region has its own width, and the
# coverage is close to the nominal ninety per cent on both halves.
#
# Prediction intervals along a cut at :math:`x_2 = 1`, with one width
# (left) and with a width per region (right).
import matplotlib.pyplot as plt

from hingekit import plotting

quiet, loud = X[test, 0] < 0, X[test, 0] > 0
intervals = {}
print(
    "calibration   mean width quiet / noisy   coverage quiet / noisy / all"
)
for label, by_region in (("one width", False), ("by region", True)):
    ci = hk.ConformalIntervals(
        tree, alpha=0.1, by_region=by_region
    ).fit(X[cal], y[cal])
    intervals[label] = ci
    _, low, high = ci.predict(X[test])
    inside = (y[test] >= low) & (y[test] <= high)
    width = ci.widths(X[test])
    print(
        f"{label:12s}  {width[quiet].mean():10.2f} / {width[loud].mean():.2f}      "
        f"{inside[quiet].mean():.3f} / {inside[loud].mean():.3f} / {inside.mean():.3f}"
    )
print(
    "widths by region:",
    {
        k: round(v, 2)
        for k, v in intervals["by region"].region_width_.items()
    },
)
cut = np.column_stack([np.linspace(-2, 2, 300), np.ones(300)])
near = np.abs(X[test, 1] - 1.0) < 0.15
with plotting.style():
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 2.8), sharey=True, layout="constrained"
    )
    for ax, (label, ci) in zip(axes, intervals.items(), strict=True):
        centre, low, high = ci.predict(cut)
        plotting.plot_intervals(
            cut[:, 0], centre, low, high, ax=ax, x_label="x1"
        )
        ax.scatter(
            X[test][near, 0],
            y[test][near],
            s=5,
            color=plotting.REFERENCE,
            linewidths=0,
        )
        ax.set_title(label, fontsize=9)
    axes[1].set_ylabel("")

# %%
# The miscoverage level and the size of the calibration set
# ---------------------------------------------------------
# The level ``alpha`` is the share of observations allowed outside the
# interval. The first table shows that the achieved coverage follows the
# requested one. The second varies the calibration set. The guarantee of
# conformal prediction holds on average over calibration sets of any size, but
# a single small set gives a noisy width: with 50 samples the coverage of this
# particular set is well below ninety per cent. With ``min_region=30`` a region
# with fewer calibration samples falls back on the common width, so the number
# of regions with their own width grows with the data; a few hundred samples
# are needed before all eight regions are calibrated on their own.
print("alpha  requested  achieved  mean half-width")
for alpha in (0.2, 0.1, 0.05, 0.01):
    ci = hk.ConformalIntervals(tree, alpha=alpha).fit(X[cal], y[cal])
    print(
        f"{alpha:5.2f}  {1 - alpha:9.2f}  {ci.coverage(X[test], y[test]):8.3f}  "
        f"{ci.widths(X[test]).mean():15.2f}"
    )
print(
    "\ncalibration samples  regions with own width  achieved coverage"
)
for n in (50, 150, 500, 1500):
    ci = hk.ConformalIntervals(tree, alpha=0.1).fit(
        X[1500 : 1500 + n], y[1500 : 1500 + n]
    )
    print(
        f"{n:19d}  {len(ci.region_width_):22d}  {ci.coverage(X[test], y[test]):17.3f}"
    )

# %%
# How well the planes are known
# -----------------------------
# ``local_confidence_band`` gives the classical confidence band of the local
# plane at a point. It is several to ten times narrower than the prediction
# interval: with hundreds of samples per region the planes are well
# determined, and what remains is noise. The band is wider at the corner of
# the square than in its interior, and wider when the model was fitted to a
# fifth of the data.
points = np.array([[-1.0, 0.0], [-1.9, 1.9], [1.0, 0.0], [1.9, -1.9]])
band = hk.local_confidence_band(tree, X[fit], y[fit], points)
small = hk.HingingHyperplaneTree(2, random_state=0).fit(
    X[:300], y[:300]
)
band_small = hk.local_confidence_band(small, X[:300], y[:300], points)
half = intervals["by region"].widths(points)
print(
    "point           band, 1500 samples  band, 300 samples  prediction half-width"
)
for p, b, bs, w in zip(points, band, band_small, half, strict=True):
    print(f"{p!s:14s}  {b:18.3f}  {bs:17.3f}  {w:21.2f}")

# %%
# Monitoring the error by region
# ------------------------------
# In use, the process changes in one corner of the operating range: for
# :math:`x_1 < 0` and :math:`x_2 > 0` the output shifts by 0.3. The overall
# error grows too little to raise an alarm at the threshold of 1.5.
# ``PerformanceMonitor.check`` compares region by region and flags the regions
# that contain the change.
#
# On a stream, ``update`` runs the Page-Hinkley test. Its two parameters trade
# speed against false alarms: ``delta`` is the increase of the error that is
# tolerated, ``threshold`` the evidence required. The change here affects a
# quarter of the samples, and the default setting is too tolerant to see it. A
# smaller ``delta`` detects it after a few dozen samples. Lowering both goes
# too far: the alarm is raised during the unchanged part of the stream.
monitor = hk.PerformanceMonitor(tree, ratio_threshold=1.5).fit(
    X[cal], y[cal]
)
shift = 0.3 * ((X[test, 0] < 0) & (X[test, 1] > 0))
report = monitor.check(X[test], y[test] + shift)
print(
    f"overall: RMSE {report['reference_rmse']:.3f} -> {report['rmse']:.3f} "
    f"(ratio {report['ratio']:.2f}), alarm: {report['degraded']}"
)
print("region  samples  reference  now    ratio  flag")
for row in report["regions"]:
    print(
        f"{row['region']:>6s}  {row['n_samples']:7d}  {row['reference_rmse']:9.3f}  "
        f"{row['rmse']:.3f}  {row['ratio']:5.2f}  {'yes' if row['flag'] else ''}"
    )
print(
    "\nPage-Hinkley test on the stream: 500 unchanged samples, then the changed process"
)
print("delta  threshold  false alarm  alarm after the change")
for delta, threshold in ((0.5, 25.0), (0.2, 25.0), (0.1, 15.0)):
    stream = hk.PerformanceMonitor(
        tree, delta=delta, threshold=threshold
    ).fit(X[cal], y[cal])
    stream.update(X[cal][:500], y[cal][:500])
    false_alarm = stream.alarm_at_ is not None
    stream.update(X[test], y[test] + shift)
    if false_alarm:
        after = "(alarm was already raised)"
    elif stream.alarm_at_ is None:
        after = "none in 2000 samples"
    else:
        after = f"{stream.alarm_at_ - 500} samples"
    print(
        f"{delta:5.1f}  {threshold:9.0f}  {false_alarm!s:11}  {after}"
    )
