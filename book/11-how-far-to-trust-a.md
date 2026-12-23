# 11 How far to trust a prediction

> A prediction without a statement of its uncertainty invites over-confidence. A hinge model offers a natural way to make such statements, because its error is rarely the same in all of its regions and the regions are known.

Source: https://complexsystemsintelligence.github.io/hingekit/book/11-how-far-to-trust-a.html

## Chapter 11
How far to trust a prediction

A prediction without a statement of its uncertainty invites over-confidence. A hinge model offers a natural way to make such statements, because its error is rarely the same in all of its regions and the regions are known. This chapter attaches prediction intervals to a model by conformal prediction, calibrated region by region; gives the classical confidence band of the local planes; and watches the error of a model in use, again by region.

### 11.1 Prediction intervals by conformal prediction

Split conformal prediction [[35]] needs no assumption about the model or about the distribution of the noise. A calibration set that was not used for fitting gives the absolute residuals ri=|yi−ŷ(xi)|, i=1,…,n. Let q be the ⌈(n+1)(1−α)⌉-th smallest of them. For a new sample drawn from the same source,

| P(y∈[ŷ(x)−q,ŷ(x)+q])≥1−α, | (11.1) |
|---|---|

whatever the model. The argument is short. If the calibration samples and the new sample come from the same source in an arbitrary order, the residual of the new sample is equally likely to take any rank among the n+1 residuals. It is therefore among the ⌈(n+1)(1−α)⌉ smallest with a probability of at least 1−α, and that is the event that the interval covers the observation. The same counting shows that the coverage exceeds 1−α by at most 1∕(n+1) when the residuals are distinct, so the intervals are not conservative. The probability refers to the draw of the calibration set and of the new sample together: one particular calibration set, when it is small, can give a coverage noticeably below or above the nominal value, as the worked example of this chapter shows.

The guarantee is about the average over all inputs. An interval of one width is too wide where the model is accurate and too narrow where it is not.

The regions of a hinge model give the remedy. If the calibration is done separately in every linear region, eq. ([11.1]) holds within each region, and the width follows the local accuracy of the model (algorithm [11.1]). Regions with too few calibration samples fall back on the width of all data.

![Algorithm](https://complexsystemsintelligence.github.io/hingekit/book/main_web14x.svg)

```
ci = hk.[ConformalIntervals](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html)(model, alpha=0.1, by_region=True, min_region=30)
ci.fit(X_cal, y_cal)                      # data not used for fitting the model
prediction, lower, upper = ci.predict(X_new)
ci.widths(X_new);  ci.coverage(X_test, y_test);  ci.region_width_
```

![Figure 11.1](https://complexsystemsintelligence.github.io/hingekit/book/figures/uncertainty_intervals.png)

Figure 11.1. Ninety per cent prediction intervals of a hinge fitted to data whose noise is ten times larger on the right-hand side. Left: one width for all data. Right: one width for each of the two linear regions.

The example of fig. [11.1] is a single hinge with noise of standard deviation 0.04 on its left side and 0.4 on its right. Table [11.1] gives the numbers. With one width the overall coverage is 89 per cent, close to the ninety that was asked for, but it is made of 100 per cent on the left, where the interval is far too wide, and 78 per cent on the right, where it is too narrow. With a width per region both sides are covered at close to the nominal level, with an interval that is about ten times narrower on the left.

Table 11.1. Half-width and coverage of 90 % prediction intervals on the two sides of a hinge with unequal noise.

Half-width

Coverage, %

|  |  |  |
|---|---|---|
| Calibration | left | right | left | right |
| One width | 0.51 | 0.51 | 100 | 78 |
| By region | 0.07 | 0.66 | 89 | 89 |

### 11.2 Confidence bands of the local models

A prediction interval says where a new observation will fall. A confidence band says how well the model itself, the mean response, is known. Within a region the model is a linear regression on the training samples of that region, and the classical result applies. With the extended regressors Xe of the region, its residual variance s2 and n samples, the mean prediction at x lies within

| ŷ(x)±tn−d−1sxeT(XeTXe)−1xe | (11.2) |
|---|---|

with the chosen confidence, where t is the Student quantile.

```
half_width = hk.[local_confidence_band](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.local_confidence_band.html)(model, X_train, y_train, X_new, level=0.95)
```

In the example the band is ±0.003 on the left and ±0.027 on the right of the hinge, far narrower than the prediction intervals, since 0.66 is mostly noise that no model can remove. The band widens towards the edges of a region and is undefined in regions with fewer samples than a plane has parameters. It treats the hinges as fixed, so it describes the uncertainty of the planes and not that of the boundaries; near a hinge it is optimistic.

### 11.3 Watching the error of a model in use

When the true outputs of a model in use become available, the question is whether the model is still as good as it was. An overall error can hide the answer. If a process changes in one operating region, the samples from the unchanged regions dilute the signal. [PerformanceMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html) stores the reference error of every region and compares a new batch region by region.

For a stream of samples it runs the Page–Hinkley test [[36]] on the absolute errors. With the reference mean ē and standard deviation se of the absolute error and a tolerance δ, the test accumulates

| mt=∑i=1t(\|ei\|−ēse−δ),alarm when mt−min⁡i≤tmi>h. | (11.3) |
|---|---|

The sum drifts downwards while the errors are as before and climbs when they grow, and the alarm compares it with its lowest point so far.

```
monitor = hk.[PerformanceMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html)(model, ratio_threshold=1.5).fit(X_ref, y_ref)
report = monitor.check(X_batch, y_batch)      # overall and per region
report["degraded"], report["flagged_regions"], report["regions"]
monitor.update(x_new, y_new)                  # streaming; True once the alarm is raised
monitor.alarm_at_;  monitor.reset()
```

In the example the process is changed on the left side of the hinge only, by a shift of 0.3. The overall error rises by a factor of 1.32, below the alarm level of 1.5, so a monitor of the overall error stays silent. The error of the left region rises by a factor of 7.5, and the region is flagged. On the stream, the Page–Hinkley test raises its alarm 83 samples after the change.

### 11.4 Worked example: intervals and error monitoring on a process model

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/hingekit/blob/gh-pages/notebooks/auto_examples/book/ch11_trust.ipynb)[This example in the gallery, with its notebook and script: `ch11_trust.py`](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html)

The tools of chapter [11] applied to a regression problem whose noise depends on the operating region: prediction intervals with and without the regions, the effect of the calibration size and of the miscoverage level, the confidence band of the local planes, and a monitor that finds the region in which a process has changed.

The example is the script examples/book/ch11_trust.py of the repository; the [example gallery of the documentation](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html) shows it with its outputs and offers it as a notebook.

#### 11.4.1 A model whose error differs by region

The output is y= sin ⁡(x1)x2, and the measurement noise is four times larger for positive x1 than for negative. A hinge tree is fitted to 1500 samples; 1500 more are kept for calibration and 2000 for testing. The tree does not know about the noise, but its regions happen to separate the two halves, since its root hinge runs close to x1=0.

```
import numpy as np

import hingekit as hk

rng = np.random.default_rng(0)
X = rng.uniform(-2, 2, (5000, 2))
noise = np.where(X[:, 0] > 0, 0.4, 0.1)
y = np.sin(X[:, 0]) * X[:, 1] + noise * rng.normal(size=5000)
fit, cal, test = slice(0, 1500), slice(1500, 3000), slice(3000, 5000)
tree = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(2, random_state=0).fit(X[fit], y[fit])
ids = hk.[region_ids](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.analysis.region_ids.html)(tree, X[test])
residual = y[test] - tree.predict(X[test])
print("region  samples  share with x1 > 0  RMSE")
for key in np.unique(ids):
    part = ids == key
    print(
        f"{key:>6s}  {part.sum():7d}  {np.mean(X[test][part, 0] > 0):17.2f}  "
        f"{np.sqrt(np.mean(residual[part] ** 2)):.3f}"
    )
```

```
region  samples  share with x1 > 0  RMSE
   3:0      240               0.73  0.381
   3:1      173               0.10  0.175
   4:0      205               0.99  0.419
   4:1      407               1.00  0.410
   5:0      472               0.00  0.117
   5:1      149               0.01  0.159
   6:0      191               0.93  0.388
   6:1      163               0.27  0.228
```

#### 11.4.2 Intervals with one width and with a width per region

[ConformalIntervals](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html) is calibrated on the held-out set. With by_region=False one half-width serves all predictions; it gives the right coverage overall, but covers the quiet half almost always and the noisy half too rarely. With by_region=True each region has its own width, and the coverage is close to the nominal ninety per cent on both halves.

```
import matplotlib.pyplot as plt

from hingekit import plotting

quiet, loud = X[test, 0] < 0, X[test, 0] > 0
intervals = {}
print(
    "calibration   mean width quiet / noisy   coverage quiet / noisy / all"
)
for label, by_region in (("one width", False), ("by region", True)):
    ci = hk.[ConformalIntervals](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html)(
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
with plotting.[style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html)():
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 2.8), sharey=True, layout="constrained"
    )
    for ax, (label, ci) in zip(axes, intervals.items(), strict=True):
        centre, low, high = ci.predict(cut)
        plotting.[plot_intervals](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_intervals.html)(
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
```

```
calibration   mean width quiet / noisy   coverage quiet / noisy / all
one width           0.51 / 0.51      1.000 / 0.789 / 0.892
by region           0.28 / 0.66      0.919 / 0.893 / 0.905
widths by region: {’3:0’: 0.59, ’3:1’: 0.27, ’4:0’: 0.72, ’4:1’: 0.67, ’5:0’: 0.19, ’5:1’: 0 ...
```

![Figure 11.2](https://complexsystemsintelligence.github.io/hingekit/book/figures/worked_ch11_1.png)

Figure 11.2. Prediction intervals along a cut atx2=1, with one width (left) and with a width per region (right).

#### 11.4.3 The miscoverage level and the size of the calibration set

The level alpha is the share of observations allowed outside the interval. The first table shows that the achieved coverage follows the requested one. The second varies the calibration set. The guarantee of conformal prediction holds on average over calibration sets of any size, but a single small set gives a noisy width: with 50 samples the coverage of this particular set is well below ninety per cent. With min_region=30 a region with fewer calibration samples falls back on the common width, so the number of regions with their own width grows with the data; a few hundred samples are needed before all eight regions are calibrated on their own.

```
print("alpha  requested  achieved  mean half-width")
for alpha in (0.2, 0.1, 0.05, 0.01):
    ci = hk.[ConformalIntervals](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html)(tree, alpha=alpha).fit(X[cal], y[cal])
    print(
        f"{alpha:5.2f}  {1 - alpha:9.2f}  {ci.coverage(X[test], y[test]):8.3f}  "
        f"{ci.widths(X[test]).mean():15.2f}"
    )
print(
    "\ncalibration samples  regions with own width  achieved coverage"
)
for n in (50, 150, 500, 1500):
    ci = hk.[ConformalIntervals](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html)(tree, alpha=0.1).fit(
        X[1500 : 1500 + n], y[1500 : 1500 + n]
    )
    print(
        f"{n:19d}  {len(ci.region_width_):22d}  {ci.coverage(X[test], y[test]):17.3f}"
    )
```

```
alpha  requested  achieved  mean half-width
 0.20       0.80     0.790             0.34
 0.10       0.90     0.905             0.48
 0.05       0.95     0.949             0.57
 0.01       0.99     0.993             0.86

calibration samples  regions with own width  achieved coverage
                 50                       0              0.811
                150                       1              0.870
                500                       8              0.920
               1500                       8              0.905
```

#### 11.4.4 How well the planes are known

[local_confidence_band](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.local_confidence_band.html) gives the classical confidence band of the local plane at a point. It is several to ten times narrower than the prediction interval: with hundreds of samples per region the planes are well determined, and what remains is noise. The band is wider at the corner of the square than in its interior, and wider when the model was fitted to a fifth of the data.

```
points = np.array([[-1.0, 0.0], [-1.9, 1.9], [1.0, 0.0], [1.9, -1.9]])
band = hk.[local_confidence_band](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.local_confidence_band.html)(tree, X[fit], y[fit], points)
small = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(2, random_state=0).fit(
    X[:300], y[:300]
)
band_small = hk.[local_confidence_band](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.local_confidence_band.html)(small, X[:300], y[:300], points)
half = intervals["by region"].widths(points)
print(
    "point           band, 1500 samples  band, 300 samples  prediction half-width"
)
for p, b, bs, w in zip(points, band, band_small, half, strict=True):
    print(f"{p!s:14s}  {b:18.3f}  {bs:17.3f}  {w:21.2f}")
```

```
point           band, 1500 samples  band, 300 samples  prediction half-width
[-1.  0.]                    0.019              0.037                   0.19
[-1.9  1.9]                  0.028              0.073                   0.19
[1. 0.]                      0.102              0.173                   0.72
[ 1.9 -1.9]                  0.103              0.224                   0.67
```

#### 11.4.5 Monitoring the error by region

In use, the process changes in one corner of the operating range: for x1<0 and x2>0 the output shifts by 0.3. The overall error grows too little to raise an alarm at the threshold of 1.5. PerformanceMonitor.check compares region by region and flags the regions that contain the change.

On a stream, update runs the Page-Hinkley test. Its two parameters trade speed against false alarms: delta is the increase of the error that is tolerated, threshold the evidence required. The change here affects a quarter of the samples, and the default setting is too tolerant to see it. A smaller delta detects it after a few dozen samples. Lowering both goes too far: the alarm is raised during the unchanged part of the stream.

```
monitor = hk.[PerformanceMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html)(tree, ratio_threshold=1.5).fit(
    X[cal], y[cal]
)
shift = 0.3 * ((X[test, 0] < 0) & (X[test, 1] > 0))
report = monitor.check(X[test], y[test] + shift)
print(
    f"overall: RMSE {report[’reference_rmse’]:.3f} -> {report[’rmse’]:.3f} "
    f"(ratio {report[’ratio’]:.2f}), alarm: {report[’degraded’]}"
)
print("region  samples  reference  now    ratio  flag")
for row in report["regions"]:
    print(
        f"{row[’region’]:>6s}  {row[’n_samples’]:7d}  {row[’reference_rmse’]:9.3f}  "
        f"{row[’rmse’]:.3f}  {row[’ratio’]:5.2f}  {’yes’ if row[’flag’] else ’’}"
    )
print(
    "\nPage-Hinkley test on the stream: 500 unchanged samples, then the changed process"
)
print("delta  threshold  false alarm  alarm after the change")
for delta, threshold in ((0.5, 25.0), (0.2, 25.0), (0.1, 15.0)):
    stream = hk.[PerformanceMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html)(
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
```

```
overall: RMSE 0.303 -> 0.347 (ratio 1.15), alarm: False
region  samples  reference  now    ratio  flag
   3:0      240      0.359  0.381   1.06
   3:1      173      0.171  0.175   1.02
   4:0      205      0.413  0.419   1.01
   4:1      407      0.391  0.410   1.05
   5:0      472      0.107  0.253   2.36  yes
   5:1      149      0.134  0.327   2.45  yes
   6:0      191      0.405  0.401   0.99
   6:1      163      0.293  0.351   1.20

Page-Hinkley test on the stream: 500 unchanged samples, then the changed process
delta  threshold  false alarm  alarm after the change
  0.5         25  False        none in 2000 samples
  0.2         25  False        71 samples
  0.1         15  True         (alarm was already raised)
```

In a nutshell: Statements of trust

Use [ConformalIntervals](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.ConformalIntervals.html) with a calibration set for intervals that need no assumption about the model or the noise, by region where the regions have enough data. Use [local_confidence_band](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.local_confidence_band.html) to see how well the planes are determined. Run [PerformanceMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.uncertainty.PerformanceMonitor.html) beside [DriftMonitor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.mlops.DriftMonitor.html) (chapter [12]): the first needs the true outputs and says whether the model is worse, the second needs only inputs and says whether the data have moved.
