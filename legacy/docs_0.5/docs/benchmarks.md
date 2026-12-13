# Benchmarks

## How the models compare

Six models were fitted with fixed settings, without tuning, in a shuffled ten-fold
cross-validation on four data sets:

- **Friedman**: Friedman's function with ten inputs, five of them irrelevant, and noise
  of standard deviation 1 (3000 samples, generated). No model can have a test RMSE
  below 1.
- **Sinc surface**: a radial sinc function of two inputs with noise of standard
  deviation 0.05 (3000 samples, generated).
- **Abalone**: age of abalone from seven physical measurements (4177 samples).
- **kin8nm**: forward kinematics of a robot arm with eight joints (8192 samples).

Gradient boosting is included as a black-box reference: it shows what accuracy is
available when the model does not have to be read.

![Four panels of horizontal bars with the test error of six models on four data sets](img/benchmark.png)

*Test RMSE with its standard deviation over the folds; lower is better. Drawn by `scripts/make_figures.py` from the results file.*

Test RMSE, mean over the ten folds; the best value of each column is in bold:

<!-- numbers: benchmarks/results/benchmark.md -->
| Model | Friedman | Sinc surface | Abalone | kin8nm |
|---|---|---|---|---|
| Hinge tree, depth 3 | 1.122 | 0.151 | 2.169 | 0.111 |
| Additive hinge model, 4 hinges | 1.168 | 0.182 | 2.109 | 0.123 |
| Additive hinge model, 8 hinges | **1.105** | 0.165 | **2.086** | **0.108** |
| CART, at least 10 samples per leaf | 2.387 | 0.072 | 2.429 | 0.188 |
| Linear regression | 2.629 | 0.200 | 2.239 | 0.202 |
| Gradient boosting (black box) | 1.263 | **0.057** | 2.207 | 0.125 |

Training RMSE and model size:

<!-- numbers: benchmarks/results/benchmark.md -->
| Model | Friedman | Sinc surface | Abalone | kin8nm |
|---|---|---|---|---|
| Hinge tree, depth 3 | 1.039 (8 leaves) | 0.148 (8 leaves) | 1.996 (4 to 8 leaves) | 0.108 (8 leaves) |
| Additive hinge model, 4 hinges | 1.134 (4 hinges) | 0.181 (4 hinges) | 2.046 (4 hinges) | 0.121 (4 hinges) |
| Additive hinge model, 8 hinges | 1.041 (8 hinges) | 0.161 (8 hinges) | 2.028 (8 hinges) | 0.105 (8 hinges) |
| CART, at least 10 samples per leaf | 1.649 (205 to 214 leaves) | 0.055 (205 to 212 leaves) | 1.787 (287 to 296 leaves) | 0.127 (570 to 589 leaves) |
| Linear regression | 2.621 | 0.201 | 2.215 | 0.202 |
| Gradient boosting (black box) | 0.637 | 0.043 | 1.550 | 0.091 |

What the tables show:

<!-- numbers: benchmarks/results/benchmark.md -->
- **Friedman, abalone, kin8nm.** The best hinge model is the most accurate of the six on
  all three, ahead of gradient boosting with its default settings
  (1.105 against 1.263,
  2.086 against 2.207 and
  0.108 against 0.125). Tuned boosting
  would narrow or close that gap; the point is that a model with eight hinges is in the
  same range.
- **Against CART.** A hinge tree with at most eight leaves generalises better than a
  CART tree with several hundred leaves on those three sets.
- **Sinc surface.** Here the order is reversed. A surface with radial ripples needs many
  pieces, and eight hinges are too few: CART and gradient boosting are two to three times more
  accurate.
- **Training and test error.** For the hinge models the test error is at most about a
  tenth above the training error. For gradient boosting it is a third to twice as much
  above.
- **Tree or sum.** With the same number of pieces neither wins everywhere; see the
  [concepts](concepts.md) page.

## Depth of the tree

The same cross-validation with deeper trees (`benchmarks/depth.py`):

<!-- numbers: benchmarks/results/depth.md -->
| Depth | Sinc surface: test RMSE | Leaves | Friedman: test RMSE | Leaves |
|---|---|---|---|---|
| 3 | 0.151 | 8 | 1.122 | 8 |
| 4 | 0.108 | 15 to 16 | 1.155 | 16 |
| 5 | 0.073 | 25 to 31 | 1.217 | 22 to 28 |
| 6 | 0.059 | 45 to 52 | 1.278 | 25 to 34 |

<!-- numbers: benchmarks/results/depth.md benchmarks/results/benchmark.md -->
On the sinc surface a tree of depth 6 comes close to gradient boosting (0.059 against
0.057) with 45 to 52 leaves. On Friedman's function, where the noise is large, more
depth makes the model worse. The depth has to be chosen by cross-validation.

## Starting the additive model

`benchmarks/starts.py` compares four ways of starting the fit of
`AdditiveHingeRegressor`. Every variant was fitted 15 times (five-fold cross-validation,
three repetitions, a separate seed for every fit) on at most 3000 samples of each data
set. Test RMSE, mean and standard deviation over the fits; the last two columns are
the mean fitting times in seconds on the computer of the benchmark.

<!-- numbers: benchmarks/results/starts.md -->
| Data set | Hinges | 1 random | 5 random | 1 tree | 1 tree + 4 random | Time, 5 random | Time, 1 tree |
|---|---|---|---|---|---|---|---|
| Friedman | 4 | 1.530 (0.348) | 1.191 (0.050) | 1.175 (0.039) | **1.163** (0.036) | 1.8 | 1.1 |
| Friedman | 8 | 1.141 (0.047) | 1.108 (0.035) | 1.130 (0.039) | **1.098** (0.034) | 6.8 | 2.2 |
| Sinc surface | 4 | 0.196 (0.009) | 0.190 (0.008) | 0.184 (0.009) | **0.183** (0.009) | 1.2 | 0.9 |
| Sinc surface | 8 | 0.182 (0.016) | 0.163 (0.015) | **0.120** (0.020) | 0.120 (0.020) | 2.9 | 1.4 |
| Abalone | 4 | 2.140 (0.112) | 2.119 (0.110) | **2.113** (0.095) | 2.122 (0.102) | 2.7 | 1.3 |
| Abalone | 8 | 2.120 (0.104) | 2.111 (0.103) | **2.110** (0.102) | 2.110 (0.102) | 19.7 | 3.1 |
| kin8nm | 4 | 0.135 (0.008) | **0.127** (0.007) | 0.130 (0.006) | 0.128 (0.006) | 0.8 | 1.0 |
| kin8nm | 8 | 0.116 (0.006) | 0.112 (0.004) | 0.113 (0.004) | **0.111** (0.003) | 5.5 | 2.0 |

What the table shows:

<!-- numbers: benchmarks/results/starts.md -->
- **One tree start against one random start.** The tree start has the lower error in
  8 of the 8 rows, and it is far more dependable where a single random start is not
  (Friedman with 4 hinges: 1.175 against 1.530, with a standard deviation of 0.039
  against 0.348).
- **One tree start against five random starts.** It has the lower error in 5 of the 8
  rows; over all rows its error is between 26 % lower and 3 % higher. It takes 16 to
  114 % of the time: on kin8nm with 4 hinges growing the tree costs more than the
  four further random starts.
- **A tree start added to four random starts** has the lowest error of the four in 4
  of the 8 rows.

One tree start is about as accurate as five random starts and usually cheaper. It is
not better everywhere, so five random starts remain the default; where fitting time
matters, `init="tree"` with `n_restarts=1` is the setting to try.

## Reproducing

```bash
python benchmarks/benchmark.py                 # the two generated data sets
python benchmarks/benchmark.py --data abalone.csv --name Abalone --data kin8nm.csv --name kin8nm
python benchmarks/depth.py
python benchmarks/starts.py --data abalone.csv --name Abalone --data kin8nm.csv --name kin8nm
```

Each script writes its table to `benchmarks/results`, and the tables on this page are
taken from there. Abalone (UCI Machine Learning Repository) and kin8nm (DELVE
collection) are public data sets that are not distributed with the package; they were
read from local copies as comma-separated tables with the target in the last column.
The abalone table holds the seven measurements, without the sex of the animal.

## Reproducibility

The same code with the same seed gives the same numbers on the same computer, run after
run. Between computers this holds for most results and not for all. Processors and
libraries of linear algebra round differently in the last digit, and some estimators
can turn a difference in the last digit into a difference in the third: a search that
is stopped by its limit of iterations, or a choice between two alternatives that are
equally good.

Version 0.5.0 removed the causes that could be removed:

- The two planes of a hinge are numbered by a rule. Before, rounding decided the
  numbering, the numbering decided which child of a tree was fitted first, and the same
  seed gave different trees on two computers.
- The support vector solver runs to a tolerance at which the set of support vectors,
  and with it the number of rules, is settled.
- The examples print whether two forms of a model agree, not the size of the rounding
  error between them.

What remains was measured by running the examples on a second computer, Linux on an
arm64 processor, against the recorded outputs, which were made with Linux on x86-64 and
the same versions of Python and of the libraries:

| Example | Difference between the two computers |
|---|---|
| 01 to 05: one hinge, trees, the additive model, constraints, dynamic models, control | None. Every printed digit is the same. |
| 06: a neural network as a rule base | From the third digit on, in the errors after pruning and in the ranking. The order of the rules and the conclusions are the same. The training of a sigmoid network ends in a flat valley and not at a point; see [the guide](guide/neural-network-rules.md#training). |
| 07: support vector regression as a rule base | The last printed digit, in two places. |

The test suite passes on both, and on the x86-64 computer also with the oldest
libraries tried: Python 3.10 with NumPy 2.2, SciPy 1.15 and scikit-learn 1.6. Other
platforms, macOS and Windows among them, have not been measured with this version. `python scripts/check_docs.py` runs every example on
your computer and lists what differs from the record. It fails where the documentation
disagrees with the record, and on the platform of the record where an example no longer
prints what was recorded.

For a result that has to be reproduced digit for digit, fix the platform together with
the seed: the same processor architecture and the same versions of NumPy, SciPy and
scikit-learn, which is what a container image does. The record and the numbers on this
page were computed with Python 3.13, NumPy 2.5, SciPy 1.18 and scikit-learn 1.9
(`examples/output/PLATFORM.txt`).
