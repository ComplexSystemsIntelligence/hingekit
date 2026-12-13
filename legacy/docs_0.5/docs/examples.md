# Examples

The `examples` folder holds seven scripts. Each runs in a few seconds to a minute and
prints its results. What they print is recorded in `examples/output`, together with the
platform it was recorded on, and the output shown on this page is taken from there.

On another platform some numbers come out differently. The fits are not convex, and a
different processor or linear-algebra library can tip one of them into a different
solution; [Benchmarks](benchmarks.md#reproducibility) says which examples this concerns.
`python scripts/check_docs.py` runs every example and lists what differs on your machine.

Every script also draws: run it with `--plot` and it saves the figures of this guide as
PNG files in the current folder, for example

```bash
python examples/05_predictive_control.py --plot
```

This needs matplotlib (`pip install hingekit[plot]`). The files are named below.

## 1. Quick start: `01_quickstart.py`

One hinge, then a tree on a surface made of four linear pieces.

<!-- output: 01_quickstart -->
```text
One hinge identified by constrained fuzzy c-regression
  type        : max
  planes      : [[0.805, -0.026], [-1.223, 0.978]]  (slope, intercept)
  hinge at x  : 0.495  (true 0.5)
  RMSE        : 0.099  (noise level 0.1)
  condition   : 1.000  (1 = crisp split agrees with the fuzzy partition)

Tree depth versus accuracy on a surface with four affine pieces
  depth  leaves  local models  test RMSE
      0       1             2  0.1165
      1       2             4  0.0200
      2       4             7  0.0054
      3       4             7  0.0054

The depth-1 tree, as text:
node 0 [N=600, RMSE=0.103, rho=0.97]: y = max(h1, h2)
  h1 = -1.14*x1 +0.773*x2 +0.585
  h2 = +0.925*x1 +1.02*x2 +0.0606
  if h1 >= h2:
    node 1 [N=360, RMSE=0.0186, rho=0.99]: y = max(h1, h2)
      h1 = -0.999*x1 +0.504*x2 +0.503
      h2 = -1.47*x1 +1.51*x2 +0.0173
  else:
    node 2 [N=240, RMSE=0.0151, rho=0.98]: y = max(h1, h2)
      h1 = +0.52*x1 +1.65*x2 -0.214
      h2 = +0.988*x1 +0.997*x2 +0.00981

Local model at x = [0.02, 0.9]: y = -1.468*x1 +1.507*x2 +0.017

A greedy tree with 3 leaves on 300 noisy samples of one period of a sine wave
  node  kind      samples  RMSE on its samples
     0  internal      300  0.179
     1  internal      235  0.080
     2  leaf           65  0.026
     3  leaf          172  0.043
     4  leaf           63  0.028
```

A leaf is a hinge and holds two local linear models. Where a hinge would leave one of
its planes with too few samples the leaf gets a single plane instead; at depth 2 this
happens in one of the four leaves. The tree stops at four leaves although a depth of 3
allows eight: further splits would not lower the error.

Figures: `hinge_quickstart.png`, `tree_regions.png`, and `tree_panels.png`, a tree with
one input drawn node by node.

## 2. The additive model as a ReLU network: `02_relu_network.py`

The fitted model is evaluated a second time as a network of rectified linear units, and
three ways of starting the fit are compared on Friedman's function.

<!-- output: 02_relu_network -->
```text
Additive hinge model with 6 hinges on Friedman's function (10 inputs, noise 1.0)
  the ReLU network gives the same values : yes
  test RMSE                              : 1.135

At the first test point the units [0, 1, 0, 1, 0, 1] are active; there the model is linear:
  gradient: [21.39, 2.85, -14.59, 9.84, 5.37, 0.19, 0.22, -0.13, 0.11, 0.54]
  the training data visit 25 of the 64 possible linear regions

How the units are placed before the fit (test RMSE, seconds)
  one random start             1.267    0.4 s
  five random starts           1.165    6.4 s
  one start from a hinge tree  1.166    1.6 s

For comparison, a hinge tree of depth 3 (8 leaves): 1.228
```

The times depend on the machine. The [benchmarks](benchmarks.md) page repeats the
comparison of the starts over many fits.

Figure: `relu_units.png`, a model with one input split into its units.

## 3. Constraints: `03_constraints.py`

A monotone curve from 60 noisy samples, and gain bounds for a dynamic model identified
from short, noisy records.

<!-- output: 03_constraints -->
```text
A saturating curve that can only rise, 60 noisy samples, tree of depth 2
                            smallest slope   RMSE to the true curve   local models   falling
  no constraint                     -3.068                   0.0947              7         3
  monotone increasing                0.000                   0.0534              3         0
  largest fall of the monotone tree between two points of a grid: 0.000
  other samples of the same curve: 27 of 40 monotone trees fall
  somewhere, each time at a split between two local models

Water heater, 20 records of 300 samples with measurement noise of 0.1 degrees
                            records with an implausible gain   median free-run RMSE
  no constraint                                           15                  0.720
  gain between 0 and 42                                    0                  0.726
  free-run error with the bounds: lower on 12 records, higher on 5, the same on 3
  local gains, no constraint: from -626.5 to 2196.8
  local gains, gain between 0 and 42: from 0.0 to 42.0
```

Figures: `constraints_monotone.png`, `constraints_parameter_plane.png` (the local models
of the two trees as points in the plane of slope and intercept), `constraints_gains.png`.

## 4. A dynamic model: `04_dynamic_model.py`

NARX models of the simulated water heater, judged by one-step prediction and by free
run. The results are on the [dynamic models](guide/dynamic-models.md) page.

Figures: `dynamic_free_run.png`, `dynamic_gains.png`.

## 5. Predictive control: `05_predictive_control.py`

The same predictive controller with a linear model and with hinge trees. The results
are on the [predictive control](guide/predictive-control.md) page.

Figure: `control_closed_loop.png`.

## 6. A neural network as a rule base: `06_neural_network_rules.py`

A network with six hidden neurons is trained as a dynamic model of the water heater,
rewritten as six fuzzy rules, ranked and pruned.

<!-- output: 06_neural_network_rules -->
```text
The rule base gives the same values as the network: yes

Model                             train     test  free run   (RMSE, degrees Celsius)
Network, 6 neurons               0.0091   0.0107     0.056
One rule removed                 0.0101   0.0118     0.071
Two rules removed                0.1007   0.1069     0.487
Three rules removed              0.2923   0.3164    25.694

Most similar pair of rules: 1 and 3 (similarity 0.47)
A map with two axes keeps 53 % of the structure of the similarity matrix
```

Figures: `nn_memberships.png`, `nn_ranking.png`, `nn_rule_map.png`.

## 7. Support vector regression as a rule base: `07_svr_rule_base.py`

<!-- output: 07_svr_rule_base -->
```text
One input, 61 noisy samples of sin(pi x) / (pi x)
                           rules     RMSE
  Support vector model        19   0.0386
  Step 1, reduced set          8   0.0425
  Step 3, rule selection       5   0.0578

  The final rules (Gaussian sets of width 0.50 around the stated centres):
    R1: IF x is about -0.00776 THEN y += +0.854
    R2: IF x is about -1.53 THEN y += -0.406
    R3: IF x is about 1.36 THEN y += -0.33
    R4: IF x is about -2.28 THEN y += +0.0464
    R5: IF x is about 2.7 THEN y += -0.0647
    bias: +0.158

Hammerstein system, two inputs scaled to [0, 1]
                           rules fuzzy sets     RMSE
  Support vector model        16         30   0.0111
  Step 1, reduced set         12         23   0.0145
  Step 2, set merging         12         10   0.0134
  Step 3, rule selection       8          8   0.0160
```

With one input the merging of similar sets is left out: a set is a rule there, and the
reduced set already keeps the rules apart. The rules are listed in the order in which
the selection picked them.

Figures: `svr_fit.png`, `svr_memberships.png`.
