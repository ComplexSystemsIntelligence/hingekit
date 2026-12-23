# 10 Dynamic systems, local linear models and predictive control

> The original purpose of our hinge models was the identification of nonlinear processes.

Source: https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html

## Chapter 10
Dynamic systems, local linear models and predictive control

The original purpose of our hinge models was the identification of nonlinear processes. This chapter shows how a static hinge model becomes a dynamic one, why one-step-ahead accuracy says little and free-run simulation says a lot, and how the local linear models give gains, poles and time constants at every operating point. Two simulated processes serve as examples: a water heater and a pH neutralisation. The chapter then turns to models with a prescribed structure, Hammerstein and Wiener, and to fitting a model to its free run, and it closes with model predictive control, in which the local linear models are put to work.

### 10.1 From regression to dynamics

A dynamic model predicts the next output of a process from its recent past. In the NARX structure the regression vector collects past outputs and past inputs,

| ŷ(k)=f(y(k−1),…,y(k−ny),u(k−d),…,u(k−d−nu+1)), | (10.1) |
|---|---|

with the orders ny, nu and the delay d. Any regression model can take the place of f [[31]]. When f is a hinge model, each of its regions holds a linear difference equation, a local ARX model: the process is described by a small number of linear dynamic models and by the hinges that say where each one applies.

The class [NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html) wraps any estimator of the package, or of scikit-learn, and takes care of the bookkeeping of lags.

```
from hingekit.datasets import make_water_heater
train, test = make_water_heater(1000, random_state=0), make_water_heater(1000, random_state=1)
model = hk.[NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html)(hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(3, random_state=0),
                     n_y=2, n_u=2, delay=3, sample_time=2.0).fit(train.y, train.u)
model.predict(test.y, test.u)                    # one step ahead
model.simulate(test.y, test.u, clip=(0, 60))     # free run
```

The regressors are built by narx_regressors(y, u, n_y, n_u, delay), which returns the matrix with the columns y(k−1),…,y(k−ny),u(k−d),…,u(k−d−nu+1) and the target y(k); it can be used directly with any estimator. The orders and the delay are chosen by [select_orders](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.select_orders.html), which fits every combination of the candidates and ranks them by their free-run error on a validation record:

```
table = hk.[select_orders](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.select_orders.html)(lambda: hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(1, random_state=0),
                         train.y, train.u, valid.y, valid.u,
                         n_y=(1, 2, 3), n_u=(1, 2), delay=(2, 3, 4))
table[0]      # the best combination: orders, delay, one-step and free-run error
```

### 10.2 One step ahead and free run

The two prediction modes in the listing differ in what the model is given. One step ahead, it receives the measured past outputs at every step. In free run it receives only the input signal and its own past predictions, so its errors feed back and accumulate. A sampled process changes little between two samples, so almost any model predicts the next sample well; the free run exposes whether the model has learnt the dynamics. The function [free_run](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.free_run.html) performs the simulation for any prediction function, and free_run_rmse compares it with a record.

The water heater of the example is a tube heated electrically; the outlet temperature responds to the heating signal with a delay, and its gain depends strongly on the operating point: it is largest in the middle of the range and falls towards both ends [[24]]. Table [10.1] compares four models of the same orders.

Table 10.1. Water heater: one-step-ahead and free-run error on test data, in °C.

| Model | One step ahead | Free run |
|---|---|---|
| Linear ARX | 0.05 | 0.73 |
| Hinge tree, one hinge | 0.031 | 0.34 |
| Hinge tree, shared dynamics | 0.029 | 0.28 |
| Sum of 3 hinges | 0.02 | 0.11 |

One step ahead, all four models are accurate to a few hundredths of a degree, and the differences look unimportant. In free run the linear model is off by 0.73 °C, a single hinge halves the error, and three hinges bring it to 0.11 °C. The shared-dynamics constraint of section [6.4] improves the tree in free run: with fewer dynamic parameters to estimate, the local models are more consistent with each other. Figure [10.1] shows the simulations.

![Figure 10.1](https://complexsystemsintelligence.github.io/hingekit/book/figures/dynamics_free_run.png)

Figure 10.1. Free-run simulation of the water heater on test data. The models see only the heating signal of the lower panel. The linear model is wrong at both ends of the operating range, where the gain of the process is far below the single gain of the model.

### 10.3 Linearisation without differentiation

A nonlinear model is usually linearised by differentiating it at an operating point. A hinge model needs no differentiation: the local model at the operating point is the linearisation, and it is exact throughout the region. The method local_arx returns it together with the quantities an engineer reads from a linear model.

```
local = model.local_arx(y_past=[25.0, 25.0], u_past=[0.5, 0.5])
local["a"], local["b"], local["gain"], local["poles"], local["time_constants"]
```

At an outlet temperature of 25 °C and a heating signal of 0.5, the model with three hinges has a local gain of 36.3 °C per unit of signal, two real poles inside the unit circle, and a dominant time constant of 24.6 s.

The quantities follow from the coefficients of the local model, y(k)=∑ ⁡iaiy(k−i)+ ∑jbju(k−d−j+1)+c. The gain is ∑ ⁡jbj∕(1−∑iai), the poles are the roots of zn−a1zn−1−⋯−an, the local model is stable when all poles lie inside the unit circle, and a real pole p inside it corresponds to the time constant −Ts∕ln ⁡|p| with the sampling period Ts. The function arx_properties(a, b, sample_time) computes them for any coefficients.

Repeating the computation along the operating range gives the steady-state characteristic of the model. For a constant input, steady_state(u) iterates the model to its equilibrium, and static_curve does so for a grid of inputs and records the output and the local gain at each.

![Figure 10.2](https://complexsystemsintelligence.github.io/hingekit/book/figures/dynamics_static.png)

Figure 10.2. Steady-state behaviour of the heater model with three hinges compared with the simulated process. Left: outlet temperature against heating signal. Right: the gain, which for the model is constant within each region.

Figure [10.2] compares the result with the process. The model was identified from dynamic data only, and no steady-state experiment was made; its static curve nevertheless follows that of the process. Three hinges give three levels of gain, high in the middle of the range and low at both ends, which is a coarse but correct picture of the bell-shaped gain of the heater. A comparison of this kind is the most informative single check of a nonlinear dynamic model, because a wrong gain will not show in one-step-ahead errors and will dominate the behaviour of a controller.

### 10.4 A hard case: pH neutralisation

The second process is a continuous stirred tank in which acetic acid is neutralised by sodium hydroxide [[32]]. Its titration curve is steep near the equivalence point: the gain from flow rate to pH varies by more than an order of magnitude over the operating range, which makes the process a standard difficult benchmark.

Two things are known about it without any data. The pH rises with the flow rate of the base, and the process is a stable first-order lag. Both are linear conditions on a first-order local model: a positive input coefficient, and an output coefficient between zero and one.

```
known = constraints.[combine](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.combine.html)(constraints.[monotone](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.monotone.html)(2, 1),
                            constraints.[coefficient_bounds](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.coefficient_bounds.html)(2, 0, lower=0.0, upper=0.97))
est = hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(2, constraints=known, random_state=0)
model = hk.[NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html)(est, n_y=1, n_u=1, delay=1, sample_time=0.2).fit(train.y, train.u)
```

![Figure 10.3](https://complexsystemsintelligence.github.io/hingekit/book/figures/dynamics_ph.png)

Figure 10.3. Steady-state pH against the flow rate of the base: the process, a hinge tree of depth two, and the same tree identified with prior knowledge about monotonicity and stability.

In free run on test data the linear model has an error of 0.79 pH units, the unconstrained tree 0.46, and the tree with prior knowledge 0.28. Figure [10.3] shows where the improvement comes from. Away from the steep part, the excitation signal visits each operating point briefly, and the local models of the unconstrained tree are poorly determined; its static curve places the steep rise in two steps, one of them far from where the process has it. The constraints keep every local model physically meaningful, and the curve stays close to the process over the whole range. Both curves have small jumps, because the tree is not continuous across the boundaries of its inner nodes.

### 10.5 Hammerstein models

A NARX model on a hinge model is general: it can represent any dependence on the past. Many processes have a simpler structure, and a model that has the same structure needs fewer parameters and can be read more directly. In a Hammerstein system a static nonlinearity of the input is followed by linear dynamics,

| y(k)=∑i=1nyaiy(k−i)+∑j=1nubjf(u(k−d−j+1))+c,f(u)=w0u+∑m=1Mwmmax⁡(0,u−κm). | (10.2) |
|---|---|

The curve f is a sum of one-input hinges with knots κm. With the knots fixed, the model is linear in the products bjwm. These are estimated by ordinary least squares and separated into b and w by a rank-one decomposition, the over-parameterisation method of Bai [[33]]. All parameters, the knots included, are then refined by nonlinear least squares. The model is scaled so that the linear part has unit gain; the curve f is then the steady-state characteristic of the model, up to the offset.

```
ham = hk.[HammersteinModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html)(n_knots=4, n_y=1, n_u=1, delay=1).fit(y, u)
ham.a_, ham.b_, ham.knots_, ham.weights_
ham.nonlinearity(u_grid)       # the curve f
ham.static_curve(u_grid)       # steady-state output
ham.linear_properties()        # gain (one), poles, time constants of the linear part
ham.simulate(y_init, u);  ham.free_run_rmse(y_test, u_test)
```

On the system y(k+1)=0.9y(k)+0.1u(k)2 the model recovers the pole as 0.901 and reaches a free-run error of 0.023, against 0.6 for a linear model. The water heater is itself of Hammerstein type: the heating power is a static function of the signal, followed by linear heat transfer. A Hammerstein model with four knots and the orders of table [10.1] reaches a free-run error of 0.12 °C on the test record, close to the sum of three hinges, with fewer parameters and a curve that can be plotted (fig. [10.4]).

![Figure 10.4](https://complexsystemsintelligence.github.io/hingekit/book/figures/dynamics_structured.png)

Figure 10.4. Static curves recovered by structured models from dynamic data. Left: Hammerstein model of a system with a quadratic input curve. Middle: Wiener model of a system with a saturating output. Right: Hammerstein model of the water heater.

### 10.6 Wiener models

In a Wiener system the order is reversed: linear dynamics come first, and a static nonlinearity acts on their output, as when a linear process is seen through a saturating sensor,

| x(k)=∑i=1nyaix(k−i)+∑j=1nubju(k−d−j+1),y(k)=c+g(x(k)), | (10.3) |
|---|---|

with g again a sum of one-input hinges. The intermediate signal x is not measured, so the model cannot be written as a regression on measured values. It is fitted to the simulated output instead: starting from a linear model, all parameters are adjusted by nonlinear least squares so that the output of eq. ([10.3]) follows the record. The linear part is scaled to unit gain, so g is the steady-state curve.

```
wiener = hk.[WienerModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.WienerModel.html)(n_knots=4, n_y=1, n_u=1, delay=1).fit(y, u)
wiener.simulate(u_test);  wiener.static_curve(u_grid);  wiener.linear_properties()
```

For a first-order lag with the pole 0.8 followed by the saturation tanh ⁡(1.5x), the model finds the pole as 0.799 and a free-run error of 0.017, where a linear model has 0.145. The middle panel of fig. [10.4] shows the recovered curve.

### 10.7 Fitting a model to its free run

The models of the first sections are fitted to the one-step-ahead error, and judged by the free run. The two can be brought together. With the structure of a fitted model kept, its planes can be re-estimated to minimise the error of the free run itself,

| min⁡𝜃∑k(y(k)−ŷsim(k;𝜃))2, | (10.4) |
|---|---|

where ŷsim is produced by feeding the model its own past outputs. The problem is nonlinear, because every simulated value depends on the earlier ones, and it is solved by nonlinear least squares from the one-step solution, with a small penalty that keeps the parameters near their start. For a tree the splits of the inner nodes stay fixed and the planes of the leaves move; for a sum of hinges all planes move and the signs stay.

```
model = hk.[NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html)(hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(2, random_state=0),
                     n_y=2, n_u=2, delay=3).fit(train.y, train.u)
hk.[fit_simulation](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.fit_simulation.html)(model, train.y, train.u)     # changes the model in place
```

On the water heater the free-run error on test data falls from 0.34 to 0.27 °C for a tree with one hinge, and from 0.25 to 0.13 °C for a sum of two hinges. The gain is largest for small models, whose one-step fit leaves the most room. The method needs a record that is long enough: on a short record it fits the particular input sequence, and the improvement does not carry over to new data.

### 10.8 Predictive control with the local linear models

A model predictive controller needs a model that predicts well and that the optimiser can handle. A hinge model offers both, since it hands the controller a linear model at every sampling instant. The remaining sections of the chapter describe the controller of the package and compare, on the water heater, controllers that differ only in their internal model.

Model predictive control computes, at every sampling instant, the sequence of future inputs that brings the predicted output to its setpoint over a horizon, applies the first element, and repeats. With a linear model and a quadratic cost the optimisation is a quadratic programme with a unique solution. With a general nonlinear model it is a nonconvex problem that has to be solved in real time.

Hinge models allow a middle way that has been used since the first applications to process control [[1], [34]]. At each instant the controller asks the model for the local linear model at the current operating point, computes its step response, and solves the linear problem with it. At the next instant the operating point may lie in another region, and the controller receives another model. The nonlinearity of the process is handled by the schedule of local models, and each optimisation remains a small convex problem.

![Figure 10.5](https://complexsystemsintelligence.github.io/hingekit/book/main_web12x.svg)

Figure 10.5. The control loop. At every sampling instant the hinge model supplies the linear model that is valid at the current operating point, and the controller solves a linear predictive control problem with it.

Figure [10.5] shows the loop. The controller of the package minimises the squared deviation from the setpoint over a prediction horizon and the squared input moves over a control horizon, subject to bounds on the input. The mismatch between the model and the process is handled in the manner of internal model control: the difference between the measured and the predicted output is filtered and added to the predictions, which removes steady-state offset.

In formulas, with the step-response coefficients s1,s2,… of the current local model, the predicted outputs over the horizon Hp are y^=f+SΔu, where f is the free response (the future of the output if the input stayed constant), Δu holds the Hc future input moves, and S is the matrix of step-response coefficients. The controller minimises

| J=‖r−f−SΔu‖2+λ‖Δu‖2 | (10.5) |
|---|---|

subject to the bounds on the input and on its moves, where r is the future setpoint and λ the move penalty.

The quantities of eq. ([10.5]) follow from the local model in a few lines. For the local difference equation y(k)=∑ ⁡iaiy(k−i)+ ∑jbju(k−d−j) with dead time d, the step-response coefficients obey the recursion

| si=∑j=0i−dbj+∑m=1min⁡(ny,i−1)amsi−m,i=1,…,Hp, | (10.6) |
|---|---|

with bj=0 beyond the input order, so the first d−1 coefficients are zero and the sequence tends to the local gain ∑ ⁡jbj∕(1−∑iai). Column j of S is this sequence shifted down by j−1 rows, since a move made j−1 instants from now acts that much later. Without bounds the minimiser of eq. ([10.5]) is

| Δu=(STS+λI)−1ST(r−f), | (10.7) |
|---|---|

a ridge regression of the predicted control error on the step response. The formula shows the role of the three tuning parameters. The move penalty λ shrinks the moves as a ridge parameter shrinks coefficients; its effect depends on the size of the local gain, so a model with the right gain gives the same λ the same meaning over the whole operating range. The prediction horizon Hp has to reach beyond the dead time and well into the response, or S contains little but zeros. The control horizon Hc is the number of free moves; one or two are usual. With bounds on the input and on its moves the same cost is minimised by a small quadratic programme. The free response f is computed with the full hinge model, not with the local one, so only the effect of the future moves is linearised.

![Algorithm](https://complexsystemsintelligence.github.io/hingekit/book/main_web13x.svg)

```
controller = hk.[PredictiveController](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.PredictiveController.html)(model, n_y=2, n_u=2, delay=3, horizon=9,
                                     control_horizon=2, move_penalty=20.0, error_filter=0.95)
y, u = hk.[run_closed_loop](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.run_closed_loop.html)(controller, heater, setpoint, u_start=u_start, preview=True)
```

The helper functions are public as well: local_linear_model(model, x) returns the coefficients and the offset at one operating point, by local_models where the model has it and by finite differences otherwise, and arx_step_response(a, b, delay, horizon) the step response of a local model. A single control move is computed by controller.control(y_history, u_history, setpoint), which is what an application calls at every sampling instant; [run_closed_loop](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.run_closed_loop.html) wraps it around a simulated process. Any estimator can serve as model; for a plain linear regression the local model is the same everywhere, and the controller reduces to a classical linear one.

### 10.9 The heater under three controllers

The experiment moves the setpoint of the heater in steps across its operating range, between 16 and 34 °C. Three controllers with identical tuning differ only in the model: a linear ARX model, a hinge tree with one hinge, and the same tree with shared dynamics.

![Figure 10.6](https://complexsystemsintelligence.github.io/hingekit/book/figures/control_closed_loop.png)

Figure 10.6. Setpoint tracking on the water heater. The controller with the linear model overshoots at the highest setpoint and undershoots at the lowest; the controller with the hinge model behaves alike at all levels.

Table 10.2. Closed-loop performance on the heater: sum of squared control errors, sum of squared input moves, and the largest overshoot and undershoot at the extreme setpoints.

| Internal model | Error | Moves | Overshoot, °C | Undershoot, °C |
|---|---|---|---|---|
| Linear ARX | 700 | 0.83 | 0.71 | 0.78 |
| Hinge tree | 679 | 0.88 | 0.33 | 0.19 |
| Hinge tree, shared dynamics | 702 | 0.85 | 0.13 | 0.19 |

The integral measures in table [10.2] hardly distinguish the controllers: the squared error is dominated by the unavoidable delay after each setpoint step. The difference is in the shape of the responses (fig. [10.6]). The linear model has one gain for the whole range, while the gain of the process varies several-fold across it (fig. [10.2]). With this model the output overshoots the highest setpoint by 0.71 °C and dips 0.78 °C below the lowest. With the hinge tree with shared dynamics the overshoot is 0.13 °C and the undershoot 0.19 °C. One hinge, placed by the identification where the gain changes, gives the controller a model that is closer to the process at both ends of the range.

The comparison also shows why chapter [6] matters for control. The controller divides by the local gain. A model whose local gain is wrong in sign or magnitude in a rarely visited region produces a controller that fails when the process goes there, and the failure does not show in any prediction error computed beforehand.

### 10.10 Worked example: a process model from the record to the controller

[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/hingekit/blob/gh-pages/notebooks/auto_examples/book/ch10_dynamics_control.ipynb)[This example in the gallery, with its notebook and script: `ch10_dynamics_control.py`](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html)

The water heater of chapter [10] is taken through the whole chain: regressors, choice of the orders, one-step and free-run accuracy, local linear models, the static curve, a structured alternative, a refinement on the free run, and finally a predictive controller with its tuning parameters.

The example is the script examples/book/ch10_dynamics_control.py of the repository; the [example gallery of the documentation](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html) shows it with its outputs and offers it as a notebook.

#### 10.10.1 The record and the regressors

[make_water_heater](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_water_heater.html) returns an identification record: the heating signal u between zero and one, held for random intervals, and the outlet temperature y, sampled every two seconds. [narx_regressors](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.narx_regressors.html) turns the two series into a regression problem; with two past outputs, two past inputs and a delay of three samples a row is [y(k−1),y(k−2),u(k−3),u(k−4)] and the target is y(k).

```
import numpy as np
from sklearn.linear_model import LinearRegression

import hingekit as hk
from hingekit.datasets import make_water_heater
from hingekit.processes import WaterHeater

train, valid, test = (
    make_water_heater(1000, random_state=s) for s in (0, 2, 1)
)
Xr, target = hk.[narx_regressors](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.narx_regressors.html)(train.y, train.u, n_y=2, n_u=2, delay=3)
np.set_printoptions(precision=3, suppress=True)
print("record:", train.y.shape, " regressors:", Xr.shape)
print("first row:", Xr[0], " target:", round(target[0], 3))
```

```
record: (1000,)  regressors: (996, 4)
first row: [35.252 35.252  1.     1.   ]  target: 35.252
```

#### 10.10.2 Choosing the orders

[select_orders](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.select_orders.html) fits every combination of the candidate orders and delays on the training record and ranks them by the free-run error on a validation record. The table shows the four best and the two worst of the sixteen candidates. Second-order models with a delay of three or four samples lead. The process responds to its input after three samples, and models with a shorter delay are at the bottom of the list: their free run is unstable, because they have to explain a response from inputs that have not yet acted. The rest of the example uses two past outputs, two past inputs and the delay of three that the physics of the process gives.

```
table = hk.[select_orders](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.select_orders.html)(
    lambda: hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(
        1, method="newton", random_state=0
    ),
    train.y,
    train.u,
    valid.y,
    valid.u,
    n_y=(1, 2),
    n_u=(1, 2),
    delay=(1, 2, 3, 4),
)
print("rank  n_y  n_u  delay  free-run RMSE on the validation record")
for rank in (0, 1, 2, 3, len(table) - 2, len(table) - 1):
    row = table[rank]
    error = row["free_run_rmse"]
    shown = f"{error:13.3f}" if error < 1e3 else "     unstable"
    print(
        f"{rank + 1:4d}  {row[’n_y’]:3d}  {row[’n_u’]:3d}  {row[’delay’]:5d}  {shown}"
    )
```

```
rank  n_y  n_u  delay  free-run RMSE on the validation record
   1    2    2      4          0.389
   2    2    2      3          0.684
   3    2    1      3          0.826
   4    1    2      3          0.837
  15    2    2      1       unstable
  16    2    2      2       unstable
```

#### 10.10.3 Four models, two ways of judging them

[NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html) wraps any regressor. The table repeats the comparison of the chapter and adds the number of parameters. One step ahead all models look alike; in free run the hinge models are several times better than the linear one.

```
from hingekit import constraints, plotting

estimators = {
    "linear ARX": LinearRegression(),
    "hinge tree, 1 hinge": hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(1, random_state=0),
    "tree, shared dynamics": hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(
        1,
        equality_constraints=constraints.[shared_coefficients](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.shared_coefficients.html)(4, [0, 1]),
        random_state=0,
    ),
    "sum of 3 hinges": hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(3, random_state=0),
}
models, runs = {}, {}
print("model                  one-step RMSE  free-run RMSE")
for label, estimator in estimators.items():
    model = hk.[NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html)(
        estimator, n_y=2, n_u=2, delay=3, sample_time=2.0
    ).fit(train.y, train.u)
    models[label] = model
    runs[label] = model.simulate(test.y, test.u, clip=(0, 60))
    one_step = hk.[rmse](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.rmse.html)(
        test.y[model.lag :], model.predict(test.y, test.u)
    )
    print(
        f"{label:21s}  {one_step:13.3f}  {model.free_run_rmse(test.y, test.u, clip=(0, 60)):13.3f}"
    )
with plotting.[style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html)():
    plotting.[plot_simulation](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_simulation.html)(
        test.y,
        {k: runs[k] for k in ("linear ARX", "sum of 3 hinges")},
        test.u,
        window=slice(100, 500),
        y_label="outlet temperature, deg C",
        u_label="heating signal",
    )
```

```
model                  one-step RMSE  free-run RMSE
linear ARX                     0.050          0.732
hinge tree, 1 hinge            0.031          0.341
tree, shared dynamics          0.029          0.278
sum of 3 hinges                0.020          0.114
```

![Figure 10.7](https://complexsystemsintelligence.github.io/hingekit/book/figures/worked_ch10_1.png)

Figure 10.7. Free run of the linear model and of the sum of three hinges on the test record; the lower panel is the heating signal.

#### 10.10.4 Local linear models along the operating range

At an operating point the hinge model is a linear difference equation, and local_arx returns its coefficients with the gain, the poles and the time constants. The table evaluates the sum of three hinges at five steady states. The model has a low gain at both ends of the range and a high one in the middle; with three hinges it has three levels, a coarse picture of the true gain, which rises to a peak at the centre. The dominant time constant is the same everywhere: the nonlinearity of the heater is in its gain, as expected for a process whose heating power is a nonlinear function of the signal.

```
heater = WaterHeater()
model = models["sum of 3 hinges"]
print(
    "  u    steady y   gain   true gain   poles           time constant, s"
)
for u0 in (0.1, 0.3, 0.5, 0.7, 0.9):
    y0 = float(heater.static_output(u0))
    local = model.local_arx([y0, y0], [u0, u0])
    true_gain = float(
        np.gradient(
            heater.static_output(np.array([u0 - 0.01, u0, u0 + 0.01])),
            0.01,
        )[1]
    )
    print(
        f"{u0:4.1f}  {y0:8.1f}  {local[’gain’]:6.1f}  {true_gain:9.1f}   "
        f"{np.round(np.abs(local[’poles’]), 2)!s:14s}  {local[’time_constants’][0]:6.1f}"
    )
```

```
  u    steady y   gain   true gain   poles           time constant, s
 0.1      14.6     7.1        4.0   [0.92 0.51]       24.9
 0.3      17.6    36.3       27.1   [0.92 0.55]       24.6
 0.5      24.9    36.3       41.5   [0.92 0.55]       24.6
 0.7      32.2    36.3       27.1   [0.92 0.55]       24.6
 0.9      35.1     5.6        4.0   [0.92 0.58]       24.0
```

#### 10.10.5 A structured alternative and a refinement

The heater is a Hammerstein process, and [HammersteinModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html) has exactly that structure: one static curve and one linear model. [fit_simulation](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.fit_simulation.html) takes the opposite route and improves a general model by fitting its planes to the free run. Both bring a small model close to the accuracy of a larger one.

```
ham = hk.[HammersteinModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html)(
    4, n_y=2, n_u=2, delay=3, sample_time=2.0
).fit(train.y, train.u)
props = ham.linear_properties()
print(
    f"Hammerstein model: free-run RMSE {ham.free_run_rmse(test.y, test.u):.3f}, time constants "
    f"{np.round(props[’time_constants’], 1)} s, knots of the curve at u = {np.round(ham.knots_, 2)}"
)
small = hk.[NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html)(
    hk.[AdditiveHingeRegressor](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html)(2, random_state=0), n_y=2, n_u=2, delay=3
)
small.fit(train.y, train.u)
before = small.free_run_rmse(test.y, test.u, clip=(0, 60))
hk.[fit_simulation](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.fit_simulation.html)(small, train.y, train.u)
print(
    f"sum of 2 hinges: free-run RMSE {before:.3f} -> "
    f"{small.free_run_rmse(test.y, test.u, clip=(0, 60)):.3f} after fitting to the free run"
)
```

```
Hammerstein model: free-run RMSE 0.124, time constants [24.   3.7] s, knots of the curve at  ...
sum of 2 hinges: free-run RMSE 0.254 -> 0.133 after fitting to the free run
```

#### 10.10.6 The controller and its tuning

[PredictiveController](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.PredictiveController.html) takes the model and four tuning parameters: the prediction horizon, the control horizon, the penalty on the input moves and the constant of the filter that corrects the model with the measured error. The setpoint is moved in steps across the operating range. The table varies one parameter at a time around a base setting, for the linear model and for the hinge tree with shared dynamics, and reports the sum of squared errors, the sum of squared input moves and the largest overshoot.

A larger move penalty calms the input. A short prediction horizon makes the controller short-sighted: it moves the input more and tracks worse. In every setting the controller with the hinge model overshoots less than the one with the linear model, because its internal model has a gain that is closer to that of the process at the ends of the range. The squared error does not show this: it is dominated by the delay after each setpoint step, and with a small move penalty the hinge-based controller even pays for its livelier input with a larger error.

```
from scipy.optimize import brentq

setpoint = np.repeat(
    [25.0, 34.0, 25.0, 16.0, 25.0, 34.0], [20, 100, 100, 100, 100, 100]
)
u_start = brentq(
    lambda u: float(heater.static_output(u)) - setpoint[0], 0.0, 1.0
)
Xr, target = hk.[narx_regressors](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.narx_regressors.html)(train.y, train.u, n_y=2, n_u=2, delay=3)
internal = {
    "linear": LinearRegression().fit(Xr, target),
    "hinge": hk.[HingingHyperplaneTree](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hinge.HingingHyperplaneTree.html)(
        1,
        equality_constraints=constraints.[shared_coefficients](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.constraints.shared_coefficients.html)(4, [0, 1]),
        random_state=0,
    ).fit(Xr, target),
}


def closed_loop(model, **tuning):
    settings = {
        "horizon": 9,
        "control_horizon": 2,
        "move_penalty": 20.0,
        "error_filter": 0.95,
    }
    settings.update(tuning)
    controller = hk.[PredictiveController](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.PredictiveController.html)(
        model, n_y=2, n_u=2, delay=3, **settings
    )
    heater.reset(u_start)
    return hk.[run_closed_loop](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.run_closed_loop.html)(
        controller, heater, setpoint, u_start=u_start, preview=True
    )


loops = {}
print(
    "setting             model    squared error  squared moves  overshoot, deg C"
)
for label, tuning in (
    ("base", {}),
    ("move_penalty=5", {"move_penalty": 5.0}),
    ("move_penalty=80", {"move_penalty": 80.0}),
    ("horizon=5", {"horizon": 5}),
    ("control_horizon=1", {"control_horizon": 1}),
):
    for name, model in internal.items():
        out, u = closed_loop(model, **tuning)
        if label == "base":
            loops[name] = (out, u)
        print(
            f"{label:18s}  {name:7s}  {np.sum((setpoint - out) ** 2):13.0f}"
            f"  {np.sum(np.diff(u) ** 2):13.2f}  {out.max() - 34.0:13.2f}"
        )
with plotting.[style](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.style.html)():
    plotting.[plot_closed_loop](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.plotting.plot_closed_loop.html)(
        setpoint,
        {
            "linear internal model": loops["linear"],
            "hinge tree": loops["hinge"],
        },
        colors=[plotting.COLORS[1], plotting.COLORS[0]],
        y_label="outlet temperature, deg C",
        u_label="heating signal",
    )
```

```
setting             model    squared error  squared moves  overshoot, deg C
base                linear             700           0.83           0.71
base                hinge              702           0.85           0.13
move_penalty=5      linear             711           1.43           0.66
move_penalty=5      hinge              815           4.23           0.14
move_penalty=80     linear             708           0.68           0.74
move_penalty=80     hinge              675           0.58           0.35
horizon=5           linear            1238           3.10           0.65
horizon=5           hinge             1563           2.83           0.46
control_horizon=1   linear             701           1.20           0.73
control_horizon=1   hinge              656           1.07           0.11
```

![Figure 10.8](https://complexsystemsintelligence.github.io/hingekit/book/figures/worked_ch10_2.png)

Figure 10.8. Closed-loop responses with the base setting: linear internal model against the hinge tree with shared dynamics.

In a nutshell: Dynamic models

Wrap any estimator in [NARXModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.NARXModel.html); choose the orders with [select_orders](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.dynamics.select_orders.html); judge by the free run and by the static curve. Use [HammersteinModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.HammersteinModel.html) or [WienerModel](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.WienerModel.html) when the structure is known. Refine a small model with [fit_simulation](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.structured.fit_simulation.html) when it will be used for simulation or long-range prediction. Hand the model to [PredictiveController](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.PredictiveController.html), which reads its local linear model at every sampling instant.
