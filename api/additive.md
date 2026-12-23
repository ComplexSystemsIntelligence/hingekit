> The additive hinging hyperplane model: one plane plus a sum of hinges. Breiman (1993) approximates a function by a sum of hinge functions.

Source: https://complexsystemsintelligence.github.io/hingekit/api/additive.html

# Sums of hinges

The additive hinging hyperplane model: one plane plus a sum of hinges.

Breiman (1993) approximates a function by a sum of hinge functions. In the parameterisation of Pucar and Sjöberg (1995) every hinge contributes one half-plane on top of a common linear part,

f(x) = x_e’ theta_0 + sum_k s_k max(0, s_k x_e’ w_k), s_k in {+1, -1},

so each hinge has a single parameter vector and the model is linear in the region where no hinge is active. Written this way the model is a neural network with one hidden layer of rectified linear units, output weights fixed to +1 or -1 and a linear skip connection. All parameters are estimated together by nonlinear least squares. Every hinge extends over the whole input space, whereas `HingingHyperplaneTree` confines each hinge to the region its parent assigned to it.

Breiman’s additive model, a one-hidden-layer ReLU network with a linear path.

## Classes

| [`AdditiveHingeRegressor`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.additive.AdditiveHingeRegressor.html#hingekit.additive.AdditiveHingeRegressor)([n_hinges, ...]) | Sum of hinge functions fitted by nonlinear least squares. |
|---|---|
