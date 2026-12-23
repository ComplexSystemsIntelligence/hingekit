> Affine model y ~ coef @ x + intercept of a regressor around the point x. Models with a local_models method (the hinge models and the sigmoid network of this package) and fitted linear models return their exact local model.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.control.local_linear_model.html

# hingekit.control.local_linear_model

hingekit.control.local_linear_model(*model*, *x*, ***, *step=0.0001*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/control.html#local_linear_model)

Affine model `y~coef@x+intercept` of a regressor around the point `x`.

Models with a `local_models` method (the hinge models and the sigmoid network of this package) and fitted linear models return their exact local model. For any other regressor with a `predict` method the gradient is estimated by central differences with relative step `step`.

`coef_` and `intercept_` are taken as the model only if they reproduce `predict`. A generalised linear model with a link function, such as a Poisson regressor, has both attributes but predicts something else; it is linearised by differences like any other model.

In the book

Explained in [Chapter 10, Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).
