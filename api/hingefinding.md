> The classical ways of finding one hinge. Breiman (1993) fits a hinge by alternation: assign every sample to the plane that is active for it, refit each plane by least squares on its samples, repeat.

Source: https://complexsystemsintelligence.github.io/hingekit/api/hingefinding.html

# Classical hinge finding

The classical ways of finding one hinge.

Breiman (1993) fits a hinge by alternation: assign every sample to the plane that is active for it, refit each plane by least squares on its samples, repeat. Pucar and Sjöberg (1998) showed that one such step is a full Newton step on the squared error, which explains both its speed and its failures: a full step can overshoot, cycle, or leave one plane without samples. A damped step with a line search removes the failures. The Hinge Regression Tree of Li, Lin and Xu (2026) uses the damped step inside an oblique regression tree.

Both variants are offered here next to the clustering-based identification of `hingekit.fit_hinge()`, which they share their result type with.

Breiman’s hinge-finding algorithm and its damped Newton form.

## Functions

| [`fit_hinge_classical`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.hingefinding.fit_hinge_classical.html#hingekit.hingefinding.fit_hinge_classical)(X, y, *[, method, ...]) | Find one hinge by the hinge-finding algorithm or its damped Newton form. |
|---|---|
