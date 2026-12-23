> Hinge models fitted to the global optimum by mixed-integer programming. Every other identification method of the package is a local search.

Source: https://complexsystemsintelligence.github.io/hingekit/api/globalfit.html

# Global identification

Hinge models fitted to the global optimum by mixed-integer programming.

Every other identification method of the package is a local search. For a small data set the best hinge model can be found with a certificate: Roll, Bemporad and Ljung (2004) wrote the fit of a sum of hinges as a mixed-integer programme, in which a binary variable per sample and hinge says on which side of the hinge the sample lies. With the sum of absolute errors as the criterion the programme is linear and the solver that ships with SciPy (HiGHS) handles it.

The number of binary variables is `n_samples*n_hinges`; a few dozen samples and one to three hinges are the practical range. The use of the result is as a reference: it shows how far the fast methods are from the optimum.

Mixed-integer programme with a proven optimum for small problems.

## Classes

| [`GlobalHingeFit`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.globalfit.GlobalHingeFit.html#hingekit.globalfit.GlobalHingeFit)(linear, hinges, signs, sae, ...) | Result of [`fit_hinges_global()`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.globalfit.fit_hinges_global.html#hingekit.globalfit.fit_hinges_global). |
|---|---|

## Functions

| [`fit_hinges_global`](https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.globalfit.fit_hinges_global.html#hingekit.globalfit.fit_hinges_global)(X, y, *[, signs, big_m, ...]) | Fit a plane plus a sum of hinges by minimising the sum of absolute errors. |
|---|---|
