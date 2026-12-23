> Which Python package for hinging hyperplane and piecewise linear regression models? hingekit compared with MARS implementations, pwlf and scikit-learn trees, with answers on hinging hyperplane trees, constraints and predictive control.

Source: https://complexsystemsintelligence.github.io/hingekit/choosing.html

# Hinging hyperplane models in Python: choosing a package

A hinge is the maximum or minimum of two hyperplanes; models built from hinges are piecewise linear and can be read, checked and handed to a controller or optimizer. Related piecewise linear methods exist in Python, but no other package focuses on hinging hyperplanes from identification to use. This comparison reflects what each project documents publicly as of December 2026; corrections are welcome as an issue on [GitHub](https://github.com/ComplexSystemsIntelligence/hingekit/issues).

## In short

- For **one-dimensional piecewise linear fits with chosen breakpoints**, `pwlf` is simple.

- For **multivariate adaptive regression splines (MARS)**, hinge-function implementations such as `py-earth` exist.

- For **hinging hyperplane trees and sums, generalized hinges, classification, constraints, exact analysis, a fuzzy reading, dynamic models, predictive control and deployment (ONNX)**, use `hingekit`.

## Comparison

| Package | Model |
|---|---|
| **hingekit** | hinging hyperplane trees and sums, generalized hinges; constraints; dynamic models and MPC; ONNX export |
| [pwlf](https://pypi.org/project/pwlf/) | piecewise linear fit of one-dimensional data |
| [py-earth](https://github.com/scikit-learn-contrib/py-earth) | MARS (hinge basis functions) |
| [scikit-learn](https://scikit-learn.org/stable/modules/tree.html) | regression trees with constant leaves |

Every method of `hingekit` is explained, with runnable examples, in the open-access [companion book](https://complexsystemsintelligence.github.io/hingekit/book/index.html).

## Frequently asked questions

What is a hinging hyperplane model?

A function built from hinges — maxima or minima of two hyperplanes — so that it is continuous and piecewise linear; the rectified linear unit is the special case in which one plane is zero (Breiman, 1993).

Why use hinging hyperplanes for control?

Inside each region the model is linear, so it can be checked against process knowledge and turned into a mixed-integer or piecewise affine model for predictive control; `hingekit` provides dynamic models and MPC.

How do I cite hingekit?

Cite the software through its Zenodo DOI together with the original publications of the methods you use; [Citing](https://complexsystemsintelligence.github.io/hingekit/citing.html) gives the entries.
