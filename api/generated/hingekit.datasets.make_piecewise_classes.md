> Two-input classification data with a piecewise-linear class boundary. The score g(x) = max(x1 + x2, 0.5 - x1 + 0.5 x2) - 1 plus noise is cut into n_classes classes at its quantiles, so the boundaries between the classes are level…

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.datasets.make_piecewise_classes.html

# hingekit.datasets.make_piecewise_classes

hingekit.datasets.make_piecewise_classes(*n_samples=600*, ***, *n_classes=2*, *noise=0.15*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/datasets.html#make_piecewise_classes)

Two-input classification data with a piecewise-linear class boundary.

The score `g(x)=max(x1+x2,0.5-x1+0.5x2)-1` plus noise is cut into `n_classes` classes at its quantiles, so the boundaries between the classes are level lines of a hinge: bent lines that no single hyperplane follows.

In the book

Explained in [Chapter 7, Classification with hinges](https://complexsystemsintelligence.github.io/hingekit/book/07-classification-with-hinges.html). Worked examples with parameter studies: [A hinge classifier from the first fit to its local log-odds](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch07_classification.html#sphx-glr-auto-examples-book-ch07-classification-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use make_piecewise_classes

!

[Classification with hinges: a bent class boundary, and what the model says about it](https://complexsystemsintelligence.github.io/hingekit/auto_examples/07_classification.html)

Classification with hinges: a bent class boundary, and what the model says about it

!

[A hinge classifier from the first fit to its local log-odds](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch07_classification.html)

A hinge classifier from the first fit to its local log-odds
