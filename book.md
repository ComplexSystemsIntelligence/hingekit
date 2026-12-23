> Hinging Hyperplanes in Python: The hingekit toolbox (Tamás Kenesei, János Abonyi) is the companion book of the package. It starts from one hinge and a small example, and follows a model through its life;

Source: https://complexsystemsintelligence.github.io/hingekit/book.html

# The book

[![Cover of Hinging Hyperplanes in Python](https://complexsystemsintelligence.github.io/hingekit/_images/book-cover.png)](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf)

*Hinging Hyperplanes in Python: The hingekit toolbox* (Tamás Kenesei, János Abonyi) is the companion book of the package. It starts from one hinge and a small example, and follows a model through its life; every figure and every quoted number is computed with the package by `book/build_figures.py`. The book is published under the CC BY 4.0 license: [read it online](https://complexsystemsintelligence.github.io/hingekit/book/index.html), or download the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf) or the [EPUB](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.epub) edition.

## Contents

Each chapter gives the idea on a small example, the algorithm, the functions with their parameters, and closes with a worked example that is run from the first line to the last. The worked examples are the pages of the [second part of the gallery](https://complexsystemsintelligence.github.io/hingekit/auto_examples/index.html): the book prints their code and output, and the gallery offers them as scripts and notebooks.

|  | Chapter | Worked example |
|---|---|---|
| 1 | [One function, two literatures](https://complexsystemsintelligence.github.io/hingekit/book/01-one-function-two-literatures.html): the hinge, the rectified linear unit, the model family |  |
| 2 | [Finding one hinge](https://complexsystemsintelligence.github.io/hingekit/book/02-finding-one-hinge.html): hinge finding, damped Newton, fuzzy clustering with a crossing constraint, the proven optimum | [Finding one hinge, step by step](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch02_one_hinge.html#sphx-glr-auto-examples-book-ch02-one-hinge-py) |
| 3 | [Hinge trees](https://complexsystemsintelligence.github.io/hingekit/book/03-hinge-trees.html): structure, growing, reading, pruning, information criteria | [Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html#sphx-glr-auto-examples-book-ch03-trees-py) |
| 4 | [Sums, maxima and shared hinges](https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html): sums of hinges, convex and difference-of-convex models, several outputs, the number of hinges | [A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html#sphx-glr-auto-examples-book-ch04-sums-py) |
| 5 | [Models that find their own structure](https://complexsystemsintelligence.github.io/hingekit/book/05-models-that-find-their-own.html): adaptive hinges, EHH networks, PARC, boosting | [Selecting inputs and interactions on Friedman’s function](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch05_structure.html#sphx-glr-auto-examples-book-ch05-structure-py) |
| 6 | [Telling the model what is known](https://complexsystemsintelligence.github.io/hingekit/book/06-telling-the-model-what-is.html): monotonicity, gain bounds, shared dynamics | [Prior knowledge as constraints, from a matrix to a safer model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch06_constraints.html#sphx-glr-auto-examples-book-ch06-constraints-py) |
| 7 | [Classification with hinges](https://complexsystemsintelligence.github.io/hingekit/book/07-classification-with-hinges.html): class scores, bent boundaries, reading a classifier | [A hinge classifier from the first fit to its local log-odds](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch07_classification.html#sphx-glr-auto-examples-book-ch07-classification-py) |
| 8 | [Reading and questioning a fitted model](https://complexsystemsintelligence.github.io/hingekit/book/08-reading-and-questioning-a-fitted.html): regions, exact answers, sensitivities, ranking and merging | [Questioning a fitted model: regions, exact answers and the hinges that matter](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch08_reading.html#sphx-glr-auto-examples-book-ch08-reading-py) |
| 9 | [The model as a fuzzy rule base](https://complexsystemsintelligence.github.io/hingekit/book/09-the-model-as-a-fuzzy.html): rules, one-input sets, similar gates, the tree without jumps | [From a hinge tree to a rule base and a tree without jumps](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch09_fuzzy.html#sphx-glr-auto-examples-book-ch09-fuzzy-py) |
| 10 | [Dynamic systems, local linear models and predictive control](https://complexsystemsintelligence.github.io/hingekit/book/10-dynamic-systems-local-linear-models.html): NARX models, local linear models, Hammerstein and Wiener models, fitting to the free run, predictive control | [A process model from the record to the controller](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch10_dynamics_control.html#sphx-glr-auto-examples-book-ch10-dynamics-control-py) |
| 11 | [How far to trust a prediction](https://complexsystemsintelligence.github.io/hingekit/book/11-how-far-to-trust-a.html): conformal intervals by region, confidence bands, error monitoring | [Intervals and error monitoring on a process model](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch11_trust.html#sphx-glr-auto-examples-book-ch11-trust-py) |
| 12 | [From a fitted model to a model in use](https://complexsystemsintelligence.github.io/hingekit/book/12-from-a-fitted-model-to.html): scikit-learn, JSON, model card, ONNX, mixed-integer export, drift monitoring, recursive updating | [A model in use: file, card, export, optimisation, monitoring and updating](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch12_use.html#sphx-glr-auto-examples-book-ch12-use-py) |
| 13 | [Benchmarks and honest limits](https://complexsystemsintelligence.github.io/hingekit/book/13-benchmarks-and-honest-limits.html): the protocol, accuracy and cost, where hinge models are the wrong tool |  |

Appendices: the package at a glance; every function at a glance, with the chapter that explains it; data sets and process simulators; and the parameter reference, which tabulates the call and the parameters of every public class and function.

## How the book, the gallery and the API reference are linked

- Every page of the [API reference](https://complexsystemsintelligence.github.io/hingekit/api/index.html) names the chapter that explains the class or function, lists the worked examples that use it, and shows the gallery examples in which it appears.

- Every page of the gallery links to its chapter, and every function called in its code links to the API reference.

- In the web edition of the book, the names of the package link to the API reference, and the worked example of each chapter links to its gallery page and its notebook.
