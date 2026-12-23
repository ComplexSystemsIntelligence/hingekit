# Preface

> Many relations in engineering data are nonlinear in a simple way. A gain changes with the operating point, a valve saturates, an efficiency curve has a bend. A linear model misses the bend.

Source: https://complexsystemsintelligence.github.io/hingekit/book/preface.html

## Preface



Many relations in engineering data are nonlinear in a simple way. A gain changes with the operating point, a valve saturates, an efficiency curve has a bend. A linear model misses the bend. A black-box model captures it, but cannot be read, cannot be checked against what is known about the process, and cannot be handed to a controller that expects a linear model. This book is about the models in between: models made of linear pieces, joined along hinges.

The hinge function, the maximum of two hyperplanes, was proposed for regression by Leo Breiman in 1993. Twenty years later the same function, under the name of the rectified linear unit, became the standard building block of deep neural networks. The two literatures developed largely apart. System identification asked how a small number of hinges can be found reliably and how the resulting local linear models can be used for control; machine learning asked how millions of them can be trained and what functions they represent. Our own work belongs to the first tradition: the identification of a hinge by fuzzy clustering under constraints, trees of hinges, and their use in model predictive control [[1], [2]].

The book and the accompanying Python package hingekit bring the strands together around one question: what can be done with a model because it is piecewise linear? The answer runs through the chapters. Such a model can be identified in several ways that complement each other, and it can be built as a tree, a sum, a network of one-input hinges or a partition; it can be given prior knowledge as exact constraints on its local models; its regions can be listed, so that questions about it have exact answers; it can be read as a rule base; it yields a linear model at every operating point of a dynamic process; its regions give its predictions honest intervals; and it can be written as the constraints of an optimisation problem. The techniques that we once developed for making sigmoid networks and support vector models readable reappear here applied to hinges, where they turn out to be simpler.

The book is written for engineers, researchers and students who build models from data and have to answer for them. It assumes linear regression and the basics of Python. Every estimator follows the conventions of scikit-learn [[3]], and every figure and every quoted number is computed with the package by a script that is part of its source.

The research summarised here was supported by the National Research, Development and Innovation Office of Hungary (NKFIH) through the ADVANCED_26 – 157695 project.

Veszprém, December 2026 Tamás Kenesei, János Abonyi
