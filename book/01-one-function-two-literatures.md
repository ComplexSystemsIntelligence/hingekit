# 1 One function, two literatures

> A hinge is two planes and the line along which one takes over from the other. This chapter introduces the function with a small example, shows that it is the rectified linear unit under an older name, and explains why models…

Source: https://complexsystemsintelligence.github.io/hingekit/book/01-one-function-two-literatures.html

## Chapter 1
One function, two literatures

A hinge is two planes and the line along which one takes over from the other. This chapter introduces the function with a small example, shows that it is the rectified linear unit under an older name, and explains why models built from it are worth a toolbox of their own. It closes with a map of the book.

### 1.1 A bend in the data

Consider a process whose output falls slowly with an input up to a point and rises steeply beyond it. A straight line through the measurements is too high at one end and too low at the other. The simplest repair is to use two lines, one for each part of the range, and to let them meet. The model is then the larger of the two lines at every point,

| h(x)=max⁡(xeT𝜃1,xeT𝜃2),xe=[xT1]T, | (1.1) |
|---|---|

or the smaller of the two when the curve bends the other way. This is the hinge function of Breiman [[4]]. With several inputs the two lines become two hyperplanes, and the place where they meet, xeT(𝜃1−𝜃2)=0, is itself a hyperplane: the hinge. It divides the input space into two regions, and in each of them one linear model holds.

![Figure 1.1](https://complexsystemsintelligence.github.io/hingekit/book/main_web0x.svg)

Figure 1.1. A hinge with one input. The model is the larger of two lines; the dashed continuations are never used. The hinge is the point where the lines cross, and it separates the regions in which each line is the model.

Figure [1.1] shows everything there is to the function. It has two properties that the rest of the book exploits. The model is linear on either side of the hinge, so each side can be read like a linear regression: a coefficient is the change of the output per unit of an input, in the units of the data. And the model is continuous, because the hinge lies exactly where the two planes agree; nothing jumps when an operating point moves from one region to the other.

A hinge is therefore the smallest nonlinear model that is still made of linear models. With hingekit it is found and printed in three lines:

```
from hingekit import HingingHyperplaneTree
tree = HingingHyperplaneTree(max_depth=0, random_state=0).fit(X, y)
print(tree.describe(["x1", "x2"]))
```

```
node 0 [N=600, RMSE=0.051, rho=1.00]: y = max(h1, h2)
    h1 = -0.991*x1 +0.499*x2 +0.501
    h2 = +1.05*x1 +1*x2 -0.0272
```

The printed text is the whole model: two planes and the rule that picks between them.

### 1.2 The hinge and the rectified linear unit

The unit that neural networks are built from today, max ⁡(0,wTx+b), is a hinge whose second plane is zero [[5]]. The converse holds as well, since

| max⁡(a,b)=b+max⁡(0,a−b),min⁡(a,b)=b−max⁡(0,b−a). | (1.2) |
|---|---|

Every hinge is a plane plus a rectified linear unit, and a sum of hinges is a network with one hidden layer of such units and a linear connection from the inputs to the output. Networks of rectified linear units compute continuous piecewise-linear functions, and every such function can be computed by one [[6]]; the number of linear regions they can form grows quickly with their size [[7]]. Tao and co-authors review this family of models and its roots in hinging hyperplanes [[8]].

The two literatures ask different questions about the same function. Deep learning trains very many units by stochastic gradient descent and treats the result as a black box. The older literature of system identification uses few units, places each of them with care, and then works with what a small piecewise-linear model offers: local linear models that can be read and used. This book takes the second view, and borrows from the first where it helps. It keeps the older vocabulary because it puts the local linear models at the centre.

### 1.3 What a piecewise-linear model offers

A model made of a handful of linear pieces sits between a linear model and a black box, and it inherits something from each. From the black box it takes the ability to follow a bend, a saturation or an interaction. From the linear model it takes the following.

- It can be read. Inside a region the model is a list of coefficients with units.
- It can be told what is known. A statement such as “more heating never lowers the temperature” is a linear condition on the coefficients of each piece and can be imposed exactly while the model is identified (chapter [6]).
- It can be analysed exactly. The regions are polyhedra and can be listed. The largest value of the model on a box, or whether it ever decreases in an input, is then a matter of a few linear programmes, not of sampling (chapter [8]).
- It linearises itself. A controller needs a linear model at the current operating point. Here that model is read off, not computed by differentiation (chapter [10]).
- It fits into an optimisation problem. A piecewise-linear model is a set of mixed-integer linear constraints, so a solver can search over its inputs to proven optimality (chapter [12]).

None of these depends on how the hinges were found, and the package separates the two questions accordingly. Several estimators build models from hinges, in different arrangements and with different search methods; one set of tools then works on all of them, through a single method, local_models, that returns the linear model in force at any point.

### 1.4 The family at a glance

Hinges can be combined in a small number of ways, and each way has been proposed as a model class of its own. Figure [1.2] arranges them by how the hinges are put together. The toolbox implements all of them behind one interface.

![Figure 1.2](https://complexsystemsintelligence.github.io/hingekit/book/main_web1x.svg)

Figure 1.2. The model family of the book. Every box is a way of combining hinges, and every model in it is piecewise linear, so the tools for constraints, analysis, dynamics and deployment apply to all of them.

A tree nests hinges, so that each hinge works on a part of the data (chapter [3]). A sum adds hinges that each act everywhere, which is the one-hidden-layer network (chapter [4]). A maximum over more than two planes gives convex models, and signed sums of such maxima give every continuous piecewise-linear function. Minima of one-input hinges give models that select their inputs and decompose into curves and interactions, and a partition by a maximum of planes gives the PARC model; these are the subject of chapter [5].

### 1.5 Notation

Vectors are bold lower-case letters and matrices bold capitals. An input vector x has d components; the extended vector xe=[xT1]T carries a one for the intercept, so a plane is xeT𝜃 with d+1 parameters.

A model is identified from N samples (xk,yk). In the code, X is the N×d matrix of inputs and y the vector of outputs; a plane is stored as a row with the intercept last. Dynamic models use the output y(k) and the input u(k) at the sampling instant k. Fitted quantities carry a hat, as in ŷ, and the names of fitted attributes in the code end in an underscore, following scikit-learn.

### 1.6 The way through the book

The chapters follow a model through its life. Chapter [2] finds a single hinge in four ways. Chapter [3] grows hinges into a tree, chooses its size and prunes it. Chapter [4] adds hinges into sums, convex and difference-of-convex models, and models with several outputs. Chapter [5] presents the models that find their own structure: adaptive hinges, EHH networks, PARC and boosted trees. Chapter [6] builds prior knowledge into the local models, and chapter [7] turns to classification.

The second half is about the fitted model. Chapter [8] lists its regions, answers questions about it exactly, and ranks and merges its hinges. Chapter [9] reads it as a fuzzy rule base, which also yields a tree without jumps. Chapter [10] uses hinge models for dynamic systems, with general and with structured models, and runs a predictive controller on them. Chapter [11] attaches intervals to the predictions and watches the error. Chapter [12] covers what a model needs once it leaves the notebook, and chapter [13] compares the models on benchmark data and says where each of them fails. The appendices give an overview of the package, a one-line description of every public function, and the equations of the simulated processes.
