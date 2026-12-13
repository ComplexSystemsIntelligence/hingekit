# Background and literature

## Where the methods come from

**Hinging hyperplanes.** Breiman (1993) proposed approximating a function by a sum of
hinge functions and gave the hinge-finding algorithm: assign every sample to the plane
that is active for it, refit each plane by least squares on its samples, repeat. Pucar
and Sjöberg (1995, 1998) gave the parameterisation with one parameter vector per hinge
that `AdditiveHingeRegressor` uses, showed that the hinge-finding algorithm is a Newton
method on the squared error, and proposed modifications that guarantee convergence to
a local minimum. Wang and Sun (2005) generalised the hinge so that every continuous
piecewise-linear function can be represented. Xu, Huang and Wang (2009) proposed
adaptive hinging hyperplanes, which are built by forward selection and backward
deletion of basis functions, and Wang, Huang and Yam (2010) introduced smooth hinges.
For small problems the model can be fitted to the global optimum by mixed-integer
programming (Roll, Bemporad and Ljung, 2004).

**Trees of hinges.** Breiman's paper already names the splits of a regression tree as a
second use of hinges. Ernst (1998) built hinging hyperplane trees for approximation and
identification, and Töpfer (2002) applied them to nonlinear processes. Nelles (2006)
built on these ideas for local model networks with oblique splits: in the hierarchical
local model tree every split is a smooth sigmoid, so the model has no jumps, and the
leaves are local linear models (Belz and Nelles, 2014).

**Identification by fuzzy clustering.** Hathaway and Bezdek (1993) introduced fuzzy
c-regression models, which estimate several regression models and a fuzzy partition of
the samples between them. Kenesei and Abonyi (2013) observed that with two clusters and
a constraint that makes the two planes cross inside the data, this identifies a hinge,
and applied the idea recursively to identify a hinging hyperplane tree. Kenesei's thesis
(2014) gives the derivation, with the constraints sorted into local, global and relative
ones, and the monograph (2015) adds the use of the tree in model predictive control. `HingingHyperplaneTree` implements this method, with least-squares steps on the
crisp partition after the clustering.

**Prior knowledge and control.** Abonyi and co-authors (2000) imposed knowledge about a
process, such as stability and bounds on its gains, on the local models of
Takagi-Sugeno fuzzy models by quadratic programming, and showed that a predictive
controller benefits from it; `hingekit.constraints` follows that approach. For neural
networks the same need was stated by Hartman (2000), who trained networks under gain
constraints, and by Turner and Guiver (2003), who bounded the derivatives through the
architecture. Predictive control scheduled on a hinging hyperplane model goes back to
Chikkula, Lee and Ogunnaike (1998).

**Rectified linear units.** Networks of rectified linear units (Nair and Hinton, 2010;
Glorot, Bordes and Bengio, 2011) compute continuous piecewise-linear functions; a
network with one hidden layer and a linear skip connection is a sum of hinges. Montúfar
and co-authors (2014) counted the linear regions such networks can form, and Arora and
co-authors (2018) showed that every continuous piecewise-linear function is computed by
a network of rectified linear units of bounded depth, building on the representation
of Wang and Sun (2005) for hinging hyperplanes. Sudjianto and co-authors (2020) turned
this around for interpretation: a trained network is unwrapped into its exact local
linear models, which are then examined and merged. Tao and co-authors (2022) review
piecewise-linear networks and their relation to hinging hyperplanes.

**Neural networks as fuzzy rules.** Benítez, Castro and Requena (1997) showed that a
network with one hidden layer of logistic units equals a fuzzy additive system when the
membership functions of a rule are joined by the interactive-or operator. Kenesei, Feil
and Abonyi (2009) used this to rank the neurons by orthogonal least squares (Chen,
Billings and Luo, 1989), to remove the unimportant ones, and to compare neurons through
the similarity of their membership functions (Setnes and co-authors, 1998).
`NeuralRuleBase` implements these analyses.

**Support vector regression as a fuzzy model.** A support vector regressor with a
Gaussian kernel is a zero-order Takagi-Sugeno fuzzy model with one rule per support
vector. Kenesei and Abonyi (2007, 2012) reduce it with the reduced set method (Schölkopf
and co-authors, 1999), by merging similar fuzzy sets (Jin, 2000) and by selecting rules
with orthogonal least squares. `InterpretableSVR` implements the three steps.

**Trees with linear models.** Model trees (Quinlan, 1992) put linear models in the
leaves of a tree with axis-parallel splits, and multivariate adaptive regression
splines (Friedman, 1991) build a model from products of one-dimensional hinges. More
recently the hinge-shaped split has been studied as an optimisation problem in its own
right (Li, Lin and Xu, 2026). Piecewise-affine regression over a polyhedral partition,
with applications to hybrid model predictive control, is treated by Bemporad (2023).

## Related software

| Package | What it offers | How hingekit differs |
|---|---|---|
| [linear-tree](https://www.github.com/cerlymarco/linear-tree) | Model trees with any scikit-learn linear model in the leaves | Splits here are oblique and come from the hinge itself; local models can be constrained |
| [m5py](https://smarie.github.io/python-m5p) | M5 model trees | As above |
| [PyPARC](https://pypi.org/project/pyparc) | Piecewise-affine regression and classification over a polyhedral partition | A tree of hinges with a readable hierarchy, and constraints on the local models |
| [PiML](https://selfexplainml.github.io/PiML-Toolbox/_build/html/guides/models/reludnn.html) | Deep ReLU networks unwrapped into local linear models, with diagnostics | Small models identified directly, not extracted from a large network |
| [SysIdentPy](https://pypi.org/project/sysidentpy) | NARMAX identification, with scikit-learn-style estimators as the nonlinear part | hingekit's estimators can be used there; the NARX helpers here are minimal |
| [do-mpc](https://www.github.com/do-mpc) | Nonlinear and robust model predictive control | The controller here is a small reference implementation for piecewise-linear models |
| [fuzzyclust](https://complexsystemsintelligence.github.io/fuzzyclust/) | Fuzzy clustering and the models built on it | hingekit concentrates on hinge models, constraints and their use in control |
| [Hinge-Regression-Tree](https://github.com/Hongyi-Li-sz/Hinge-Regression-Tree) | Oblique regression tree with hinge-shaped splits, fitted by a damped Newton method | Identification by fuzzy clustering; constraints, dynamic models and control |
| [LMN-Tool](https://www.mb.uni-siegen.de/mrt/lmn-tool) (MATLAB) | Local model networks: trees with axis-orthogonal splits and with oblique sigmoid splits | Python; crisp hinge splits that can be read as rules; constraints on the local models |

The list was compiled in November 2026.

## References

- J. Abonyi, R. Babuška, H. B. Verbruggen, F. Szeifert, "Incorporating prior knowledge in
  fuzzy model identification", *International Journal of Systems Science* 31(5),
  657-667, 2000.
- R. Arora, A. Basu, P. Mianjy, A. Mukherjee, "Understanding deep neural networks with
  rectified linear units", *International Conference on Learning Representations*, 2018.
- J. Belz, O. Nelles, "Input selection using local model network trees", *19th IFAC
  World Congress*, 4128-4133, 2014.
- J. M. Benítez, J. L. Castro, I. Requena, "Are artificial neural networks black
  boxes?", *IEEE Transactions on Neural Networks* 8(5), 1156-1164, 1997.
- A. Bemporad, "A piecewise linear regression and classification algorithm with
  application to learning and model predictive control of hybrid systems", *IEEE
  Transactions on Automatic Control* 68, 3194-3209, 2023.
- L. Breiman, "Hinging hyperplanes for regression, classification, and function
  approximation", *IEEE Transactions on Information Theory* 39(3), 999-1013, 1993.
- S. Chen, S. A. Billings, W. Luo, "Orthogonal least squares methods and their
  application to non-linear system identification", *International Journal of Control*
  50(5), 1873-1896, 1989.
- Y. Chikkula, J. H. Lee, B. A. Ogunnaike, "Dynamically scheduled MPC of nonlinear
  processes using hinging hyperplane models", *AIChE Journal* 44(12), 2658-2674, 1998.
- S. Ernst, "Hinging hyperplane trees for approximation and identification",
  *Proceedings of the 37th IEEE Conference on Decision and Control*, vol. 2,
  1266-1271, 1998.
- J. H. Friedman, "Multivariate adaptive regression splines", *The Annals of Statistics*
  19(1), 1-67, 1991.
- X. Glorot, A. Bordes, Y. Bengio, "Deep sparse rectifier neural networks",
  *International Conference on Artificial Intelligence and Statistics*, 2011.
- E. Hartman, "Training feedforward neural networks with gain constraints", *Neural
  Computation* 12(4), 811-829, 2000.
- R. J. Hathaway, J. C. Bezdek, "Switching regression models and fuzzy clustering",
  *IEEE Transactions on Fuzzy Systems* 1(3), 195-204, 1993.
- Y. Jin, "Fuzzy modeling of high-dimensional systems: complexity reduction and
  interpretability improvement", *IEEE Transactions on Fuzzy Systems* 8(2),
  212-221, 2000.
- T. Kenesei, B. Feil, J. Abonyi, "Visualization and complexity reduction of neural
  networks", in *Applications of Soft Computing*, Springer, 43-52, 2009.
- T. Kenesei, J. Abonyi, "Interpretable support vector machines in regression and
  classification - application in process engineering", *Hungarian Journal of
  Industrial Chemistry* 35, 101-108, 2007.
- T. Kenesei, J. Abonyi, "Interpretable support vector regression", *Artificial
  Intelligence Research* 1, 11-21, 2012.
- T. Kenesei, J. Abonyi, "Hinging hyperplane based regression tree identified by fuzzy
  clustering and its application", *Applied Soft Computing* 13(2), 782-792, 2013.
  [doi:10.1016/j.asoc.2012.09.027](https://doi.org/10.1016/j.asoc.2012.09.027)
- T. Kenesei, J. Abonyi, *Interpretability of Computational Intelligence-Based
  Regression Models*, SpringerBriefs in Computer Science, Springer, 2015.
  [doi:10.1007/978-3-319-21942-4](https://doi.org/10.1007/978-3-319-21942-4)
- T. Kenesei, *Computational Intelligence based regression techniques and their
  applications in process engineering*, PhD thesis, University of Pannonia, Veszprém,
  2014.
- H. Li, H. Lin, J. Xu, "Hinge regression tree: a Newton method for oblique regression
  tree splitting", arXiv:2602.05371, 2026.
- G. Montúfar, R. Pascanu, K. Cho, Y. Bengio, "On the number of linear regions of deep
  neural networks", *Advances in Neural Information Processing Systems* 27, 2014.
- V. Nair, G. E. Hinton, "Rectified linear units improve restricted Boltzmann
  machines", *International Conference on Machine Learning*, 2010.
- O. Nelles, "Axes-oblique partitioning strategies for local model networks", *IEEE
  International Symposium on Intelligent Control*, 2378-2383, 2006.
- P. Pucar, J. Sjöberg, "Parameterization and conditioning of hinging hyperplane
  models", Technical Report LiTH-ISY-R-1809, Linköping University, 1995.
- P. Pucar, J. Sjöberg, "On the hinge-finding algorithm for hinging hyperplanes", *IEEE
  Transactions on Information Theory* 44(3), 1310-1319, 1998.
- J. R. Quinlan, "Learning with continuous classes", *Proceedings of the 5th Australian
  Joint Conference on Artificial Intelligence*, 343-348, 1992.
- J. Roll, A. Bemporad, L. Ljung, "Identification of piecewise affine systems via
  mixed-integer programming", *Automatica* 40(1), 37-50, 2004.
- B. Schölkopf, S. Mika, C. J. C. Burges, P. Knirsch, K.-R. Müller, G. Rätsch,
  A. J. Smola, "Input space versus feature space in kernel-based methods", *IEEE
  Transactions on Neural Networks* 10(5), 1000-1017, 1999.
- M. Setnes, R. Babuška, U. Kaymak, H. R. van Nauta Lemke, "Similarity measures in
  fuzzy rule base simplification", *IEEE Transactions on Systems, Man, and Cybernetics,
  Part B* 28, 376-386, 1998.
- A. Sudjianto, W. Knauth, R. Singh, Z. Yang, A. Zhang, "Unwrapping the black box of
  deep ReLU networks: interpretability, diagnostics, and simplification",
  arXiv:2011.04041, 2020.
- Q. Tao, L. Li, X. Huang, X. Xi, S. Wang, J. A. K. Suykens, "Piecewise linear neural
  networks and deep learning", *Nature Reviews Methods Primers* 2, 42, 2022.
- S. Töpfer, "Approximation nichtlinearer Prozesse mit Hinging Hyperplane
  Baummodellen", *at - Automatisierungstechnik* 50(4), 147, 2002.
- P. Turner, J. Guiver, "The state space bounded derivative network superceding the
  application of neural networks in control", *European Control Conference*, 2003.
- S. Wang, X. Sun, "Generalization of hinging hyperplanes", *IEEE Transactions on
  Information Theory* 51(12), 4425-4431, 2005.
- S. Wang, X. Huang, Y. Yam, "A neural network of smooth hinge functions", *IEEE
  Transactions on Neural Networks* 21(9), 1381-1395, 2010.
- J. Xu, X. Huang, S. Wang, "Adaptive hinging hyperplanes and its applications in
  dynamic system identification", *Automatica* 45(10), 2325-2332, 2009.
