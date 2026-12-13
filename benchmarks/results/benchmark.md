| Data set | Model | Train RMSE | Test RMSE | Std. dev. over folds | Size |
|---|---|---|---|---|---|
| Friedman | Hinge tree, depth 3 | 1.039 | 1.122 | 0.059 | 8 leaves |
| Friedman | Additive hinge model, 4 hinges | 1.134 | 1.168 | 0.057 | 4 hinges |
| Friedman | Additive hinge model, 8 hinges | 1.041 | 1.105 | 0.057 | 8 hinges |
| Friedman | CART, at least 10 samples per leaf | 1.649 | 2.387 | 0.067 | 205 to 214 leaves |
| Friedman | Linear regression | 2.621 | 2.629 | 0.137 |  |
| Friedman | Gradient boosting (black box) | 0.637 | 1.263 | 0.061 |  |
| Sinc surface | Hinge tree, depth 3 | 0.148 | 0.151 | 0.016 | 8 leaves |
| Sinc surface | Additive hinge model, 4 hinges | 0.181 | 0.182 | 0.009 | 4 hinges |
| Sinc surface | Additive hinge model, 8 hinges | 0.161 | 0.165 | 0.009 | 8 hinges |
| Sinc surface | CART, at least 10 samples per leaf | 0.055 | 0.072 | 0.003 | 205 to 212 leaves |
| Sinc surface | Linear regression | 0.201 | 0.200 | 0.021 |  |
| Sinc surface | Gradient boosting (black box) | 0.043 | 0.057 | 0.002 |  |
| Abalone | Hinge tree, depth 3 | 1.996 | 2.169 | 0.146 | 4 to 8 leaves |
| Abalone | Additive hinge model, 4 hinges | 2.046 | 2.109 | 0.108 | 4 hinges |
| Abalone | Additive hinge model, 8 hinges | 2.028 | 2.086 | 0.105 | 8 hinges |
| Abalone | CART, at least 10 samples per leaf | 1.787 | 2.429 | 0.064 | 287 to 296 leaves |
| Abalone | Linear regression | 2.215 | 2.239 | 0.138 |  |
| Abalone | Gradient boosting (black box) | 1.550 | 2.207 | 0.059 |  |
| kin8nm | Hinge tree, depth 3 | 0.108 | 0.111 | 0.004 | 8 leaves |
| kin8nm | Additive hinge model, 4 hinges | 0.121 | 0.123 | 0.004 | 4 hinges |
| kin8nm | Additive hinge model, 8 hinges | 0.105 | 0.108 | 0.004 | 8 hinges |
| kin8nm | CART, at least 10 samples per leaf | 0.127 | 0.188 | 0.006 | 570 to 589 leaves |
| kin8nm | Linear regression | 0.202 | 0.202 | 0.005 |  |
| kin8nm | Gradient boosting (black box) | 0.091 | 0.125 | 0.004 |  |
