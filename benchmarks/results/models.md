Test RMSE, mean (standard deviation) over five folds

| Model | Friedman | Sine product | Sinc surface | Diabetes |
|---|---|---|---|---|
| Hinge tree, depth 3 (clustering) | 1.182 (0.045) | 0.326 (0.130) | 0.170 (0.025) | 58.964 (2.416) |
| Hinge tree, depth 3 (Newton) | 1.189 (0.039) | 0.222 (0.007) | 0.199 (0.016) | 65.289 (4.645) |
| Sum of 8 hinges | 1.124 (0.040) | 0.505 (0.154) | 0.133 (0.026) | 56.859 (4.352) |
| Difference of convex, 6 + 6 | 1.131 (0.057) | 0.915 (0.121) | 0.189 (0.022) | 59.978 (5.396) |
| Hinge tree, depth 4, pruned | 1.207 (0.042) | 0.187 (0.006) | 0.199 (0.016) | 56.691 (2.034) |
| Adaptive hinges | 1.086 (0.019) | 0.386 (0.042) | 0.197 (0.017) | 56.715 (2.826) |
| Adaptive hinges, Lasso | 1.041 (0.034) | 0.257 (0.041) | 0.197 (0.017) | 57.033 (1.984) |
| EHH network | 1.133 (0.028) | 0.137 (0.002) | 0.061 (0.002) | 57.991 (2.472) |
| PARC, 8 regions | 1.494 (0.072) | 0.412 (0.009) | 0.165 (0.022) | 65.296 (4.296) |
| Boosted hinge trees, 100 x depth 1 | 1.080 (0.036) | 0.184 (0.006) | 0.195 (0.017) | 58.418 (2.889) |
| CART, at least 10 per leaf | 2.497 (0.076) | 0.261 (0.007) | 0.083 (0.002) | 64.842 (3.439) |
| Linear regression | 2.589 (0.079) | 1.563 (0.034) | 0.199 (0.016) | 54.527 (2.094) |
| Gradient boosting (black box) | 1.417 (0.068) | 0.426 (0.022) | 0.099 (0.006) | 57.863 (3.744) |

Fitting time per fold in seconds

| Model | Friedman | Sine product | Sinc surface | Diabetes |
|---|---|---|---|---|
| Hinge tree, depth 3 (clustering) | 1.29 | 0.86 | 1.11 | 0.57 |
| Hinge tree, depth 3 (Newton) | 0.30 | 0.13 | 0.01 | 0.13 |
| Sum of 8 hinges | 2.08 | 1.34 | 0.98 | 1.37 |
| Difference of convex, 6 + 6 | 2.97 | 0.17 | 0.31 | 1.22 |
| Hinge tree, depth 4, pruned | 0.35 | 0.20 | 0.01 | 0.08 |
| Adaptive hinges | 0.24 | 0.06 | 0.00 | 0.05 |
| Adaptive hinges, Lasso | 0.49 | 0.04 | 0.01 | 0.08 |
| EHH network | 0.42 | 0.36 | 0.63 | 1.93 |
| PARC, 8 regions | 0.91 | 1.74 | 0.97 | 0.36 |
| Boosted hinge trees, 100 x depth 1 | 13.13 | 5.75 | 1.50 | 6.62 |
| CART, at least 10 per leaf | 0.01 | 0.00 | 0.00 | 0.00 |
| Linear regression | 0.00 | 0.00 | 0.00 | 0.00 |
| Gradient boosting (black box) | 0.29 | 0.08 | 0.08 | 0.06 |
