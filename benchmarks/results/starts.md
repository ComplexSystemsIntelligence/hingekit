| Data set | Hinges | 1 random | 5 random | 1 tree | 1 tree + 4 random | Time, 5 random | Time, 1 tree |
|---|---|---|---|---|---|---|---|
| Friedman | 4 | 1.530 (0.348) | 1.191 (0.050) | 1.175 (0.039) | **1.163** (0.036) | 1.8 | 1.1 |
| Friedman | 8 | 1.141 (0.047) | 1.108 (0.035) | 1.130 (0.039) | **1.098** (0.034) | 6.8 | 2.2 |
| Sinc surface | 4 | 0.196 (0.009) | 0.190 (0.008) | 0.184 (0.009) | **0.183** (0.009) | 1.2 | 0.9 |
| Sinc surface | 8 | 0.182 (0.016) | 0.163 (0.015) | **0.120** (0.020) | 0.120 (0.020) | 2.9 | 1.4 |
| Abalone | 4 | 2.140 (0.112) | 2.119 (0.110) | **2.113** (0.095) | 2.122 (0.102) | 2.7 | 1.3 |
| Abalone | 8 | 2.120 (0.104) | 2.111 (0.103) | **2.110** (0.102) | 2.110 (0.102) | 19.7 | 3.1 |
| kin8nm | 4 | 0.135 (0.008) | **0.127** (0.007) | 0.130 (0.006) | 0.128 (0.006) | 0.8 | 1.0 |
| kin8nm | 8 | 0.116 (0.006) | 0.112 (0.004) | 0.113 (0.004) | **0.111** (0.003) | 5.5 | 2.0 |

One tree start against one random start: lower test RMSE in 8 of the 8 rows.

One tree start against the best of five random starts: lower test RMSE in 5 of the 8 rows, between 26 % lower and 3 % higher, in 16 to 114 % of the time.

One tree start with four random starts: the lowest test RMSE of the four in 4 of the 8 rows.
