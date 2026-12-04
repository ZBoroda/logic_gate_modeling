# Exponents behind Figs S7, S8 and the sampling-rule control

`python figures.py`. beta = -(least-squares slope of log mean against log N), N = 25-800; +- = SD over 1000 bootstrap resamples of the runs.

| Np | alpha | measured | whole-trajectory | beta_1 (first interval) | beta_2 (second interval) | two-stage max |
|---|---|---|---|---|---|---|
| 1e4 | 0.3 | 0.90 ± 0.01 | 0.85 ± 0.00 | 0.75 ± 0.00 | 0.93 ± 0.01 | 0.93 ± 0.01 |
| 1e4 | 0.5 | 0.86 ± 0.02 | 0.66 ± 0.00 | 0.53 ± 0.00 | 0.93 ± 0.01 | 0.93 ± 0.01 |
| 1e4 | 0.7 | 0.64 ± 0.02 | 0.39 ± 0.00 | 0.31 ± 0.00 | 0.73 ± 0.02 | 0.73 ± 0.02 |
| 10 | 0.3 | 0.84 ± 0.02 | 0.80 ± 0.01 | 0.76 ± 0.00 | 0.84 ± 0.01 | 0.84 ± 0.01 |
| 10 | 0.5 | 0.77 ± 0.02 | 0.72 ± 0.01 | 0.55 ± 0.00 | 0.78 ± 0.01 | 0.78 ± 0.01 |
| 10 | 0.7 | 0.64 ± 0.02 | 0.53 ± 0.01 | 0.33 ± 0.00 | 0.63 ± 0.01 | 0.63 ± 0.01 |

beta_1 always has bootstrap SD 0 at Np = 1e4: the first interval is then the start network, the same in every run. In every case beta_2 > beta_1, so max(beta_1, beta_2) = beta_2.

**Sensitivity to the fitted N range.** The bootstrap SD covers sampling noise only. Fitting over N = 100-800 instead of 25-800 moves the exponents by more:

| Np | alpha | measured | whole-trajectory | beta_1 | beta_2 |
|---|---|---|---|---|---|
| 1e4 | 0.3 | 0.92 | 0.78 | 0.66 | 0.85 |
| 1e4 | 0.5 | 0.87 | 0.68 | 0.56 | 0.96 |
| 1e4 | 0.7 | 0.63 | 0.37 | 0.31 | 0.73 |
| 10 | 0.3 | 0.83 | 0.73 | 0.67 | 0.78 |
| 10 | 0.5 | 0.81 | 0.74 | 0.58 | 0.81 |
| 10 | 0.7 | 0.69 | 0.54 | 0.34 | 0.63 |

## Sampling-rule control: exponent of the median (and of the mean)

The figure uses medians. The rule B chain means are dominated by a few very long runs (at Np = 1e4 the top 5 of 500 runs make up most of the mean at N >= 41), so their exponents describe the tail, not typical runs.

| Np | start | rule | median | mean |
|---|---|---|---|---|
| 10^4 | parallel | A | 0.95 | 0.96 |
| 10^4 | parallel | B | 0.96 | 0.96 |
| 10^4 | chain | A | 0.06 | 0.06 |
| 10^4 | chain | B | -0.01 | 0.40 |
| 10 | parallel | A | 0.96 | 0.93 |
| 10 | parallel | B | 0.95 | 0.94 |
| 10 | chain | A | 0.06 | 0.23 |
| 10 | chain | B | 0.03 | 0.47 |
