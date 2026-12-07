# Exponents behind Figs S7, S8 and the sampling-rule control

`python figures.py`. Exponent = least-squares slope of log(mean) against log N; predicted beta = -(P(c) exponent) - (P(b|c) exponent). Panels C and F show the "all sizes" column. Predicted values are computed before rounding, so they can differ by 0.01 from the sum of the rounded values. The same numbers are in `scaling_tables.xlsx` (layout of Nida's template) and `scaling_tables.tex` (Tables S2, S3).

## Np = 10000 (Fig. S7)

- All sizes: N = 25, 50, 100, 200, 400, 800, 5000, 10000
- First half: N = 25, 50, 100, 200
- Second half: N = 400, 800, 5000, 10000

| alpha | quantity | all sizes | first half | second half |
|---|---|---|---|---|
| 0.3 | Observed exponent | 0.92 | 0.87 | 0.93 |
| 0.3 | Whole trajectory: P(c) exponent | -0.76 | -0.83 | -0.77 |
| 0.3 | Whole trajectory: P(b|c) exponent | -0.10 | -0.06 | -0.12 |
| 0.3 | Whole trajectory: predicted exponent | 0.86 | 0.89 | 0.89 |
| 0.3 | First stage: P(c) exponent | -0.72 | -0.80 | -0.75 |
| 0.3 | First stage: P(b|c) exponent | -0.02 | -0.03 | -0.01 |
| 0.3 | First stage: predicted exponent | 0.74 | 0.82 | 0.76 |
| 0.3 | Second stage: P(c) exponent | -0.76 | -0.83 | -0.77 |
| 0.3 | Second stage: P(b|c) exponent | -0.18 | -0.15 | -0.19 |
| 0.3 | Second stage: predicted exponent | 0.94 | 0.98 | 0.96 |
| 0.5 | Observed exponent | 0.89 | 0.86 | 0.92 |
| 0.5 | Whole trajectory: P(c) exponent | -0.54 | -0.53 | -0.52 |
| 0.5 | Whole trajectory: P(b|c) exponent | -0.13 | -0.13 | -0.16 |
| 0.5 | Whole trajectory: predicted exponent | 0.67 | 0.66 | 0.68 |
| 0.5 | First stage: P(c) exponent | -0.51 | -0.48 | -0.52 |
| 0.5 | First stage: P(b|c) exponent | -0.01 | -0.03 | -0.01 |
| 0.5 | First stage: predicted exponent | 0.53 | 0.52 | 0.52 |
| 0.5 | Second stage: P(c) exponent | -0.53 | -0.52 | -0.53 |
| 0.5 | Second stage: P(b|c) exponent | -0.43 | -0.36 | -0.46 |
| 0.5 | Second stage: predicted exponent | 0.96 | 0.89 | 0.99 |
| 0.7 | Observed exponent | 0.65 | 0.63 | 0.65 |
| 0.7 | Whole trajectory: P(c) exponent | -0.30 | -0.30 | -0.30 |
| 0.7 | Whole trajectory: P(b|c) exponent | -0.07 | -0.11 | -0.05 |
| 0.7 | Whole trajectory: predicted exponent | 0.37 | 0.41 | 0.35 |
| 0.7 | First stage: P(c) exponent | -0.30 | -0.28 | -0.30 |
| 0.7 | First stage: P(b|c) exponent | -0.01 | -0.03 | -0.00 |
| 0.7 | First stage: predicted exponent | 0.31 | 0.31 | 0.31 |
| 0.7 | Second stage: P(c) exponent | -0.31 | -0.31 | -0.31 |
| 0.7 | Second stage: P(b|c) exponent | -0.38 | -0.43 | -0.34 |
| 0.7 | Second stage: predicted exponent | 0.69 | 0.74 | 0.65 |

## Np = 10 (Fig. S8)

- All sizes: N = 25, 50, 100, 200, 400, 800, 5000, 10000
- First half: N = 25, 50, 100, 200
- Second half: N = 400, 800, 5000, 10000

| alpha | quantity | all sizes | first half | second half |
|---|---|---|---|---|
| 0.3 | Observed exponent | 0.86 | 0.82 | 0.87 |
| 0.3 | Whole trajectory: P(c) exponent | -0.71 | -0.78 | -0.69 |
| 0.3 | Whole trajectory: P(b|c) exponent | -0.07 | -0.07 | -0.07 |
| 0.3 | Whole trajectory: predicted exponent | 0.78 | 0.86 | 0.77 |
| 0.3 | First stage: P(c) exponent | -0.72 | -0.80 | -0.75 |
| 0.3 | First stage: P(b|c) exponent | -0.03 | -0.03 | -0.03 |
| 0.3 | First stage: predicted exponent | 0.75 | 0.83 | 0.77 |
| 0.3 | Second stage: P(c) exponent | -0.76 | -0.83 | -0.78 |
| 0.3 | Second stage: P(b|c) exponent | -0.09 | -0.07 | -0.10 |
| 0.3 | Second stage: predicted exponent | 0.85 | 0.89 | 0.89 |
| 0.5 | Observed exponent | 0.79 | 0.71 | 0.79 |
| 0.5 | Whole trajectory: P(c) exponent | -0.54 | -0.51 | -0.55 |
| 0.5 | Whole trajectory: P(b|c) exponent | -0.19 | -0.18 | -0.20 |
| 0.5 | Whole trajectory: predicted exponent | 0.74 | 0.69 | 0.74 |
| 0.5 | First stage: P(c) exponent | -0.51 | -0.48 | -0.52 |
| 0.5 | First stage: P(b|c) exponent | -0.03 | -0.05 | -0.02 |
| 0.5 | First stage: predicted exponent | 0.55 | 0.53 | 0.54 |
| 0.5 | Second stage: P(c) exponent | -0.54 | -0.52 | -0.53 |
| 0.5 | Second stage: P(b|c) exponent | -0.24 | -0.20 | -0.23 |
| 0.5 | Second stage: predicted exponent | 0.77 | 0.72 | 0.76 |
| 0.7 | Observed exponent | 0.66 | 0.61 | 0.68 |
| 0.7 | Whole trajectory: P(c) exponent | -0.31 | -0.31 | -0.32 |
| 0.7 | Whole trajectory: P(b|c) exponent | -0.23 | -0.22 | -0.24 |
| 0.7 | Whole trajectory: predicted exponent | 0.54 | 0.53 | 0.56 |
| 0.7 | First stage: P(c) exponent | -0.30 | -0.28 | -0.30 |
| 0.7 | First stage: P(b|c) exponent | -0.03 | -0.05 | -0.01 |
| 0.7 | First stage: predicted exponent | 0.32 | 0.33 | 0.32 |
| 0.7 | Second stage: P(c) exponent | -0.31 | -0.31 | -0.31 |
| 0.7 | Second stage: P(b|c) exponent | -0.30 | -0.33 | -0.30 |
| 0.7 | Second stage: predicted exponent | 0.62 | 0.64 | 0.61 |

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
