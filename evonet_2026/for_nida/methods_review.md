# Suggested edits to the Methods (`methods_v2.tex`)

Every statement in the methods was checked against the original code
(`main_evonet_2026.py`, `modules_evonet_2026.py`), `code/stats.py` and
`code/validation.md`. Each suggestion below says where it goes, quotes the
sentence it changes, and gives the LaTeX to paste.

## Already correct

- **Mutation and fixation.** The waiting-time rate (2N+1) N_P / τ with
  1/τ = 0.001 is right. So are Eq. 1 with s = f_mutant − f_resident,
  P_fix = 1/N_P when neutral, and the uniform draw.
- **What is recorded per mutation.**
- **Replacement sources and redrawing.** The candidate sources are right, and a
  cyclic proposal redraws the edge.
- **Computing module, fitness and P(b|c).** The per-edge P(b|c) matches the code.
- **Averaging.** Per-edge values are pooled over residents, and stage values
  over that stage's residents.
- **Optimizations.** All five are described correctly.
- **Validation figures.** "44 test runs" and "about 1500-fold" are right for the
  rule-A runs in `validation.md` (total time ratio 1469).

## Suggested edits

### 1. Algorithm for simulating evolutionary dynamics: module length, α and N

L needs its minimum, and the tie rule that gives L = 11 at N = 100 and L = 21 at
N = 400 for α = 0.5. The α values and the N grid are not stated anywhere.

Replace
> We choose $L$ to be the odd integer nearest to $N^\alpha$ to allow for the NAND phenotype at the start of evolution.

with
```latex
We choose $L$ to be the odd integer nearest to $N^\alpha$ (rounding up when $N^\alpha$ is an even integer), and at least 3, to allow for the NAND phenotype at the start of evolution. We used $\alpha = 0.3, 0.5$ and $0.7$, and $N = 25, 50, 100, 200, 400, 800, 5000$ and $10000$; the resulting values of $L$ are listed in the data repository.
```

### 2. Same subsection: no exclusions for S7/S8

The S7/S8 simulations had no time limit, and every one reached the target.

After
> The exact percentages of excluded simulations for each network size are provided in Supplementary Table S1.

insert
```latex
The simulations for Figs. \ref{fig:figS7} and \ref{fig:figS8} were run without a time limit, and all of them reached the target, so none were excluded.
```

### 3. Algorithm for mutating a network: sampling rule

Because a cyclic proposal redraws the edge, edges are chosen in proportion to
their number of acyclic sources. P(c) = c/(2N+1) and the edge-averaged P(b|c)
are exact only for the keep-the-edge rule, so the methods need to say so. Our
control (`figs/figS_sampling_rule`) shows the exponents do not change.

After
> This process is repeated until an acyclic network is obtained.

insert
```latex
Rejected proposals are not counted as mutations and take no time.

Because a proposal that creates a cycle is discarded and a new edge is drawn, an edge is selected with probability proportional to the fraction of its candidate replacement sources that do not create a cycle. The quantities $P(c)$ and $P(b\mid c)$ defined below, which weight all edges equally, therefore describe the mutation process exactly only for the alternative rule in which the selected edge is kept and only its source is redrawn. In control simulations with that rule, the scaling exponent of the median number of mutations was unchanged (initial network of Fig. \ref{fig:fig3}A: 0.95--0.96 under both rules; initial network of Fig. \ref{fig:fig5}A: 0.06 and $-0.01$ to $0.03$), at both population sizes. For the initial network of Fig. \ref{fig:fig5}A the mean number of mutations, which is dominated by a few very long simulations, scaled differently under the two rules.
```
If the control figure goes into the SI, add "(Fig. S9)" to the last sentence.

### 4. Measuring the fraction of beneficial mutations: the final network is skipped

`calculate_fb` is not run on the final, fitness-1 network.

Replace
> We measure the fraction of beneficial mutations per computing edge for the initial network configuration and for each subsequent network that fixates during the simulation.

with
```latex
We measure the fraction of beneficial mutations per computing edge for the initial network configuration and for each subsequent network that fixates during the simulation, except the final network, which has reached the target.
```

### 5. Statistics: number of repeats

Replace
> we repeat the simulation about 500 times independently.

with
```latex
we repeat the simulation about 500 times independently (exactly 500 times for Figs. \ref{fig:figS7} and \ref{fig:figS8}).
```

### 6. Statistics, (ii) stage P(c): second-stage boundaries and missing second stages

Replace
> We similarly averaged $P(c)$ over all resident networks encountered between the first and second beneficial fixations (second stage).

with
```latex
We similarly averaged $P(c)$ over all resident networks from the network produced by the first beneficial fixation up to, but not including, the network produced by the second (second stage).
```

After
> This gives one averaged value of $P(c)$ per stage for each simulation.

insert
```latex
Simulations in which the first beneficial fixation already reached the target have no second stage and were excluded from the second-stage averages (at most 24 of 500 simulations at any network size).
```

### 7. Statistics, (iii): P(b|c) and P(c) average over different residents

Replace
> For (iii), we record $P(b\mid c)$ for each computing edge of each resident network during the simulation.

with
```latex
For (iii), we record $P(b\mid c)$ for each computing edge of each resident network during the simulation, except the final network, which has fitness 1 (Section \ref{sec:fb}); the whole-trajectory average of (ii) includes the final network.
```

### 8. Statistics, (iii) stage P(b|c): second-stage boundaries

Replace
> We similarly averaged the $P(b\mid c)$ values over all computing edges of all resident networks encountered between the first and second beneficial fixations (second stage).

with
```latex
We similarly averaged the $P(b\mid c)$ values over all computing edges of all resident networks from the network produced by the first beneficial fixation up to, but not including, the network produced by the second (second stage).
```

### 9. End of Statistics: SEM and how the exponents are fitted

Neither is described yet, and S7C/F and the new tables depend on both.

After
> ... (Figs. \ref{fig:figS7}E and \ref{fig:figS8}D).

insert
```latex
The standard error of the mean (SEM) is the sample standard deviation across simulations divided by the square root of the number of simulations contributing.

Scaling exponents were obtained by least-squares fits of the logarithm of the mean quantity against $\log N$. The predicted scaling exponent of the number of mutations is $\beta = -(a+b)$, where $a$ and $b$ are the fitted exponents of $P(c)$ and $P(b\mid c)$, computed from averages over all resident networks (Figs. \ref{fig:figS7}C and \ref{fig:figS8}B) or from stage-specific averages ($\beta_1$ and $\beta_2$; Figs. \ref{fig:figS7}F and \ref{fig:figS8}E). To assess the sensitivity of the exponents to the fitting range, all exponents were also fitted over two non-overlapping halves of the network sizes (Tables \ref{tab:exponents_np1e4} and \ref{tab:exponents_np10}).
```
(The table labels are those in `figs/scaling_tables.tex`.)

### 10. Computational optimizations: counting allowed sources and evaluating mutants

This describes two speed-ups added for N = 5000 and 10000. The output is
unchanged: the engine with and without them gave byte-identical files on 393
random cases (N up to 800) and on the heaviest N = 10000 simulations. The 44
validation runs against the original code have N ≤ 50, so if you want the
Methods to cover the large-N code paths, say that the optimized implementation
was additionally checked against its unoptimized version at N up to 10000.

After
> In computing $P(b\mid c)$, we account for the number of allowed alternative source nodes in each group.

insert
```latex
The number of allowed source nodes in each group is obtained by counting the truth tables of all nodes once per resident network and subtracting, for each target node $v$, the descendants of $v$, which are found by following edges forward from $v$ rather than by scanning the whole network. Moreover, rewiring an input of NAND gate $v$ can only change the values of $v$ and its descendants. If the new value of $v$ equals its current value, the mutant has the same fitness as the resident; otherwise only the descendants of $v$ in the computing module are re-evaluated.
```

### 11. Computational optimizations: what makes the outputs identical

The Python 3 adaptation lists candidates in a fixed order, because the original
takes them in NetworkX's internal order, which changes as edges are rewired. The
fast code also reproduces the original random-number streams. Both are needed
for the byte-identical claim.

Replace
> We validated the optimized implementation against a Python 3 adaptation of the original implementation. For identical simulation parameters and random seeds,

with
```latex
We validated the optimized implementation against a Python 3 adaptation of the original implementation, in which the edges and candidate source nodes are listed in a fixed order (which does not change any probability) and the random seed is set explicitly. The optimized implementation reproduces the random-number streams of the original (Python's \texttt{random} module for mutations and fixation, NumPy for waiting times), so for identical simulation parameters and random seeds,
```

## Note

`code/validation.md` lists 57 runs: the 44 rule-A runs plus 13 rule-B runs.
The manuscript's "44 test runs, about 1500-fold" refers to the rule-A runs
only, which is fine.
