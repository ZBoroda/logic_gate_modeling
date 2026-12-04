# Draft methods text

Suggestions for the Methods / SI. The simplest option is a short "Fast
implementation" subsection: the model is unchanged, so only the computation
needs describing. Numbers in brackets refer to this folder.

---

### 6.x Fast implementation

The simulations of Figs S7, S8 and S9 [sampling rule] use a compiled
implementation of the algorithm in Sections 6.1–6.y. It changes how the
computation is done, not what is computed, and for the same random seed it
writes output files byte-identical to those of the original implementation
(57 of 57 test runs [code/validation.md], covering every start, both
population sizes, four target functions and both sampling rules). The changes
are:

- **Representation.** Each network is stored as an integer array of each gate's
  two input sources plus the output's source, rather than as a graph object.
- **Evaluation.** Each node's truth table is a 4-bit integer, so one NAND
  operation evaluates all four input combinations at once. Only the computing
  module (the ancestors of the output) is evaluated. A mutation outside the
  computing module cannot change the output, so it is neutral without being
  evaluated, as in the original.
- **Cycle test.** A rewired edge from source s into gate v creates a cycle
  exactly when v is an ancestor of s. Only the ancestors of s are searched,
  instead of testing the whole network for cycles.
- **Fraction of beneficial mutations.** Replacement sources with the same truth
  table produce the same mutant fitness. Each computing edge is therefore
  evaluated once per distinct truth table (at most 16), and the result is
  weighted by the number of acyclic sources with that table.
- **No copying.** Mutations are made in place and reverted when lost.

The random-number streams of the original (Python's `random` for mutations and
fixation, NumPy for waiting times) are reproduced exactly, which is what makes
the outputs identical. The implementation is about 2000 times faster than the
original, which brings 500 simulations per network size up to N = 1000 within
minutes on a laptop.

### S-text: intermediate starting networks

The intermediate starting networks (Fig. S7A) have a computing module that is a
chain of L gates. Gate 1 reads both inputs, gate i reads gate i − 1 on both
edges, and the output reads gate L. The other N − L gates read both inputs and
are not computing. L is the odd integer nearest to N^α, at least 3; it is odd
so that the starting network computes NAND, which has fitness 0 for AND. L = 1
gives the network of Fig. 3A and L = N that of Fig. 5A.

For each simulation, P(c) (computing edges / (2N + 1)) and P(b | c) (the
fraction of a computing edge's allowed rewirings that are beneficial, pooled
over computing edges) were averaged over two sets of resident networks:
- the **first interval**: residents before the first beneficial fixation (at
  N_P = 10⁴, almost always just the starting network);
- the **second interval**: residents from the first beneficial fixation up to,
  but not including, the second.

Points are means over simulations, with error bars showing the standard error
of the mean (sample standard deviation across simulations divided by the
square root of the number of simulations contributing). Simulations whose
first beneficial fixation already reached the target have no second interval
and do not contribute to it.

β_i is the scaling exponent of 1 / [P_i(c) P_i(b | c)]: minus the sum of the
fitted power-law exponents of P_i(c) and P_i(b | c). Exponents are
least-squares slopes of log(mean) against log N. Their error bars are standard
deviations over 1000 bootstrap resamples of the simulations at each N. These cover sampling noise only.
Changing the fitted range of N (for example 100–800 instead of 25–800) moves
the exponents by up to about 0.09. In every case β_2 > β_1, so the larger
exponent is β_2, the exponent of the second interval.

### S-text: sampling-rule control

In our model, a mutation picks an edge and a new source uniformly. If the
result has a cycle, both are drawn again (rule A). This weights edges with few
cycle-creating sources slightly more than our measurement of P(b | c) does,
which weights computing edges equally. As a control we used rule B: the edge
is kept and only the source is redrawn. Under rule B every edge is chosen with
probability exactly 1 / (2N + 1), because an input edge can always take either
network input, and an edge into the output can never close a cycle. The
exponent of the median number of mutation attempts is the same under both
rules:
- parallel start: 0.95–0.96 under both rules;
- chain start: 0.06 under rule A and −0.01 to 0.03 under rule B.

These hold at N_P = 10 and at 10⁴ (Fig. S9). For the chain start, rule B
raises the median by a constant factor (1.1–2.1×). Its mean is dominated by
rare very long runs, which is why we compare medians.
