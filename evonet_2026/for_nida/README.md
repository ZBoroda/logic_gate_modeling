# Intermediate starts (Figs S7, S8) and the sampling-rule control: code and data

Everything behind Figs S7 and S8, the sampling-rule control figure, and the
fast simulator, in one folder. Follows `how_to_do_intermediate.docx`.

| folder | contents |
|---|---|
| `figs/` | `figS7`, `figS8`, `figS_sampling_rule` as `.png` (600 dpi) and `.pdf` (vector); `exponents.md`, every exponent in the figures |
| `stats/` | `summary_<experiment>.csv`, one row per network size in the style of `summary_NL_10_AND.csv` plus the new columns; `runs_<experiment>.csv`, the same quantities per simulation |
| `code/` | the simulator, the reference, the validation, the runner, the statistics and the figures (below) |
| `METHODS.md` | draft text for the methods: the fast implementation, the intermediate starts, the interval statistics and SEM, the sampling-rule control |
| `manifest.csv` | what each raw file is: experiment, Np, start, module length L, sampling rule, seeds |
| `raw_sha256.txt` | a SHA-256 checksum of every raw file |
| `raw/` | not in git (60,000 files, 5.3 GB); see *Raw data* |

## Scripts, and what each produces

Run from `code/` (Python 3 with numpy, numba, networkx, matplotlib):

| script | purpose | produces |
|---|---|---|
| `reference/main_evonet_2026.py`, `reference/modules_evonet_2026.py` | Nida's code ported to Python 3, every change marked `# CHANGED:` (seed, start and sampling rule as arguments; candidate lists in a fixed order). The model is unchanged. | one raw file on stdout |
| `evonet_fast.py` | the fast simulator; same arguments, same output, byte for byte | one raw file on stdout |
| `validate.py` | runs both on 57 cases and compares the files | `code/validation.md` (57/57 identical, ~2000× faster) |
| `run_all.py` | every production run, all cores, resumable, files written atomically | `raw/` |
| `stats.py` | her statistics plus P(c), P(b\|c) with SEM | `stats/` |
| `figures.py` | the figures and the exponent table | `figs/` |
| `manifest.py` | the manifest and checksums | `manifest.csv`, `raw_sha256.txt` |

```
python evonet_fast.py 100 0001 10000 L11 7 A > run.txt   # NS LOGICF NP START SEED RULE
python validate.py
python run_all.py          # ~10 min on 10 cores
python stats.py            # ~30 s
python figures.py
```

START is `parallel`, `chain`, or `L<k>`: a chain module of k gates (gate 1
reads I1 and I2, gate i reads gate i-1 twice, O reads gate k) with the other
NS - k gates reading I1 and I2 (Fig. S7A). k = 1 is her parallel start, k = NS
her chain. RULE is `A` (the paper: a cyclic proposal is discarded and edge and
source are redrawn) or `B` (the edge is kept and only the source is redrawn).

## Experiments

All evolve AND (`0001`), 500 simulations per network size.

| experiment (folder in `raw/`, file in `stats/`) | Np | start | N | used in |
|---|---|---|---|---|
| `np1e4_a0.3`, `np1e4_a0.5`, `np1e4_a0.7` | 10⁴ | `L<k>`, k = odd integer nearest N^α | 25, 50, 100, 200, 400, 800 | Fig. S7 |
| `np10_a0.3`, `np10_a0.5`, `np10_a0.7` | 10 | as above | as above | Fig. S8 |
| `rule<A/B>_np<1e4/10>_parallel` | 10⁴, 10 | parallel | 5, 10, 20, 40, 60, 80, 100, 200, 400, 600, 800, 1000 | sampling-rule figure |
| `rule<A/B>_np<1e4/10>_chain` | 10⁴, 10 | chain | 5, 11, 21, 41, 81, 101, 201, 401, 501 | sampling-rule figure |

Module lengths k (L in Fig. S7A):

| α | N = 25 | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|---|
| 0.3 | 3 | 3 | 3 | 5 | 7 | 7 |
| 0.5 | 5 | 7 | 11 | 15 | 21 | 29 |
| 0.7 | 9 | 15 | 25 | 41 | 67 | 107 |

L is odd so that the start computes NAND (fitness 0 for AND); where N^α is an
even integer (α = 0.5, N = 100 and 400) it rounds up.

## Raw data

One file per simulation, `raw/<experiment>/o_<experiment>_N<NS>_<j>.txt`,
j = 0..499, in exactly the format of `main_evonet_2026.py`:

- **First line:** the parameters, plus T_str and fb_str for the start network:
  `('Network Size', NS, 'Pop size', Np, 'LogicF', '[0, 0, 0, 1]', 'f', f, 'T_str', ..., 'fb_str', ...)`.
- **One line per mutation attempt**, tab-separated: time, mutant fitness, B/D/N, F/U (fixed or
  not), computing edges of the mutant, C/NC. A fixed line adds fb and T for the new resident;
  the final fixation, which reaches fitness 1, does not.
- **Last two lines:** the final network and its computing module.

A raw file's first line gives N, Np and the target, but not the start, the module
length, the sampling rule or the seed: those are in `manifest.csv`, by
experiment and N. The files are not in git (5.3 GB). Each regenerates exactly from its name:
simulation j of experiment E at size NS has seed `seed(E, NS) + j`
(`run_all.py`), so `python run_all.py` rebuilds the whole set bit for bit, and
any single file is one `evonet_fast.py` call; `raw_sha256.txt` checks the
result. (Byte identity of the time column assumes the platform's `log`; the
trajectories themselves do not depend on it.) For the data-availability
statement, the folder can be deposited as an archive (Zenodo or Dryad).

## Statistics (`stats.py`)

The summary columns of `summary_NL_10_AND.csv` are computed as in
`generate_stats_init_condition_fig3a.py`: the same quality checks, the same
per-simulation quantities, means, percentiles, rounding and bootstrap. The one
change, as asked: the start network's computing edges and P(b|c) are read from the
first line of each file instead of the hard-coded parallel-start values.

New columns, for P(c) = computing edges / (2N + 1) and P(b|c) = fb:

| suffix | per simulation |
|---|---|
| `_all` | averaged over all residents (as in the main text) |
| `_r1` | first resident (the start network) |
| `_r2` | second resident (the network after the first fixation, of any kind) |
| `_i1` | first interval: residents before the first beneficial fixation |
| `_i2` | second interval: residents from the first beneficial fixation up to the second |

Each comes as `_mean`, `_sem` (sample SD across simulations / √(simulations
contributing)) and `_n` (simulations contributing). `mut_sem` is the SEM of the
number of mutation attempts.

**Which definition the figures use.** Figs S7D–F and S8 use the intervals (`i1`,
`i2`), as in the draft. At Np = 10⁴ the first fixation is nearly always
beneficial, so r1 ≈ i1 and r2 ≈ i2. At Np = 10 the first fixation is usually
neutral, and the two definitions differ. With the resident definition the two-stage
prediction is 0.75 / 0.52 / 0.31 for α = 0.3 / 0.5 / 0.7, against a measured
0.84 / 0.77 / 0.64. With the intervals it is 0.84 / 0.78 / 0.63. Both are in the
CSVs.

**Runs left out of a variant.** A simulation contributes to `_r2` and `_i2`
only if that resident exists and has an fb record. A run whose first fixation
already reaches fitness 1 has no second interval: at most 24 of 500 per N
(Np = 10⁴, α = 0.5, N = 25), falling to 0–1 at N = 800.

**Conventions kept from her script.** P(c) = computing edges / (2N + 1),
the fraction of edges that are computing; it ignores the redrawing of
cycle-creating proposals (see the sampling-rule control). The resident average of
computing edges includes the final, fitness-1 network, while fb, and hence P(b|c), is
recorded for every resident except that one.

## Results in brief (`figs/exponents.md`)

| Np | α | measured β | whole-trajectory P(c)P(b\|c) | two-stage max(β₁, β₂) |
|---|---|---|---|---|
| 10⁴ | 0.3 / 0.5 / 0.7 | 0.90 / 0.86 / 0.64 | 0.85 / 0.66 / 0.39 | 0.93 / 0.93 / 0.73 |
| 10 | 0.3 / 0.5 / 0.7 | 0.84 / 0.77 / 0.64 | 0.80 / 0.72 / 0.53 | 0.84 / 0.78 / 0.63 |

**Caveats.**
- **β₂ is always the larger exponent,** so the two-stage prediction max(β₁, β₂) is
  β₂ in every case.
- **The bootstrap error bars cover sampling noise only.** Fitting over N = 100–800
  instead of 25–800 moves exponents by up to 0.09: β₂ goes from 0.93 to 0.85 at
  Np = 10⁴, α = 0.3 (table in `exponents.md`).
- **At Np = 10⁴, α = 0.5 and 0.7,** β₂ exceeds the measured exponent by about
  0.07–0.10 on either range. "Roughly reproduces" is the right wording.

**Sampling rule.** The exponent of the median is unchanged:

| start | rule A | rule B |
|---|---|---|
| parallel | 0.95–0.96 | 0.95–0.96 |
| chain | 0.06 | −0.01 to 0.03 |

The chain's median under rule B is 1.1–2.1× higher (1.5× on average) at every N,
so its scaling is the same. The mean differs only for the chain: rule B's mean is driven by
rare very long runs (exponent 0.40–0.47).

## To check with Nida

- **The exact N grid.** The draft subtitle says "N = 25–801"; we used 25…800.
- **The L values,** above. They reproduce the draft's P(c) for α = 0.3 and 0.5.
- **Interval definition.** That "first/second resident" in the instructions
  means the intervals the draft plots.
