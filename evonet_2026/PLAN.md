# evonet_2026: intermediate-α figures (S7/S8) and the code/data release

**Deliverables are in `for_nida/`** (code, stats, figs, README, methods_review); paths below are relative to it.

Source: Nida's email "info for figs." (2026-11-28). Her files are in `original/`. Her instructions are in
`original/how_to_do_intermediate.txt`, and the figure layout is in `original/draft_figS7_S8.pdf`.
Goal: submit before the holidays.

## Ground rules (from Nida)
- **Speed only.** The fast code may only make the computation cheaper. It must not change how the
  simulations run: the same mutation/selection/fixation process, the same sampling rule and the same
  output file format and style as `original/main_evonet_2026.py` + `original/modules_evonet_2026.py`.
  `modules_evonet_2026_fastfb_fastcycle.py` is her own optimisation of P(b|c) and the cycle check, and
  is a reference.
- **Same statistics.** The statistics code must not change how anything is computed (see
  `original/generate_stats_init_condition_fig3a.py`, and `original/summary_NL_10_AND.csv` as an example
  summary).
- **Figures:** high resolution, with axis names and styles matching the existing paper figures and the
  draft PDF.

## Steps
1. **Fast code:** `code/` holds the fast simulator. Validate it against her original:
   - identical outputs for the same seed where the RNG stream can be kept, otherwise statistically
     equal on small N;
   - a timing table.
2. **Runs:** Np = 10 and Np = 1e4; α = 0.3, 0.5, 0.7; N grid and trajectory count as in the draft
   (N = 25–801, 500 trajectories). The intermediate start has a computing module of L ≈ N^α (Fig. S7A).
   Keep every raw output file in `raw/`, since they may be submitted.
3. **Statistics:** `stats/` holds summary CSVs in her summary style, plus:
   - P(b|c) for the initial network, read from the **first line** of each raw file (averages over
     residents include the first one);
   - SEM for P(c) and P(b|c), for each of three variants: averaged over residents, the 1st resident and
     the 2nd resident. SEM = sample SD across simulations / sqrt(number of simulations contributing).
4. **Figures:** `figs/` holds S7 (Np = 1e4, panels A–F) and S8 (Np = 10, panels A–C), as in the draft.
5. **Methods:** ideas for how to describe the fast code (probably a short "fast implementation"
   subsection).
6. **Sampling-rule control:**
   - Rule A (current): pick an edge and a source; if that creates a cycle, redraw both.
   - Rule B: keep the edge and retry sources; redraw the edge only if every source creates a cycle.
   - Make a supplementary figure showing that the median scaling is robust. See
     `original/sampling_rule_comparison_np10.png`, which is Nida's Np = 10 parallel/chain version.
   - **Decision (Zach, 2026-12-03):** rerun both rules ourselves with the fast code (`--sampling-rule A|B`),
     with parallel and chain starts at Np = 10 and 1e4, so that the data and code are part of the release.
7. **Release:** one folder with all code and data, plus a README giving each script's purpose and which
   figure it produces.

## Compute
**Decision (Zach, 2026-12-03):** everything runs locally on the Mac, with the fastest validated code. The
runner uses every core, can be resumed, and writes raw files atomically.

## Related prior work in this repo
`paper_replication/` and `bottleneck_replication/` are an independent reimplementation, with
intermediate-α runs up to N = 1e6. Use them only for cross-checks; the deliverables follow Nida's code.
