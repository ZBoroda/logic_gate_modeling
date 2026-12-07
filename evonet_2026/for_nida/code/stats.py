#!/usr/bin/env python
"""
Summary statistics from the raw files, one CSV per experiment, in the style
of Nida's generate_stats_init_condition_fig3a.py / summary_NL_10_AND.csv.

    python stats.py              # every experiment in raw/ -> stats/summary_<exp>.csv
    python stats.py np1e4_a0.5   # one experiment
Also writes stats/runs_<exp>.csv: the per-simulation quantities, one row per raw file
(empty cell = that simulation does not contribute to the variant).

Her statistics, computed her way (same quality filters, same per-simulation
quantities, same means / percentiles / rounding, same bootstrap for fb_std):
  * mutations = mutation lines in the file; time = time of the last one;
  * fix / Nfix = fixed / non-fixed mutations; nonfix_ben/del/neu = fraction of
    the non-fixed ones that were beneficial / deleterious / neutral;
  * c_edges = computing edges averaged over the resident networks of the run
    (the start network and every fixed mutant, the final one included);
  * fb = fraction of beneficial mutations, pooled over the computing edges of
    every resident with an fb record (all but the final one).
Two changes, both from her instructions: the start network's computing edges
and fb are read from the first line of each file (her script hard-coded the
parallel start's [3] and [1, 0, 1]), and these columns are added, each with
its SEM = sample SD across simulations / sqrt(simulations contributing):
  pc_*   P(c) = c_edges / (2N + 1)        pbc_*  P(b|c) = fb
  *_all  averaged over residents (as above)
  *_r1   first resident (the start network)
  *_r2   second resident (the network after the first fixation)
  *_i1   first interval: residents before the first beneficial fixation
         (draft Figs S7D-E, S8A-B, "first interval")
  *_i2   second interval: residents from the first beneficial fixation up to,
         not including, the second (draft Figs S7D-E, S8A-B, "second interval")
A run contributes to *_r2 / *_i2 only if that resident exists and has an fb
record (a fixation that reaches fitness 1 ends the run without one).
"""
import csv
import glob
import gzip
import math
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(os.path.dirname(HERE), 'raw')
OUT = os.path.join(os.path.dirname(HERE), 'stats')

HER_COLUMNS = [
    'size', 'LF', 'nfile', 'Np',
    'time_mean', 'time_p5', 'time_p95',
    'mut_mean', 'mut_median', 'mut_p5', 'mut_p95',
    'fix_mean', 'fix_p5', 'fix_p95',
    'Nfix_mean', 'Nfix_p5', 'Nfix_p95',
    'nonfix_ben_mean', 'nonfix_ben_p5', 'nonfix_ben_p95',
    'nonfix_del_mean', 'nonfix_del_p5', 'nonfix_del_p95',
    'nonfix_neu_mean', 'nonfix_neu_p5', 'nonfix_neu_p95',
    'c_edges_mean', 'c_edges_p5', 'c_edges_p95',
    'fb_mean', 'fb_p5', 'fb_p95', 'fb_std']
VARIANTS = ['all', 'r1', 'r2', 'i1', 'i2']
NEW_COLUMNS = ['mut_sem'] + [f'{q}_{v}_{s}' for q in ('pc', 'pbc') for v in VARIANTS
               for s in ('mean', 'sem', 'n')]


def quality(data):
    """Her four checks; True if the file is usable."""
    if data == []:
        return False
    restarts = [line for line in data if line.startswith("('Netwo")]
    if len(restarts) > 1:
        return False
    if len(restarts) == 1:
        times = [float(line.split('\t')[0]) for line in data[1:-2]]
        if not all(a < b for a, b in zip(times, times[1:])):
            return False
    try:
        return float(data[-3].split('\t')[1]) == 1.0
    except (IndexError, ValueError):
        return False


def parse(f):
    """Per-simulation quantities of one raw file (None if it fails her checks)."""
    with (gzip.open(f, 'rt') if f.endswith('.gz') else open(f)) as fh:
        data = fh.readlines()
    if not quality(data):
        return None
    info = data[0]
    ns = int(info.split(',')[1].strip())
    Np = int(info.split(',')[3].strip())
    LF = ''.join(filter(str.isdigit, info[info.find('['):info.find(']') + 1]))
    m0 = re.search(r"'T_str', '([^']*)', 'fb_str', '([^']*)'", info)
    T0 = m0.group(1).split('-')
    fb0 = [float(x) for x in m0.group(2).split('-')]
    lines = data[1:-2]

    res_c = [len(T0)]               # computing edges of each resident
    res_fb = [fb0]                  # fb list of each resident ([] for the final one)
    res_ben = [False]               # resident entered by a beneficial fixation
    fix = nfix = n = b = d = 0
    for line in lines:
        x = line.rstrip('\n').split('\t')
        typ, fate = x[2], x[3]
        if fate == 'U':
            nfix += 1
            n += typ == 'N'
            b += typ == 'B'
            d += typ == 'D'
        elif fate == 'F':
            fix += 1
            res_c.append(int(x[4]))
            res_fb.append([float(v) for v in x[6].split('-')] if len(x) >= 7 else [])
            res_ben.append(typ == 'B')
    two_n1 = 2 * ns + 1
    fb_all = [v for r in res_fb for v in r]
    q = {
        'file': os.path.basename(f), 'size': ns, 'Np': Np, 'LF': LF,
        'time': float(lines[-1].split('\t')[0]), 'mut': len(lines),
        'fix': fix, 'nfix': nfix,
        'nonfix_ben': b / nfix if nfix else None,
        'nonfix_del': d / nfix if nfix else None,
        'nonfix_neu': n / nfix if nfix else None,
        'c_edges': float(np.mean(res_c)), 'fb': float(np.mean(fb_all)),
        'pc_all': float(np.mean(res_c)) / two_n1, 'pbc_all': float(np.mean(fb_all)),
        'pc_r1': res_c[0] / two_n1, 'pbc_r1': float(np.mean(fb0)),
        'pc_r2': None, 'pbc_r2': None, 'pc_i1': None, 'pbc_i1': None,
        'pc_i2': None, 'pbc_i2': None,
    }
    if len(res_c) > 1 and res_fb[1]:
        q['pc_r2'] = res_c[1] / two_n1
        q['pbc_r2'] = float(np.mean(res_fb[1]))
    ben = [i for i, x in enumerate(res_ben) if x]
    idx = [i for i in range(ben[0] if ben else len(res_c)) if res_fb[i]]
    q['pc_i1'] = float(np.mean([res_c[i] for i in idx])) / two_n1
    q['pbc_i1'] = float(np.mean([v for i in idx for v in res_fb[i]]))
    if ben and res_fb[ben[0]]:
        hi = ben[1] if len(ben) > 1 else len(res_c)
        idx = [i for i in range(ben[0], hi) if res_fb[i]]
        q['pc_i2'] = float(np.mean([res_c[i] for i in idx])) / two_n1
        q['pbc_i2'] = float(np.mean([v for i in idx for v in res_fb[i]]))
    return q


def summarise(sims, seed=0):
    """One row of the summary table, from the per-simulation quantities."""
    col = lambda k: [s[k] for s in sims if s[k] is not None]
    r2 = lambda v: round(float(v), 2)
    row = {'size': sims[0]['size'], 'LF': f"'{sims[0]['LF']}", 'nfile': len(sims),
           'Np': sims[0]['Np']}
    t = col('time')
    row.update(time_mean=np.mean(t), time_p5=np.percentile(t, 5), time_p95=np.percentile(t, 95))
    m = col('mut')
    row.update(mut_mean=r2(np.mean(m)), mut_median=r2(np.median(m)),
               mut_p5=r2(np.percentile(m, 5)), mut_p95=r2(np.percentile(m, 95)),
               mut_sem=float(np.std(m, ddof=1) / math.sqrt(len(m))))
    for k, name in [('fix', 'fix'), ('nfix', 'Nfix'), ('nonfix_ben', 'nonfix_ben'),
                    ('nonfix_del', 'nonfix_del'), ('nonfix_neu', 'nonfix_neu'),
                    ('c_edges', 'c_edges')]:
        v = col(k)
        row[f'{name}_mean'] = r2(np.mean(v)) if v else ''
        row[f'{name}_p5'] = r2(np.percentile(v, 5)) if v else ''
        row[f'{name}_p95'] = r2(np.percentile(v, 95)) if v else ''
    fb = np.array(col('fb'))
    rng = np.random.default_rng(seed)
    boot = [np.mean(rng.choice(fb, size=len(fb), replace=True)) for _ in range(10000)]
    row.update(fb_mean=round(float(np.mean(fb)), 4), fb_p5=round(float(np.percentile(fb, 5)), 4),
               fb_p95=round(float(np.percentile(fb, 95)), 4), fb_std=round(float(np.std(boot)), 4))
    for qn in ('pc', 'pbc'):
        for v in VARIANTS:
            x = np.array(col(f'{qn}_{v}'))
            row[f'{qn}_{v}_mean'] = float(np.mean(x)) if len(x) else ''
            row[f'{qn}_{v}_sem'] = float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else ''
            row[f'{qn}_{v}_n'] = len(x)
    return row


def files_by_size(exp):
    groups = defaultdict(list)
    for f in glob.glob(os.path.join(RAW, exp, f'o_{exp}_N*_*.txt*')):
        if f.endswith(('.txt', '.txt.gz')):
            groups[int(re.search(r'_N(\d+)_\d+\.txt(\.gz)?$', f).group(1))].append(f)
    return dict(sorted(groups.items()))


def per_sim(exp):
    """{N: [per-simulation dicts]} for an experiment, plus the number of rejected files."""
    out, bad = {}, 0
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for N, fs in files_by_size(exp).items():
            sims = list(pool.map(parse, sorted(fs), chunksize=16))
            bad += sum(s is None for s in sims)
            out[N] = [s for s in sims if s is not None]
    return out, bad


def main():
    os.makedirs(OUT, exist_ok=True)
    exps = sys.argv[1:] or sorted(os.listdir(RAW))
    for exp in exps:
        sims, bad = per_sim(exp)
        rows = [summarise(s, seed=N) for N, s in sims.items() if s]
        with open(os.path.join(OUT, f'summary_{exp}.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, HER_COLUMNS + NEW_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        keys = ['file', 'size', 'Np', 'time', 'mut', 'fix', 'nfix', 'c_edges', 'fb'] + \
            [f'{q}_{v}' for q in ('pc', 'pbc') for v in VARIANTS]
        with open(os.path.join(OUT, f'runs_{exp}.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, keys, extrasaction='ignore')
            w.writeheader()
            for s in sims.values():
                w.writerows(s)
        print(exp, 'sizes', list(sims), 'runs', [len(s) for s in sims.values()], 'rejected', bad,
              flush=True)


if __name__ == '__main__':
    main()
