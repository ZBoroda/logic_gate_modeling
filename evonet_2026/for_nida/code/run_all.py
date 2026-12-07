#!/usr/bin/env python
"""
Run every simulation behind Figs S7, S8 and the sampling-rule control with
evonet_fast.py, one raw output file per run, in Nida's format.

    python run_all.py                 # everything (resumes: existing files are skipped)
    python run_all.py intermediate    # S7/S8 only
    python run_all.py rules           # sampling-rule control only
    python run_all.py --dry           # list experiments and counts

Files: raw/<experiment>/o_<experiment>_N<NS>_<run>.txt, run = 0 .. RUNS-1; for
NS >= GZIP_FROM the file is gzipped (.txt.gz, gzip mtime 0, so reproducible);
`gunzip` gives her format exactly.
Each file is written to a temporary name and renamed when complete, so an
interrupted run leaves no partial file. Run j of an experiment at size NS is
seeded with seed(experiment, NS) + j, so any file can be regenerated alone:
    python evonet_fast.py NS 0001 NP START SEED RULE
"""
import gzip
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import evonet_fast

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(os.path.dirname(HERE), 'raw')
RUNS = 500
AND = '0001'

N_INTERMEDIATE = [25, 50, 100, 200, 400, 800, 5000, 10000]
GZIP_FROM = 5000     # raw files of larger networks are gzipped (up to ~14 MB each otherwise)
ALPHAS = [0.3, 0.5, 0.7]
N_PARALLEL = [5, 10, 20, 40, 60, 80, 100, 200, 400, 600, 800, 1000]
N_CHAIN = [5, 11, 21, 41, 81, 101, 201, 401, 501]


def module_length(N, alpha):
    """Chain-module length L: the odd integer nearest N**alpha (ties, where
    N**alpha is even, round up), at least 3."""
    return max(3, 2 * int(math.floor((N ** alpha - 1) / 2 + 0.5)) + 1)


def experiments(which='all'):
    """{name: (Np, rule, [(NS, START), ...])}"""
    ex = {}
    if which in ('all', 'intermediate'):
        for Np, tag in [(10000, '1e4'), (10, '10')]:
            for a in ALPHAS:
                ex[f'np{tag}_a{a}'] = (Np, 'A', [(N, f'L{module_length(N, a)}') for N in N_INTERMEDIATE])
    if which in ('all', 'rules'):
        for Np, tag in [(10000, '1e4'), (10, '10')]:
            for rule in 'AB':
                ex[f'rule{rule}_np{tag}_parallel'] = (Np, rule, [(N, 'parallel') for N in N_PARALLEL])
                ex[f'rule{rule}_np{tag}_chain'] = (Np, rule, [(N, 'chain') for N in N_CHAIN])
    return ex


def seed(exp, N):
    return (zlib.crc32(f'{exp}_N{N}'.encode()) % 4_000_000) * 1000


def path(exp, N, j):
    return os.path.join(RAW, exp, f'o_{exp}_N{N}_{j}.txt' + ('.gz' if N >= GZIP_FROM else ''))


def job(args):
    exp, Np, rule, N, start, j = args
    out = path(exp, N, j)
    text = evonet_fast.run(N, AND, Np, start, seed(exp, N) + j, rule)
    tmp = out + '.tmp'
    if out.endswith('.gz'):
        with open(tmp, 'wb') as fh:
            fh.write(gzip.compress(text.encode(), mtime=0))
    else:
        with open(tmp, 'w') as fh:
            fh.write(text)
    os.replace(tmp, out)
    return exp, N


def main():
    which = next((a for a in sys.argv[1:] if not a.startswith('-')), 'all')
    ex = experiments(which)
    todo = []
    for exp, (Np, rule, sizes) in ex.items():
        os.makedirs(os.path.join(RAW, exp), exist_ok=True)
        for N, start in sizes:
            for j in range(RUNS):
                if not os.path.exists(path(exp, N, j)):
                    todo.append((exp, Np, rule, N, start, j))
    print(f'{len(ex)} experiments, {len(todo)} runs to do', flush=True)
    if '--dry' in sys.argv:
        for exp, (Np, rule, sizes) in ex.items():
            print(exp, Np, rule, sizes)
        return
    # largest networks first, so the slow tail does not come last
    todo.sort(key=lambda t: -t[3])
    t0 = time.time()
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for i, _ in enumerate(pool.map(job, todo, chunksize=4)):
            if (i + 1) % 1000 == 0 or i + 1 == len(todo):
                print(f'{i + 1}/{len(todo)} runs, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
