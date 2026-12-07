#!/usr/bin/env python
"""
Write manifest.csv (what every raw file is: experiment, Np, start, module
length, sampling rule, seeds) and raw_sha256.txt (a checksum of every raw file)
next to raw/. The raw files carry Np, N and the target in their first line, but
not the start, the rule or the seed; those are here.

    python manifest.py
"""
import gzip
import hashlib
import os

import run_all

ROOT = os.path.dirname(run_all.HERE)


def main():
    with open(os.path.join(ROOT, 'manifest.csv'), 'w') as fh:
        fh.write('experiment,Np,rule,N,start,module_length_L,target,runs,seed_first,seed_last,files\n')
        for exp, (Np, rule, sizes) in run_all.experiments().items():
            for N, start in sizes:
                L = evonet_k(start, N)
                s = run_all.seed(exp, N)
                fh.write(f'{exp},{Np},{rule},{N},{start},{L},{run_all.AND},{run_all.RUNS},'
                         f'{s},{s + run_all.RUNS - 1},raw/{exp}/o_{exp}_N{N}_<0..{run_all.RUNS - 1}>.txt'
                         f'{".gz" if N >= run_all.GZIP_FROM else ""}\n')
    with open(os.path.join(ROOT, 'raw_sha256.txt'), 'w') as fh:
        for exp in sorted(os.listdir(run_all.RAW)):
            d = os.path.join(run_all.RAW, exp)
            for f in sorted(os.listdir(d)):
                # a .txt.gz file is checksummed by its text (gzip bytes depend on the zlib version)
                with (gzip.open if f.endswith('.gz') else open)(os.path.join(d, f), 'rb') as g:
                    fh.write(f'{hashlib.sha256(g.read()).hexdigest()}  raw/{exp}/{f}\n')


def evonet_k(start, N):
    import evonet_fast
    return evonet_fast.parse_start(start, N)


if __name__ == '__main__':
    main()
