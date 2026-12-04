#!/usr/bin/env python
"""
Check that evonet_fast.py writes exactly what the reference (Nida's code,
reference/main_evonet_2026.py) writes for the same arguments and seed, and
time both.

    python validate.py            # the standard set of cases -> validation.md
    python validate.py --quick    # a few small cases
"""
import os
import subprocess
import sys
import time

import evonet_fast

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, 'reference')

# (NS, LOGICF, NP, START, RULE, seeds)
QUICK = [
    (5, '0001', 10000, 'parallel', 'A', range(3)),
    (5, '0001', 10, 'parallel', 'A', range(3)),
    (11, '0001', 10000, 'chain', 'A', range(2)),
    (25, '0001', 10000, 'L5', 'A', range(2)),
    (25, '0001', 10, 'L5', 'B', range(2)),
]
FULL = QUICK + [
    (9, '0111', 10, 'parallel', 'A', range(3)),       # OR
    (9, '0010', 10, 'parallel', 'A', range(3)),       # X AND NOT Y
    (9, '1111', 10, 'parallel', 'A', range(3)),       # TRUE
    (25, '0001', 10000, 'L3', 'A', range(5)),         # alpha = 0.3
    (25, '0001', 10000, 'L5', 'B', range(5)),         # alpha = 0.5, rule B
    (25, '0001', 10000, 'L9', 'A', range(5)),         # alpha = 0.7
    (25, '0001', 10, 'L3', 'A', range(5)),
    (25, '0001', 10, 'L9', 'A', range(5)),
    (25, '0001', 10, 'chain', 'B', range(3)),
    (50, '0001', 10000, 'L7', 'A', range(3)),
    (50, '0001', 10, 'L15', 'A', range(2)),
    (50, '0001', 10000, 'parallel', 'B', range(3)),
]


def reference(args):
    t = time.perf_counter()
    out = subprocess.run([sys.executable, '-W', 'ignore', 'main_evonet_2026.py'] + args,
                         cwd=REF, capture_output=True, text=True, check=True).stdout
    return out, time.perf_counter() - t


def fast(args):
    t = time.perf_counter()
    out = evonet_fast.run(int(args[0]), args[1], args[2], args[3], int(args[4]), args[5])
    return out, time.perf_counter() - t


def main():
    cases = QUICK if '--quick' in sys.argv else FULL
    evonet_fast.run(5, '0001', 10, 'parallel', 0, 'A')        # compile
    rows, bad = [], 0
    for ns, lf, Np, start, rule, seeds in cases:
        for seed in seeds:
            args = [str(ns), lf, str(Np), start, str(seed), rule]
            r, tr = reference(args)
            f, tf = fast(args)
            same = r == f
            bad += not same
            rows.append((ns, lf, Np, start, rule, seed, r.count('\n') - 3, same, tr, tf))
            print(*rows[-1], flush=True)
            if not same:
                rl, fl = r.splitlines(), f.splitlines()
                for i, (a, b) in enumerate(zip(rl, fl)):
                    if a != b:
                        print('  first difference, line', i + 1, '\n  ref :', a[:200], '\n  fast:', b[:200])
                        break
                else:
                    print('  lengths differ', len(rl), len(fl))
    print(f'{len(rows) - bad}/{len(rows)} identical')
    if '--quick' not in sys.argv:
        with open(os.path.join(HERE, 'validation.md'), 'w') as fh:
            fh.write('# Fast code vs reference: byte-identical output\n\n'
                     '`python validate.py`. Each row is one run of both programs with the same '
                     'arguments and seed; *identical* means the two output files are equal byte '
                     'for byte.\n\n'
                     '| NS | target | Np | start | rule | seed | mutations | identical | reference s | fast s |\n'
                     '|---|---|---|---|---|---|---|---|---|---|\n')
            for row in rows:
                fh.write('| {} | {} | {} | {} | {} | {} | {} | {} | {:.2f} | {:.4f} |\n'.format(
                    *row[:7], 'yes' if row[7] else '**NO**', row[8], row[9]))
            fh.write(f'\n{len(rows) - bad}/{len(rows)} identical.\n')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
