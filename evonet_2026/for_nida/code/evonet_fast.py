#!/usr/bin/env python
# coding: utf-8
"""
Fast implementation of Nida's simulation (reference/main_evonet_2026.py).

Same model, same random numbers, same output: for a given seed this program
writes a file byte-identical to

    python reference/main_evonet_2026.py NS LOGICF NP START SEED RULE

(checked by validate.py). It is faster because of how it computes, never what:

  * The network is an integer array: gate k's two input sources and the
    output's source. Node ids: 0 = X, 1 = Y, k + 1 = gate k (her k = 1..NS).
  * Truth tables are 4-bit integers, so one NAND evaluates all four input rows
    at once, and only the computing module (the ancestors of O) is evaluated.
  * Cycle test: a new edge s -> v closes a cycle exactly when v is an ancestor
    of s, so only the ancestors of s are searched, not the whole graph.
  * A mutation outside the computing module cannot change the output; it is
    neutral without evaluation (her eval_fit returns 'same' for these too).
  * fb: replacement sources with the same truth table give the same mutant
    fitness, so each computing edge is evaluated once per distinct table (at
    most 16) and weighted by how many acyclic sources have that table.
  * Mutations are made in place and reverted when lost; nothing is copied.
  * Random numbers: her code draws edges, sources and fixation from Python's
    `random` and times from `numpy.random`; both are Mersenne Twisters, and
    both are reproduced here draw for draw (randbelow, random, exponential),
    started from the states that rn.seed(SEED) and np.random.seed(SEED) give.

Candidate lists are in the reference's canonical order (nodes X, Y, O, 1..NS;
edges by sink, then source), so the k-th candidate is the same node in both.
"""
import math
import random
import sys

import numba
import numpy as np

MASK32 = 0xFFFFFFFF


# ── Mersenne Twister (MT19937), as used by CPython `random` and numpy legacy ──

@numba.njit(cache=True)
def mt_u32(st):
    """Next 32-bit output. st[0:624] = state, st[624] = position."""
    if st[624] >= 624:
        for kk in range(624):
            y = (st[kk] & 0x80000000) | (st[(kk + 1) % 624] & 0x7FFFFFFF)
            v = st[(kk + 397) % 624] ^ (y >> 1)
            if y & 1:
                v ^= 0x9908B0DF
            st[kk] = v
        st[624] = 0
    y = st[st[624]]
    st[624] += 1
    y ^= y >> 11
    y ^= (y << 7) & 0x9D2C5680
    y ^= (y << 15) & 0xEFC60000
    y ^= y >> 18
    return y & MASK32


@numba.njit(cache=True)
def mt_random(st):
    """random.random() / RandomState.random_sample(): 53-bit double in [0, 1)."""
    a = mt_u32(st) >> 5
    b = mt_u32(st) >> 6
    return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)


@numba.njit(cache=True)
def mt_randbelow(st, n):
    """random.Random._randbelow(n) for 0 < n < 2**32: rejection on getrandbits(k)."""
    k = 0
    x = n
    while x > 0:
        k += 1
        x >>= 1
    r = mt_u32(st) >> (32 - k)
    while r >= n:
        r = mt_u32(st) >> (32 - k)
    return r


def py_state(seed):
    """MT state after random.seed(seed)."""
    r = random.Random(seed)
    s = r.getstate()[1]
    return np.array(s, dtype=np.int64)            # 624 words + position


def np_state(seed):
    """MT state after numpy.random.seed(seed)."""
    _, key, pos, _, _ = np.random.RandomState(seed).get_state(legacy=True)
    return np.append(key.astype(np.int64), pos)


# ── network kernels (node ids: 0 = X, 1 = Y, gates 2 .. NS + 1) ───────────────

INPUT_TT = np.array([0b1100, 0b1010], dtype=np.int64)   # rows (X, Y) = 00, 01, 10, 11


@numba.njit(cache=True)
def node_value(genome, node, memo, stamp, epoch, stack):
    """4-bit truth table of node, evaluated over its ancestors only (memoised)."""
    if node < 2:
        return INPUT_TT[node]
    sp = 0
    stack[sp] = node
    sp += 1
    while sp > 0:
        n = stack[sp - 1]
        if stamp[n] == epoch:
            sp -= 1
            continue
        g = n - 2
        a = genome[2 * g]
        b = genome[2 * g + 1]
        ready = True
        if a >= 2 and stamp[a] != epoch:
            stack[sp] = a
            sp += 1
            ready = False
        if b >= 2 and stamp[b] != epoch:
            stack[sp] = b
            sp += 1
            ready = False
        if ready:
            va = INPUT_TT[a] if a < 2 else memo[a]
            vb = INPUT_TT[b] if b < 2 else memo[b]
            memo[n] = (~(va & vb)) & 0xF
            stamp[n] = epoch
            sp -= 1
    return memo[node]


@numba.njit(cache=True)
def n_match(genome, target, memo, stamp, epoch, stack):
    """Number of truth-table rows (0..4) where the output equals the target."""
    v = node_value(genome, genome[len(genome) - 1], memo, stamp, epoch, stack)
    x = (~(v ^ target)) & 0xF
    return (x & 1) + ((x >> 1) & 1) + ((x >> 2) & 1) + ((x >> 3) & 1)


@numba.njit(cache=True)
def is_ancestor(genome, start, target, stamp, epoch, stack):
    """True iff target is start or one of its ancestors."""
    sp = 0
    stack[sp] = start
    sp += 1
    while sp > 0:
        sp -= 1
        n = stack[sp]
        if n == target:
            return True
        if n < 2 or stamp[n] == epoch:
            continue
        stamp[n] = epoch
        g = n - 2
        stack[sp] = genome[2 * g]
        sp += 1
        stack[sp] = genome[2 * g + 1]
        sp += 1
    return False


@numba.njit(cache=True)
def module_flags(genome, in_mod, stack):
    """Mark the computing module (gates that are ancestors of O). Returns its size."""
    in_mod[:] = False
    n = 0
    sp = 0
    stack[sp] = genome[len(genome) - 1]
    sp += 1
    while sp > 0:
        sp -= 1
        v = stack[sp]
        if v < 2 or in_mod[v]:
            continue
        in_mod[v] = True
        n += 1
        g = v - 2
        stack[sp] = genome[2 * g]
        sp += 1
        stack[sp] = genome[2 * g + 1]
        sp += 1
    return n


@numba.njit(cache=True)
def module_size(genome, stamp, epoch, stack):
    """Size of the computing module, without touching any flags."""
    n = 0
    sp = 0
    stack[sp] = genome[len(genome) - 1]
    sp += 1
    while sp > 0:
        sp -= 1
        v = stack[sp]
        if v < 2 or stamp[v] == epoch:
            continue
        stamp[v] = epoch
        n += 1
        g = v - 2
        stack[sp] = genome[2 * g]
        sp += 1
        stack[sp] = genome[2 * g + 1]
        sp += 1
    return n


@numba.njit(cache=True)
def edge_slot(genome, r):
    """
    Genome slot of the r-th edge in canonical order: r = 0 is (src, O); then
    gate by gate, each gate's two in-edges ordered by source.
    """
    if r == 0:
        return len(genome) - 1
    g = (r - 1) // 2
    j = (r - 1) % 2
    if genome[2 * g] <= genome[2 * g + 1]:
        return 2 * g + j
    return 2 * g + 1 - j


@numba.njit(cache=True)
def pick_source(genome, slot, n_gates, st_py):
    """
    Her `rn.choice(sorted candidates)`. Output edge: gates other than the
    current source (NS - 1). Input edge of gate v: X, Y and gates, minus the
    current source and v (NS candidates).
    """
    old = genome[slot]
    if slot == len(genome) - 1:
        new = 2 + mt_randbelow(st_py, n_gates - 1)
        if new >= old:
            new += 1
        return new
    v = slot // 2 + 2
    p1 = min(old, v)
    p2 = max(old, v)
    new = mt_randbelow(st_py, n_gates)
    if new >= p1:
        new += 1
    if new >= p2:
        new += 1
    return new


@numba.njit(cache=True)
def compute_fb(genome, target, m, in_mod, fb_b, fb_T, nfb,
               memo, stamp, epoch, stack, tt, order, desc):
    """
    Her calculate_fb for the current resident: for each computing edge in
    canonical order, b = acyclic replacement sources that raise fitness and
    T = all acyclic replacement sources. Appends to fb_b / fb_T at nfb.
    Returns (nfb, epoch, fb_b, fb_T) (arrays are grown when full).

    Exact shortcuts (the counts are those of her loop over every source):
      * Sources are counted by truth table: counts over all nodes, minus, for
        each sink, the sink, the old source and the sink's descendants (found
        by walking child lists; `order` is the queue, `desc` the marks).
      * A mutant's fitness depends only on the new source's truth table t.
        Rewiring an input of gate v gives v the value NAND(t, other input);
        if that equals v's current value nothing changes (not beneficial);
        otherwise only v's descendants inside the computing module are
        re-evaluated, in topological order, once per distinct new value of v.
    """
    L = len(genome)
    n_gates = (L - 1) // 2
    n_nodes = n_gates + 2
    # truth table of every node (sources may be outside the module)
    epoch += 1
    for n in range(2, n_nodes):
        tt[n] = node_value(genome, n, memo, stamp, epoch, stack)
    tt[0] = INPUT_TT[0]
    tt[1] = INPUT_TT[1]
    # topological position of every gate
    pos = np.zeros(n_nodes, dtype=np.int64)
    epoch += 1
    no = 0
    for root in range(2, n_nodes):
        if stamp[root] == epoch:
            continue
        sp = 0
        stack[sp] = root
        sp += 1
        while sp > 0:
            n = stack[sp - 1]
            if stamp[n] == epoch:
                sp -= 1
                continue
            g = n - 2
            a = genome[2 * g]
            b = genome[2 * g + 1]
            ready = True
            if a >= 2 and stamp[a] != epoch:
                stack[sp] = a
                sp += 1
                ready = False
            if b >= 2 and stamp[b] != epoch:
                stack[sp] = b
                sp += 1
                ready = False
            if ready:
                stamp[n] = epoch
                pos[n] = no
                no += 1
                sp -= 1
    # truth-table counts over all nodes and over gates
    hist = np.zeros(16, dtype=np.int64)
    for n in range(n_nodes):
        hist[tt[n]] += 1
    hist_g = hist.copy()
    hist_g[tt[0]] -= 1
    hist_g[tt[1]] -= 1
    # child lists (a gate reading the same node twice is listed twice)
    cptr = np.zeros(n_nodes + 1, dtype=np.int64)
    for g in range(n_gates):
        cptr[genome[2 * g] + 1] += 1
        cptr[genome[2 * g + 1] + 1] += 1
    for n in range(n_nodes):
        cptr[n + 1] += cptr[n]
    cfill = cptr[:n_nodes].copy()
    child = np.empty(2 * n_gates, dtype=np.int64)
    for g in range(n_gates):
        for k in range(2):
            p = genome[2 * g + k]
            child[cfill[p]] = g + 2
            cfill[p] += 1
    out_node = genome[L - 1]
    cnt = np.zeros(16, dtype=np.int64)
    dcnt = np.zeros(16, dtype=np.int64)
    res = np.zeros(16, dtype=np.int64)          # matches for each new value of the sink (-1: not yet)
    md = np.empty(n_nodes, dtype=np.int64)       # descendants of the sink inside the module, topological
    nval = np.zeros(n_nodes, dtype=np.int64)     # mutant values of those descendants
    vstamp = np.zeros(n_nodes, dtype=np.int64)
    vep = 0
    n_edges = 1
    for v in range(2, n_nodes):
        if in_mod[v]:
            n_edges += 2
    if nfb + n_edges > len(fb_b):
        cap = max(2 * len(fb_b), nfb + n_edges)
        nb = np.empty(cap, dtype=np.int64)
        nT = np.empty(cap, dtype=np.int64)
        nb[:nfb] = fb_b[:nfb]
        nT[:nfb] = fb_T[:nfb]
        fb_b = nb
        fb_T = nT
    last_sink = -1
    nd = 0
    nmd = 0
    for r in range(2 * n_gates + 1):
        slot = edge_slot(genome, r)
        if r == 0:
            sink = -1
        else:
            sink = (r - 1) // 2 + 2
            if not in_mod[sink]:
                continue
        old = genome[slot]
        if sink == -1:                           # output edge: any other gate
            for t in range(16):
                cnt[t] = hist_g[t]
            cnt[tt[old]] -= 1
        else:
            if sink != last_sink:                # descendants of sink
                for i in range(nd):
                    desc[order[i]] = False
                nd = 0
                dcnt[:] = 0
                for j in range(cptr[sink], cptr[sink + 1]):
                    w = child[j]
                    if not desc[w]:
                        desc[w] = True
                        order[nd] = w
                        nd += 1
                i = 0
                while i < nd:
                    w = order[i]
                    dcnt[tt[w]] += 1
                    for j in range(cptr[w], cptr[w + 1]):
                        x = child[j]
                        if not desc[x]:
                            desc[x] = True
                            order[nd] = x
                            nd += 1
                    i += 1
                nmd = 0
                for i in range(nd):
                    if in_mod[order[i]]:
                        md[nmd] = order[i]
                        nmd += 1
                if nmd > 1:
                    keys = np.empty(nmd, dtype=np.int64)
                    for i in range(nmd):
                        keys[i] = pos[md[i]]
                    idx = np.argsort(keys)
                    tmp = md[:nmd].copy()
                    for i in range(nmd):
                        md[i] = tmp[idx[i]]
                last_sink = sink
            for t in range(16):
                cnt[t] = hist[t] - dcnt[t]
            cnt[tt[sink]] -= 1
            cnt[tt[old]] -= 1
        b_count = 0
        total = 0
        if sink != -1:
            g = sink - 2
            other = genome[2 * g + 1] if slot == 2 * g else genome[2 * g]
            res[:] = -1
        for t in range(16):
            if cnt[t] == 0:
                continue
            total += cnt[t]
            if sink == -1:                       # the output reads the new source directly
                x = (~(t ^ target)) & 0xF
            else:
                nv = (~(t & tt[other])) & 0xF
                if nv == tt[sink]:               # same value: same fitness, not beneficial
                    continue
                if res[nv] < 0:
                    vep += 1
                    nval[sink] = nv
                    vstamp[sink] = vep
                    for i in range(nmd):
                        w = md[i]
                        a = genome[2 * (w - 2)]
                        b = genome[2 * (w - 2) + 1]
                        va = nval[a] if vstamp[a] == vep else tt[a]
                        vb = nval[b] if vstamp[b] == vep else tt[b]
                        nval[w] = (~(va & vb)) & 0xF
                        vstamp[w] = vep
                    ov = nval[out_node] if vstamp[out_node] == vep else tt[out_node]
                    y = (~(ov ^ target)) & 0xF
                    res[nv] = (y & 1) + ((y >> 1) & 1) + ((y >> 2) & 1) + ((y >> 3) & 1)
                if res[nv] > m:
                    b_count += cnt[t]
                continue
            if (x & 1) + ((x >> 1) & 1) + ((x >> 2) & 1) + ((x >> 3) & 1) > m:
                b_count += cnt[t]
        fb_b[nfb] = b_count
        fb_T[nfb] = total
        nfb += 1
    for i in range(nd):
        desc[order[i]] = False
    return nfb, epoch, fb_b, fb_T


@numba.njit(cache=True)
def _grow(a, cap):
    b = np.empty(cap, dtype=a.dtype)
    b[:len(a)] = a
    return b


@numba.njit(cache=True)
def simulate(genome, target, pfix, scale, st_py, st_np, rule_b):
    """
    One run of her main loop, in place on genome.

    Returns per counted mutation: time, mutant matches (0..4), fixed (0/1),
    mutant computing edges, computing edge type (0/1), and the start index of
    its fb record (-1 if none); plus the fb records (b, T per computing edge)
    and the start network's matches and fb record end.
    Mutation type (B / D / N) follows from consecutive matches.
    """
    L = len(genome)
    n_gates = (L - 1) // 2
    n_nodes = n_gates + 2
    memo = np.zeros(n_nodes, dtype=np.int64)
    stamp = np.zeros(n_nodes, dtype=np.int64)
    stack = np.empty(2 * n_nodes + 4, dtype=np.int64)
    in_mod = np.zeros(n_nodes, dtype=np.bool_)
    tt = np.zeros(n_nodes, dtype=np.int64)
    order = np.zeros(n_nodes, dtype=np.int64)
    desc = np.zeros(n_nodes, dtype=np.bool_)
    epoch = 1

    fb_b = np.empty(1024, dtype=np.int64)
    fb_T = np.empty(1024, dtype=np.int64)
    cap = 1024
    t_arr = np.empty(cap, dtype=np.float64)
    m_arr = np.empty(cap, dtype=np.int64)
    fix_arr = np.empty(cap, dtype=np.int64)
    c_arr = np.empty(cap, dtype=np.int64)
    ct_arr = np.empty(cap, dtype=np.int64)
    fb_arr = np.empty(cap, dtype=np.int64)

    m = n_match(genome, target, memo, stamp, epoch, stack)
    m0 = m
    n_mod = module_flags(genome, in_mod, stack)
    nfb, epoch, fb_b, fb_T = compute_fb(genome, target, m, in_mod, fb_b, fb_T, 0,
                                        memo, stamp, epoch, stack, tt, order, desc)
    nfb0 = nfb
    tprev = 0.0
    k = 0
    while m != 4:
        # time (numpy stream): tprev + np.random.exponential(1 / rate)
        u = mt_random(st_np)
        time_mut = tprev + scale * (-math.log(1.0 - u))
        # mutation (random stream): rewire()
        while True:
            slot = edge_slot(genome, mt_randbelow(st_py, L))
            while True:
                new = pick_source(genome, slot, n_gates, st_py)
                if new < 2 or slot == L - 1:
                    cyclic = False
                else:
                    epoch += 1
                    cyclic = is_ancestor(genome, new, slot // 2 + 2, stamp, epoch, stack)
                if not cyclic or not rule_b:
                    break
            if not cyclic:
                break
        old = genome[slot]
        genome[slot] = new
        if slot == L - 1 or in_mod[slot // 2 + 2]:
            ctype = 1
            epoch += 1
            m2 = n_match(genome, target, memo, stamp, epoch, stack)
            epoch += 1
            c_num = 2 * module_size(genome, stamp, epoch, stack) + 1
        else:
            ctype = 0
            m2 = m
            c_num = 2 * n_mod + 1
        fixed = mt_random(st_py) <= pfix[m2 - m + 4]
        if k == cap:
            cap *= 2
            t_arr = _grow(t_arr, cap)
            m_arr = _grow(m_arr, cap)
            fix_arr = _grow(fix_arr, cap)
            c_arr = _grow(c_arr, cap)
            ct_arr = _grow(ct_arr, cap)
            fb_arr = _grow(fb_arr, cap)
        t_arr[k] = time_mut
        m_arr[k] = m2
        fix_arr[k] = 1 if fixed else 0
        c_arr[k] = c_num
        ct_arr[k] = ctype
        fb_arr[k] = -1
        if fixed:
            m = m2
            if ctype == 1:
                n_mod = module_flags(genome, in_mod, stack)
            if m != 4:
                fb_arr[k] = nfb
                nfb, epoch, fb_b, fb_T = compute_fb(genome, target, m, in_mod, fb_b, fb_T, nfb,
                                                    memo, stamp, epoch, stack, tt, order, desc)
        else:
            genome[slot] = old
        k += 1
        tprev = time_mut
    return (t_arr[:k], m_arr[:k], fix_arr[:k], c_arr[:k], ct_arr[:k], fb_arr[:k],
            fb_b[:nfb], fb_T[:nfb], m0, nfb0)


# ── her model, around the kernels ─────────────────────────────────────────────

MU = 0.001


def start_genome(ns, k):
    """Chain module of k gates (gate 1 reads X, Y; gate i reads gate i-1 twice;
    O reads gate k); gates k+1 .. ns read X and Y. k = 1 parallel, k = ns chain."""
    assert 1 <= k <= ns
    g = []
    for i in range(1, ns + 1):
        g += [i, i] if 1 < i <= k else [0, 1]       # gate i-1 is node i
    g.append(k + 1)
    return np.array(g, dtype=np.int64)


def parse_start(start, ns):
    return 1 if start == 'parallel' else ns if start == 'chain' else int(start[1:])


def pfix_table(Np):
    """Her pfix, computed with her expressions, for mutant - resident matches d = -4..4."""
    tab = np.empty(9)
    with np.errstate(over='ignore'):
        for d in range(-4, 5):
            s = d * 0.25          # = f2 - f1 exactly (fitness is a multiple of 1/4)
            if s != 0:
                a = np.exp(-s)
                b = np.exp(-s * Np)
                tab[d + 4] = (1 - a) / (1 - b)
            else:
                tab[d + 4] = 1.0 / Np
    return tab


def target_bits(LF):
    """LF = [out(0,0), out(0,1), out(1,0), out(1,1)] -> 4-bit table (bit i = row i)."""
    return sum(1 << i for i, x in enumerate(LF) if x)


def fit_str(m):
    """str() of her fitness: int 0 until a row matches, then a multiple of 0.25."""
    return '0' if m == 0 else repr(0.25 * m)


def name(n):
    n = int(n)
    return 'X' if n == 0 else 'Y' if n == 1 else n - 1


def canon_edge_list(genome, only_module):
    L = len(genome)
    n_gates = (L - 1) // 2
    in_mod = np.zeros(n_gates + 2, dtype=np.bool_)
    module_flags(genome, in_mod, np.empty(2 * n_gates + 8, dtype=np.int64))
    out = [(name(genome[L - 1]), 'O')]
    for g in range(n_gates):
        if only_module and not in_mod[g + 2]:
            continue
        a, b = sorted((int(genome[2 * g]), int(genome[2 * g + 1])))
        out += [(name(a), g + 1), (name(b), g + 1)]
    return out


def run(ns, logicf, Np, start='parallel', seed=0, rule='A'):
    """One run. Returns the output file's text, exactly as her main prints it."""
    LF = [int(x) for x in logicf]
    Np = int(float(Np))
    k = parse_start(start, ns)
    genome = start_genome(ns, k)
    rate = MU * Np * (2 * ns + 1)
    (t, m2, fix, c, ct, fbi, fb_b, fb_T, m0, nfb0) = simulate(
        genome, target_bits(LF), pfix_table(Np), 1 / rate,
        py_state(seed), np_state(seed), rule == 'B')

    def fb_strs(lo, hi):
        T = fb_T[lo:hi].tolist()
        B = fb_b[lo:hi].tolist()
        return '-'.join(map(str, T)), '-'.join(repr(b / float(tt)) for b, tt in zip(B, T))

    T0, f0 = fb_strs(0, nfb0)
    first = ('Network Size', ns, 'Pop size', Np, 'LogicF', str(LF),
             'f', 0 if m0 == 0 else 0.25 * m0, 'T_str', T0, 'fb_str', f0)
    lines = [str(first)]
    ends = np.append(fbi[fbi >= 0][1:], len(fb_b)) if (fbi >= 0).any() else []
    j = 0
    m_prev = m0
    for i in range(len(t)):
        mi = int(m2[i])
        typ = 'B' if mi > m_prev else 'D' if mi < m_prev else 'N'
        line = (repr(float(t[i])) + '\t' + fit_str(mi) + '\t' + typ + '\t' +
                ('F' if fix[i] else 'U') + '\t' + str(int(c[i])) + '\t' + ('C' if ct[i] else 'NC'))
        if fbi[i] >= 0:
            Ts, fs = fb_strs(int(fbi[i]), int(ends[j]))
            j += 1
            line += '\t' + fs + '\t' + Ts
        lines.append(line)
        if fix[i]:
            m_prev = mi
    lines.append(str(('Full Net:', canon_edge_list(genome, False))))
    lines.append(str(('Comp Net:', canon_edge_list(genome, True))))
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    a = sys.argv
    sys.stdout.write(run(int(a[1]), a[2], a[3] if len(a) > 3 else 10,
                         a[4] if len(a) > 4 else 'parallel',
                         int(a[5]) if len(a) > 5 else 0, a[6] if len(a) > 6 else 'A'))
