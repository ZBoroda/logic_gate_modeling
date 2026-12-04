#!/usr/bin/env python
# coding: utf-8
"""
Nida's main_evonet_2026.py, ported to Python 3. Every change is marked `# CHANGED:`.

    python main_evonet_2026.py NS LOGICF [NP] [START] [SEED] [RULE]

NS network size, LOGICF target such as 0001 (AND), NP population size (her
file hard-codes 10), START 'parallel' | 'chain' | 'L<k>' (chain module of k
gates, the other NS - k gates read X and Y; Fig. S7A), SEED seeds both random
streams (rn and np.random), RULE 'A' | 'B' (sampling rule, see modules).
Output goes to stdout in her format. Python 3 prints a float as repr (17
significant digits) where Python 2 printed 12; the stats parser reads both.
"""

import sys
import numpy as np
import networkx as nx
from modules_evonet_2026 import *
from math import *
import random as rn


N = int(float(sys.argv[3])) if len(sys.argv) > 3 else 10  # pop size  # CHANGED: optional argument (was N = 10)
mu = 0.001  # mutation rate per network per edge
ns = int(sys.argv[1])  # network size argument 1
logicf = str(sys.argv[2])  # target logic func, argument 2
LF = [int(x) for x in logicf]  # convert logic func into a list
start = sys.argv[4] if len(sys.argv) > 4 else 'parallel'  # CHANGED: start as an argument
seed = int(sys.argv[5]) if len(sys.argv) > 5 else None     # CHANGED: seed
rule = sys.argv[6] if len(sys.argv) > 6 else 'A'           # CHANGED: sampling rule
if seed is not None:
    rn.seed(seed)
    np.random.seed(seed)

# CHANGED: chain module length k; parallel is k = 1, chain is k = ns.
k = 1 if start == 'parallel' else ns if start == 'chain' else int(start[1:])
assert 1 <= k <= ns

# Choose a starting network config.
# CHANGED: her two configurations generalised to a chain module of k gates
# (gate 1 reads X and Y, gate i reads gate i-1 twice, O reads gate k); gates
# k+1 .. ns read X and Y. k = 1 gives her parallel start edge for edge, k = ns
# her chain start.
g1 = nx.MultiDiGraph()
g1.add_nodes_from(['X', 'Y', 'O'])
for i in range(1, ns + 1):
    g1.add_nodes_from([i])
    if 1 < i <= k:
        g1.add_edge(i - 1, i)
        g1.add_edge(i - 1, i)
    else:
        g1.add_edge('X', i)
        g1.add_edge('Y', i)
e0 = (k, 'O')
g1.add_edge(*e0)

f1, c, edge_type = eval_fit(g1, LF, e0)  # eval fitness of the starting network config
fb_list, T_list = calculate_fb(g1, f1, LF)  # calculate fraction of beneficial mutations available for each computing edge
T_str = '-'.join(map(str, T_list))
fb_str = '-'.join(map(str, fb_list))

# CHANGED: print the tuple, which is what her Python 2 `print (a, b, ...)` wrote
print(('Network Size', ns, 'Pop size', N, 'LogicF', str(LF), 'f', f1, 'T_str', T_str, 'fb_str', fb_str))
tprev = 0  # set timer to 0


while (f1 != 1):  # run simulation until target func evolves or fitness reaches 1

    # Mutate network

    rate = mu * N * (2 * ns + 1)
    time_mut = tprev + np.random.exponential(1 / rate)  # time at which a mutation occurs
    fate = 'U'  # fate of mutation, initially set to unfixed as a placeholder

    mut_n, mut_edge = rewire(g1, rule)  # make mutation; mutn is the rewired network  # CHANGED: rule

    # evaluate fitness

    f2, c_num, edge_type = eval_fit(mut_n, LF, mut_edge)  # returns fitness of the new network, number of computing edges in the new network, and if the mutated edge is computing or not

    if f2 == 'same':
        f2 = f1

    s = f2 - f1

    if s != 0:
        a = np.exp(-s)
        b = np.exp(-s * N)
        pfix = (1 - a) / (1 - b)
        if s > 0:
            type_mut = 'B'  # mut type beneficial
        if s < 0:
            type_mut = 'D'  # mut type deletrious

    if s == 0:
        type_mut = 'N'
        pfix = 1.0 / N  # mutation type neutral

    random_val = rn.uniform(0, 1)

    if random_val <= pfix:
        g1 = mut_n  # fix the new mutation, replaces the resident network with the new network
        f1 = f2  # new fitness
        fate = 'F'

    if fate == 'F' and f1 != 1:
        # can comment next three lines for popsize = 10 if fb calculation is skipped.
        fb_list, T_list = calculate_fb(g1, f1, LF)  # calculate fraction of beneficial mutations available for each computing edge
        T_str = '-'.join(map(str, T_list))
        fb_str = '-'.join(map(str, fb_list))
        print(str(time_mut) + '\t' + str(f2) + '\t' + type_mut + '\t' + fate + '\t' + str(c_num) + '\t' + str(edge_type) + '\t' + str(fb_str) + '\t' + str(T_str))
    if fate == 'U' or (fate == 'F' and f1 == 1):
        print(str(time_mut) + '\t' + str(f2) + '\t' + type_mut + '\t' + fate + '\t' + str(c_num) + '\t' + str(edge_type))

    tprev = time_mut

# print out the network config of the most recent network.
print(('Full Net:', canon_edges(mut_n.edges())))  # CHANGED: tuple as in Python 2; canonical order
n_compute = gen_compute_module(mut_n)
print(('Comp Net:', canon_edges(n_compute.edges())))
