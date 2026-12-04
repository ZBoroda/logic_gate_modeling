#!/usr/bin/env python
# coding: utf-8
"""
Nida's modules_evonet_2026.py, ported to Python 3 with the smallest changes
that make a run reproducible from a seed. Every change is marked `# CHANGED:`.

The model is untouched. Two kinds of change were made:
  * Python 3: indentation (her file mixes tabs and spaces) and true division.
  * Fixed order: `rn.choice(list(set(...)))` and `list(g.edges())` iterate in an
    order that depends on Python's per-process string hashing and on networkx's
    internal adjacency order. Here both lists are put in one canonical order:
    nodes X, Y, O, 1, 2, ..., N; edges by (sink, source) in that node order.
    A uniform choice from a reordered list is the same distribution, so the
    simulation is the same; only the run becomes a function of the seed.
"""

import numpy as np
import random as rn
import networkx as nx
from collections import Counter


# CHANGED: canonical node / edge order (see module docstring)
def node_rank(n):
    return {'X': 0, 'Y': 1, 'O': 2}[n] if type(n) == str else 2 + n


def canon_nodes(nodes):
    return sorted(nodes, key=node_rank)


def canon_edges(edges):
    return sorted(edges, key=lambda e: (node_rank(e[1]), node_rank(e[0])))


def classify_node(node_list):
    '''
    classify each node as input, output or nand.
    Classification is possible because output is "O", inputs are denoted with letters and
    nands are denoted by numbers. returns list of nands, list of input and output node
    '''

    output = ['O']
    inputs = []
    nands = []
    for i in node_list:
        if type(i) == int:
            nands.append(i)
        if type(i) == str and i != 'O':
            inputs.append(i)
    return inputs, nands, output


def recreate_net(g7):
    """
    Use the information of a given network g7 to create a replicate of the network which will be stored as a different object. Returns the replicate network
    """

    n = g7.nodes()
    e = g7.edges()
    G3 = nx.MultiDiGraph()
    G3.add_nodes_from(n)
    G3.add_edges_from(e)
    return G3


def rewire(g, rule='A'):
    """
    Take a network, and attempts to create a mutation using make_mut function.
    Keeps attempting until a mutated network is obtained which is acyclic.
    returns the mutated network and the mutated edge

    CHANGED: `rule` selects the sampling rule of the control experiment.
      'A' (the paper): a cyclic proposal is discarded and edge and source are
          both drawn again (her original code).
      'B': the edge is kept and only the source is drawn again. (The edge would
          be redrawn if every source closed a cycle, but an input edge can
          always take I1 or I2, and the output edge can never close a cycle.)
    """
    if rule == 'A':
        g2_mut, new_edge = make_mut(g)  # make a rewire mutation
        while not nx.is_directed_acyclic_graph(g2_mut):
            g2_mut, new_edge = make_mut(g)
        return g2_mut, new_edge
    mut_edge = rn.choice(canon_edges(g.edges()))
    g2_mut, new_edge = make_mut(g, mut_edge)
    while not nx.is_directed_acyclic_graph(g2_mut):
        g2_mut, new_edge = make_mut(g, mut_edge)
    return g2_mut, new_edge


def make_mut(g, mut_edge=None):
    g2 = recreate_net(g)
    all_edges = canon_edges(g2.edges())  # CHANGED: canonical order
    if mut_edge is None:                 # CHANGED: rule B passes the edge in
        mut_edge = rn.choice(all_edges)
    sink_node = mut_edge[1]
    source_node = mut_edge[0]

    if sink_node == 'O':
        # CHANGED: canonical order of the same candidate set
        new_source = rn.choice(canon_nodes(set(g2.nodes()) - {source_node, sink_node, 'X', 'Y'}))  # choose a new input

    else:
        new_source = rn.choice(canon_nodes(set(g2.nodes()) - {'O', source_node, sink_node}))  # choose a new input

    new_edge = (new_source, sink_node)

    g2.remove_edge(*mut_edge)
    g2.add_edge(*new_edge)

    return g2, new_edge


def gen_compute_module(g3):
    """
    traverse the network g3 from Output node to external Input nodes, and returns the travesed graph (also refered as the computing module)
    """

    g2_c = nx.MultiDiGraph()  # this will store the computing module
    in_edge = list(g3.in_edges('O'))
    source_node = in_edge[0][0]

    g2_c.add_edges_from(in_edge)
    g2_c.add_nodes_from(['O', source_node])
    current_nodes = [source_node]  # this variable keeps track of the node for which you are determining the in-edges.
    nodes_done = []  # if you have already found the in-edges for a node, do not add nodes or edges again

    while (current_nodes != ['X'] and current_nodes != ['X', 'Y'] and current_nodes != ['Y'] and current_nodes != ['Y', 'X']):  # external inputs have no further in-edges

        all_edges = []  # keep track of all in-edges for the current_nodes
        all_nodes = []  # keep track of all source nodes corrosponding to the in-edges

        current_nodes = list(set(current_nodes))  # no need to store duplicate nodes, that is why taking set of the list

        for c_n in current_nodes:
            edges = list(g3.in_edges(c_n))
            nodes = list(g3.predecessors(c_n))
            all_nodes = list(set(all_nodes + nodes))
            if c_n not in nodes_done:
                all_edges = all_edges + edges
                nodes_done.append(c_n)

        current_nodes = list(set(all_nodes))
        g2_c.add_nodes_from(all_nodes)  # even if we happen to add duplicate nodes at this stage, networkx does not store duplicate nodes.
        g2_c.add_edges_from(all_edges)
    return g2_c


def calculate_fb(g10, fit, LF):
    """

    Inputs:
    - g10:a network for which we want to measure the fraction of beneficial mutations available per edge.
    - fit: fitness value of this network
    - LF: target logic function

    Output:
    - fb_list: list with fraction of beneficial mutations for each computing edge.
    - T_list: list; total number of allowed mutation for each computing edge.
    """

    g10_c = gen_compute_module(g10)  # get computing module
    cedges = canon_edges(g10_c.edges())  # CHANGED: canonical order (sets the order of fb_str / T_str)
    fb_list = []  # store fraction of beneficial mutations corrosponding to each edge
    T_list = []  # store number of total allowed mutations for each computing edge
    for c_edge in cedges:
        source_node = c_edge[0]
        sink_node = c_edge[1]

        all_nodes = set(g10.nodes())
        if sink_node == 'O':
            source_options = all_nodes - {sink_node, source_node, 'X', 'Y'}  # Match make_mut logic
        else:
            source_options = all_nodes - {sink_node, source_node, 'O'}  # Original logic

        mut_edge_options = [(source, sink_node) for source in source_options]  # possible choices for replacement edges
        b = 0  # beneficial
        d = 0  # deleterious
        n = 0  # neutral

        g10_copy = recreate_net(g10)  # work with a copy below, just to ensure we presever the original network info.

        for candidate_edge in mut_edge_options:

            g10_copy.remove_edge(*c_edge)  # remove edge
            g10_copy.add_edge(*candidate_edge)  # add edge, made mutation
            if nx.is_directed_acyclic_graph(g10_copy):
                mut_fit, _, _ = eval_fit(g10_copy, LF, candidate_edge)
                if mut_fit > fit:
                    b += 1
                if mut_fit < fit:
                    d += 1
                if mut_fit == fit:
                    n += 1

            # Revert irrepective of whether there is cycle or not
            g10_copy.remove_edge(*candidate_edge)
            g10_copy.add_edge(*c_edge)
        total = b + d + n
        fb = b / float(total)
        fb_list.append(fb)
        T_list.append(total)
    return fb_list, T_list


def eval_fit(g4, LF, n_edge):

    """
    g4: network for which fitness needs to be evaluated
    LF: target output, list of values corrosponding to input list 0,0  0,1  1,0,  1,1
    n_edge: new added edge during mutation process"""

    # find computing module
    g4_c = gen_compute_module(g4)

    if n_edge in g4_c.edges():
        mut_edge_type = 'C'
    else:
        mut_edge_type = 'NC'
        return 'same', len(g4_c.edges()), mut_edge_type

    inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]
    correct_ans = LF  # target
    network_ans = []

    i_l, nand_list, o = classify_node(g4_c.nodes())
    output_nand = list(g4_c.predecessors('O'))[0]

    f = 0

    for i in inputs:

        for n in nand_list:
            g4_c.nodes[n]["v"] = 'value'  # placeholder

        if i_l == ['X']:
            g4_c.nodes['X']["v"] = i[0]
        if i_l == ['Y']:
            g4_c.nodes['Y']["v"] = i[1]
        if i_l == ['X', 'Y'] or i_l == ['Y', 'X']:
            g4_c.nodes['X']['v'] = i[0]
            g4_c.nodes['Y']['v'] = i[1]

        while (g4_c.nodes[output_nand]['v'] == 'value'):  # run until the nand attached to output node is assigned a binary value

            for n in nand_list:

                if g4_c.nodes[n]['v'] == 'value':

                    input_edges = list(g4_c.in_edges(n))  # two edges for every gate
                    source_A = input_edges[0][0]
                    source_B = input_edges[1][0]

                    if g4_c.nodes[source_A]["v"] == 'value' or g4_c.nodes[source_B]["v"] == 'value':
                        continue  # cannot be determined right now

                    if g4_c.nodes[source_A]["v"] != 'value' and g4_c.nodes[source_B]["v"] != 'value':
                        g4_c.nodes[n]["v"] = int(not (g4_c.nodes[source_A]["v"] and g4_c.nodes[source_B]["v"]))

        network_ans.append(g4_c.nodes[output_nand]["v"])

    for i in range(0, 4):
        if correct_ans[i] == network_ans[i]:
            f = f + 0.25

    return f, len(g4_c.edges()), mut_edge_type
