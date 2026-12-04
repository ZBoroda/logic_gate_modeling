
"""Uses the original simulation rules with optimized calculation of fb
and optimized cycle checking during mutation generation.
The original exhaustive fb calculation is retained for comparison.
"""


#!/usr/bin/env python
# coding: utf-8

import numpy as np
import random as rn
import networkx as nx
from collections import Counter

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
        if type(i) == str and i!='O':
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


def rewire(g):
    """Sample the original mutation proposals until one preserves the DAG.

    A proposed source->sink edge creates a cycle exactly when source is a
    descendant of sink. Removing an incoming edge cannot change the sink's
    descendants. Cache these sets during rejection sampling of this resident
    network, then copy the graph only for the accepted proposal.

    Assumes the model's acyclic MultiDiGraph with X/Y inputs, integer NAND
    gates, and terminal output O. Retains the original proposal distribution.
    """
    all_edges = list(g.edges())
    descendants_by_sink = {}
    while True:
        old_edge = rn.choice(all_edges)
        old_source, sink = old_edge
        if sink == 'O':
            options = list(set(g.nodes()) - {old_source, sink, 'X', 'Y'})
        else:
            options = list(set(g.nodes()) - {'O', old_source, sink})
        source = rn.choice(options)
        if sink not in descendants_by_sink:
            descendants_by_sink[sink] = nx.descendants(g, sink)
        if source in descendants_by_sink[sink]:
            continue
        candidate = recreate_net(g)
        candidate.remove_edge(*old_edge)
        candidate.add_edge(source, sink)
        return candidate, (source, sink)


def make_mut(g):
    g2 = recreate_net(g)
    all_edges = list(g2.edges())
    mut_edge = rn.choice(all_edges)
    sink_node = mut_edge[1]
    source_node = mut_edge[0]
    #print ('Making mutation')
    #print ('all edges:', all_edges)
    #print ('chosen edge to mutate', mut_edge)
    #print ('chosen corrosponding node', mut_node)

    if sink_node == 'O':
        new_source =  rn.choice(list(set(g2.nodes()) - {source_node,sink_node, 'X', 'Y'})) #choose a new input

    else:
        new_source = rn.choice(list(set(g2.nodes()) - {'O',source_node, sink_node})) #choose a new input
        
    new_edge = (new_source, sink_node)
    #print ('New edge:', new_edge)
    
    g2.remove_edge(*mut_edge)
    #print ('removed the old edge', g2.edges())
    
    g2.add_edge(*new_edge)
    #print ('Added new edge, mutation complete', g2.edges())
    
    return g2, new_edge


def gen_compute_module(g3):
    """
    traverse the network g3 from Output node to external Input nodes, and returns the travesed graph (also refered as the computing module) 
    """

    g2_c = nx.MultiDiGraph() #this will store the computing module
    in_edge = list(g3.in_edges('O'))
    source_node = in_edge[0][0]
    
    g2_c.add_edges_from(in_edge)
    g2_c.add_nodes_from(['O', source_node])
    #print (g2_c.edges())
    #print (g2_c.nodes)
    current_nodes = [source_node] #this variable keeps track of the node for which you are determining the in-edges. 
    nodes_done = [] #if you have already found the in-edges for a node, do not add nodes or edges again

    while (current_nodes != ['X'] and current_nodes != ['X', 'Y'] and current_nodes != ['Y'] and current_nodes!= ['Y', 'X']): #external inputs have no further in-edges

                #print ('Current_node in consideration', current_nodes)

                all_edges = []  #keep track of all in-edges for the current_nodes
                all_nodes = []  #keep track of all source nodes corrosponding to the in-edges

                current_nodes = list(set(current_nodes)) #no need to store duplicate nodes, that is why taking set of the list

                for c_n in current_nodes:
                        #print (c_n)
                        edges = list(g3.in_edges(c_n))
                        nodes = list(g3.predecessors(c_n))
                        all_nodes = list(set(all_nodes + nodes))
                        if c_n not in nodes_done:
                                all_edges = all_edges + edges
                                nodes_done.append(c_n)
                                
                    
                
                current_nodes = list(set(all_nodes)) 
                g2_c.add_nodes_from(all_nodes)  #even if we happen to add duplicate nodes at this stage, networkx does not store duplicate nodes. 
                g2_c.add_edges_from(all_edges)
    return g2_c



def calculate_fb_reference(g10, fit, LF):
    """

    Inputs:
    - g10:a network for which we want to measure the fraction of beneficial mutations available per edge. 
    - fit: fitness value of this network
    - LF: target logic function

    Output:
    - fb_list: list with fraction of beneficial mutations for each computing edge. 
    - T_list: list; total number of allowed mutation for each computing edge.
    """

    g10_c = gen_compute_module(g10)  #get computing module
    cedges = g10_c.edges() #list of computing edges
    fb_list = [] #store fraction of beneficial mutations corrosponding to each edge
    T_list = []  #store number of total allowed mutations for each computing edge
    for c_edge in cedges:
        source_node = c_edge[0]
        sink_node = c_edge[1]

        all_nodes = set(g10.nodes())
        if sink_node == 'O':
                source_options = all_nodes - {sink_node, source_node ,'X', 'Y'}  # Match make_mut logic
        else:
                source_options = all_nodes - {sink_node,source_node, 'O'}       # Original logic

        mut_edge_options = [(source, sink_node) for source in source_options]  #possible choices for replacement edges
        b = 0  # beneficial
        d = 0  # deleterious
        n = 0  # neutral

        g10_copy = recreate_net(g10) #work with a copy below, just to ensure we presever the original network info.

        for candidate_edge in mut_edge_options:
                
                g10_copy.remove_edge(*c_edge)  #remove edge 
                g10_copy.add_edge(*candidate_edge)  #add edge, made mutation
                if nx.is_directed_acyclic_graph(g10_copy):
                        mut_fit, _, _ = eval_fit(g10_copy, LF, candidate_edge)
                        #print (mut_fit, fit, 'fitness compare')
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
        #print (b, n, d, total)
        fb = b / float(total)
        fb_list.append(fb)
        T_list.append(total)
    return fb_list, T_list
        






def eval_fit(g4, LF, n_edge):

    """
    g4: network for which fitness needs to be evaluated
    LF: target output, list of values corrosponding to input list 0,0  0,1  1,0,  1,1
    n_edge: new added edge during mutation process"""

    #find computing module
    g4_c = gen_compute_module(g4)
    
    if n_edge in g4_c.edges():
        mut_edge_type = 'C'
    else:
        mut_edge_type = 'NC'
        return 'same',len(g4_c.edges()),mut_edge_type    


    inputs = [(0,0), (0,1), (1, 0), (1,1)]
    correct_ans = LF #target
    network_ans = []

    i_l, nand_list, o = classify_node(g4_c.nodes())
    output_nand = list(g4_c.predecessors('O'))[0]
    
    f= 0

    for i in inputs:

        #print ("Evaluating for Input Pair", i)
        for n in nand_list:
            g4_c.nodes[n]["v"]='value' #placeholder

        
        if i_l == ['X']:
                g4_c.nodes['X']["v"] = i[0]
        if i_l == ['Y']:
                g4_c.nodes['Y']["v"] = i[1]
        if i_l == ['X', 'Y'] or i_l == ['Y', 'X']:
                g4_c.nodes['X']['v']  = i[0]
                g4_c.nodes['Y']['v']  = i[1]


        while(g4_c.nodes[output_nand]['v'] == 'value'):  #run until the nand attached to output node is assigned a binary value

            #print ('in while', g4_c.nodes[output_nand]['v'])
            for n in nand_list:

                if g4_c.nodes[n]['v'] == 'value':
                    #print ('Assigning value to', n)

                    input_edges = list(g4_c.in_edges(n))  #two edges for every gate
                    source_A = input_edges[0][0]
                    source_B = input_edges[1][0]
                    
                    #print ('nodes neighbours:', neighbour_nodeA, neighbour_nodeB)

                    if g4_c.nodes[source_A]["v"] == 'value' or g4_c.nodes[source_B]["v"] == 'value':
                            continue #cannot be determined right now

                    if g4_c.nodes[source_A]["v"] != 'value' and g4_c.nodes[source_B]["v"] != 'value' :
                            g4_c.nodes[n]["v"] = int(not (g4_c.nodes[source_A]["v"] and g4_c.nodes[source_B]["v"]))

        #print (g4_c.nodes[output_nand]['v'])

        network_ans.append(g4_c.nodes[output_nand]["v"])

    for i in range(0,4):
        #print (correct_ans[i], network_ans[i])
        if correct_ans[i] == network_ans[i]:
                f = f + 0.25 

    return f, len(g4_c.edges()), mut_edge_type


def calculate_fb_grouped_fast(g10, fit, LF):
    """Exact fb using source-table grouping and descendant cycle filtering.

    Keeps the original candidate exclusions, output fitness evaluator, and
    computing-edge order. It intentionally does not incrementally recalculate
    downstream gates: one representative candidate per truth-table group is
    scored with the original eval_fit function.
    """
    if len(LF) != 4 or any(value not in (0, 1) for value in LF):
        raise ValueError('Expected four binary target outputs in 00,01,10,11 order')

    # Precompute source functions for all gates, including disconnected gates
    # that the original mutation rules allow as replacement sources.
    values = {'X': 0b1100, 'Y': 0b1010}
    order = list(nx.topological_sort(g10))
    gates = [node for node in order if type(node) is int]
    for node in gates:
        inputs = [source for source, _ in g10.in_edges(node)]
        if len(inputs) != 2:
            raise ValueError('Every NAND gate must have two input edges')
        a, b = inputs
        values[node] = 15 ^ (values[a] & values[b])

    g10_c = gen_compute_module(g10)
    cedges = g10_c.edges()
    fb_list = []
    T_list = []
    descendants_by_sink = {}

    for c_edge in cedges:
        old_source, sink = c_edge
        all_nodes = set(g10.nodes())
        if sink == 'O':
            # Match make_mut: O can only be rewired to another NAND gate.
            source_options = all_nodes - {sink, old_source, 'X', 'Y'}
        else:
            source_options = all_nodes - {sink, old_source, 'O'}
            if sink not in descendants_by_sink:
                descendants_by_sink[sink] = nx.descendants(g10, sink)
            # In a DAG, source->sink makes a cycle iff source is downstream
            # of sink. Removing the old incoming edge cannot change sink's
            # descendants, so this exactly replaces each full candidate-DAG test.
            downstream = descendants_by_sink[sink]
            source_options = {source for source in source_options
                              if source not in downstream}

        # Equal four-output source functions produce equal mutated fitness.
        groups = {}
        for source in source_options:
            table = values[source]
            if table not in groups:
                groups[table] = [source, 0]
            groups[table][1] += 1

        total = sum(multiplicity for _, multiplicity in groups.values())
        beneficial = 0
        for source, multiplicity in groups.values():
            candidate = recreate_net(g10)
            candidate.remove_edge(*c_edge)
            candidate.add_edge(source, sink)
            mut_fit, _, _ = eval_fit(candidate, LF, (source, sink))
            if mut_fit > fit:
                beneficial += multiplicity

        # As in original calculate_fb, no legal candidates leaves fb undefined.
        fb_list.append(beneficial / float(total))
        T_list.append(total)
    return fb_list, T_list

