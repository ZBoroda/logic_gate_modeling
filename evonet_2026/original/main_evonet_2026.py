#!/usr/bin/env python
# coding: utf-8


import sys
import numpy as np
import networkx as nx
from modules_evonet_2026 import *
from math import *
import random as rn


N = 10 #pop size
mu = 0.001 #mutation rate per network per edge
ns = int(sys.argv[1])   #network size argument 1
logicf  = str(sys.argv[2]) #target logic func, argument 2
LF = [int(x) for x in logicf] #convert logic func into a list



#Choose a starting network config.

g1 = nx.MultiDiGraph()
g1.add_nodes_from(['X', 'Y', 'O'])
for i in range(1, ns + 1):
        g1.add_nodes_from([i])
        e1 = ('X', i)
        e2 = ('Y', i)
        g1.add_edge(*e1)
        g1.add_edge(*e2)
e0  = (1, 'O')
g1.add_edge(*e0)


#alternate option for starting network config
"""
g1 = nx.MultiDiGraph()
g1.add_nodes_from(['X', 'Y', 'O', 1])
e1 = ('X', 1)
e2 = ('Y', 1)
g1.add_edge(*e1)
g1.add_edge(*e2)

for i in range(2, ns + 1):
	g1.add_nodes_from([i])
	e1 = (i-1, i)
	e2 = (i-1, i)
	g1.add_edge(*e1)
	g1.add_edge(*e2)

e0 = (ns, 'O')
g1.add_edge(*e0)
"""
	
f1, c, edge_type = eval_fit(g1 , LF, e0)  #eval fitness of the starting network config
fb_list, T_list = calculate_fb(g1,f1, LF) #calculate fraction of beneficial mutations available for each computing edge
T_str  = '-'.join(map(str, T_list))
fb_str = '-'.join(map(str, fb_list))

print ('Network Size', ns, 'Pop size', N, 'LogicF', str(LF), 'f',f1, 'T_str',T_str, 'fb_str', fb_str)
tprev = 0  #set timer to 0


while (f1 != 1): #run simulation until target func evolves or fitness reaches 1
        
            #Mutate network
            #print ('Mutating')

    	    rate = mu * N * (2*ns + 1) 
	    time_mut = tprev + np.random.exponential(1/rate) #time at which a mutation occurs
	    fate = 'U' #fate of mutation, initially set to unfixed as a placeholder
        
            mut_n, mut_edge =  rewire(g1)  #make mutation; mutn is the rewired network
        
            #evaluate fitness
            #print ('Eval fitness')
        
            f2, c_num, edge_type = eval_fit(mut_n,LF, mut_edge)  #returns fitness of the new network, number of computing edges in the new network, and if the mutated edge is computing or not 
	    
            if f2 == 'same':
		f2 = f1
	    
	    s = f2 - f1
        
            if s!=0:
                a = np.exp(-s)
                b = np.exp(-s*N)
                pfix = (1 - a)/(1 - b)
		if s > 0:
			type_mut = 'B'  #mut type beneficial
		if s < 0: 
			type_mut = 'D' #mut type deletrious
        
            if s == 0:
		type_mut = 'N'
                pfix = 1.0/N  #mutation type neutral
            
            random_val = rn.uniform(0,1)

            if random_val <= pfix: 
                g1 = mut_n #fix the new mutation, replaces the resident network with the new network
                f1 = f2   #new fitness
		fate = 'F'
           
            if fate == 'F' and f1 != 1:
				#can comment next three lines for popsize = 10 if fb calculation is skipped. 
	 			fb_list, T_list = calculate_fb(g1,f1, LF) #calculate fraction of beneficial mutations available for each computing edge
				T_str  = '-'.join(map(str, T_list))
    			fb_str = '-'.join(map(str, fb_list))            
            	print (str(time_mut) + '\t' + str(f2) + '\t' + type_mut + '\t' + fate + '\t' + str(c_num) + '\t'+ str(edge_type) + '\t' + str(fb_str) + '\t' + str(T_str)) 
	    if fate == 'U' or (fate == 'F' and f1 == 1): 
			print (str(time_mut) + '\t' + str(f2) + '\t' + type_mut + '\t' + fate + '\t' + str(c_num) + '\t'+ str(edge_type))
		
	    tprev = time_mut

#print out the network config of the most recent network. 
print ('Full Net:', mut_n.edges()) 
n_compute = gen_compute_module(mut_n)
print ('Comp Net:', n_compute.edges())
