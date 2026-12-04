# -*- coding: utf-8 -*-
"""
Created on Fri Mar 13 09:30:44 2026

@author: nidaf
"""


import random as rn
import glob
import math
#import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import seaborn as sns
import pandas as pd
from scipy.stats import linregress

#We are measuring the following from the evolutionary runs: 
#time, 5 and 95 percentile
#mean total num of mutations, 5 and 95 percentile
#median total num of mutations, 5 and 95 percentile
#num. of fix, 5 and 95 percentile 
#and nonfix mutations, 5 and 95 percentile
#num. of non-fix types, 5 and 95 percentile
#num. of comp edges, std, 5 and 95 percentile
#fb mean, 5th/95th percentiles across simulation-level means, bootstrap std of mean
#For all of them, we might be interested in choosing a variable and a size and looking at its histogram. 



data_path = '/Volumes/Extreme SSD/network-evo/data/'
save_path = '/Volumes/Extreme SSD/network-evo/'
save_file = 'summary_NL_10_OR_vF4.csv'  #add pop size, start type and logic function

columns = [
    'size', 
    'LF',
    'nfile',
    'Np',
    'time_mean', 'time_p5', 'time_p95',
    'mut_mean', 'mut_median', 'mut_p5', 'mut_p95',
    'fix_mean', 'fix_p5', 'fix_p95',
    'Nfix_mean', 'Nfix_p5', 'Nfix_p95',
    'nonfix_ben_mean', 'nonfix_ben_p5', 'nonfix_ben_p95',
    'nonfix_del_mean', 'nonfix_del_p5', 'nonfix_del_p95',  # ← FIXED
    'nonfix_neu_mean', 'nonfix_neu_p5', 'nonfix_neu_p95',
    'c_edges_mean', 'c_edges_p5', 'c_edges_p95',
    'fb_mean', 'fb_p5', 'fb_p95', 'fb_std']

summary_table = pd.DataFrame(columns=columns)

#10000, non-layer, 0001
#net_size = [5, 10, 20, 40, 60, 80, 100, 200, 400, 600, 800, 1000]
#net_tag  = [10571543, 10571645, 10571646, 10571748, 10571850, 10571851, 10571953, 10572054, 10572156, 10572258, 10572360, 10572462]

#10000, layer, 0001
#net_size = [5, 11, 21, 41, 61, 81, 101, 201, 401, 601]
#net_tag  = [10577563, 10577564, 10577565, 10577667, 10577668, 10577770, 10577872, 10577873, 10577975, 10578177]

#random walk
#net_size = [5, 10, 50, 100, 200, 500, 1000]
#net_tag  = [10602988, 10602989, 10602990, 10602991, 10602992, 10602993, 10602994]

#pop 10, AND, non layer
#net_size = [5,        10,       20,       40,       60,       100,      200,      400,      600]
#net_tag  = [10543922, 10543923, 10543924, 10543925, 10543926, 10543927, 10543928, 10868322, 10868323]


# pop size = 10, target: 1001 (XNOR), start: non-layer
#net_size = [5,        20,       50,       100,      200,      500,      1000]
#net_tag  = [10560522, 10560624, 10560726, 10560828, 10560930, 10561031, 10561133]


# pop size = 10, target: 0111 (OR), start: non-layer
#net_size = [5,        20,       50,       100,      200,      500,      1000]
#net_tag  = [10556986, 10557088, 10557291, 10557393, 10557494, 10557596, 10557698]


# pop size = 10, target: 0111 (OR), start: non-layer, optimized runs for 5, 20, 100
net_size = [5,        20,       50,       100,      200,      500,      1000]
net_tag  = [10889346, 10889347, 10557291, 10889349, 10557494, 10557596, 10557698]


# pop size = 10, target: 1111 (TRUE / constant 1), start: non-layer
#net_size = [5,        20,       50,       100,      200,      500,      1000]
#net_tag  = [10563373, 10563375, 10563376, 10563379, 10563380, 10563384, 10563387]

# pop size = 10, target: 0010 (A AND NOT B), start: non-layer
#net_size = [5,        20,       50,       100,      200,      500,      1000]
#net_tag  = [10563194, 10563206, 10563211, 10563220, 10563226, 10563231, 10563235]

#pop size = 10, target AND, layer
#net_size = [5, 11, 21, 41, 61, 81, 101, 201, 401]#, 601]#, 801, 1001]
#net_tag  = [10597861, 10597862, 10597863, 10597864, 10597865, 10598194, 10598195, 10598196, 10598197]#, 10598198]#, 10598398, 10598399]

#Data Quality, append poor files to poor data
poor_data = []
for i in range(0,len(net_tag)): 
    
    counter  = 0
    #print (i, net_tag[i])
    #for f in glob.glob(data_path):
    #    print (f)
    
    for f in glob.glob(data_path + 'o_' +  str(net_tag[i]) + '*'): #individual simulation
    
        #print ('debug')
        f1 = open(f, 'r')
        #print (f)
        data = f1.readlines()
        f = f.split('o_')[1]
        
        #type 1: empty file
        if data == []:
            #print ('empty file')
            poor_data.append(f)
            counter = counter + 1
            print ('fail 1')
            continue
      
        
        restart_markers = [line for line in data if line.startswith("('Netwo")]
      
        # type 2: files that restart the sim
        if len(restart_markers) > 1:
            poor_data.append(f)
            counter += 1
            #print ('fail 2')
            continue

        # type 3: files where time is not increasing
        if len(restart_markers) == 1:
            times = [float(line.split('\t')[0]) for line in data[1:-2]]
            if not all(earlier < later for earlier, later in zip(times, times[1:])):
                poor_data.append(f)
                counter += 1
                print ('fail 3')
                continue
        #type 4:
        try:
            fit = float(data[-3].split('\t')[1])
            if fit != 1.0:
                #print('end fitness is not 1', fit, f, data[-3])
                poor_data.append(f)
                counter += 1
                #print ('fail 4')
                continue
        except (IndexError, ValueError):
            #print('could not parse final fitness', f)
            poor_data.append(f)
            #print ('fail 5')
            counter += 1
            continue
            
    print(counter, net_tag[i])


print ('Gathering stats')

for i in range(0,len(net_tag)): #for each network, obtain the mean & std of different variables
    
    good_data  = []
    for f in glob.glob(data_path + 'o_' +  str(net_tag[i]) + '*'):
        
        #print ('debug')
        if f.split('o_')[1]  in poor_data:
            continue
        else:
            good_data.append(f)
    
    if len(good_data) < 1:
        continue
  
    
    
    #Define empty arrays to store info from each simulation - we will use these arrays to define a stat per network size. 
    
    sim_time = []
    sim_mut = []
    sim_fix = []
    sim_nonfix = []
    sim_nonfix_ben = []
    sim_nonfix_del = []
    sim_nonfix_neu = []
    sim_num_comp = []
    sim_fb = []
    LF = ''
    Np = ''
    for f in good_data:    
        
            f1 = open(f, 'r')
            data = f1.readlines()
            info = data[0]
            func = ''.join(filter(str.isdigit, info[info.find('['):info.find(']')+1]))
            pop_size = int(info.split(',')[3].strip())
            if LF == '':
                LF = func
                print (LF,pop_size)    
            if Np == '':
                Np = pop_size
            data = data[1:-2]
            
            
            t = float(data[-1].split('\t')[0])
            sim_time.append(t)
            sim_mut.append(len(data))
            fb_this_sim = [1,0,1]  #initial fb for fig 3A initial condition, for AND target.
            c_edges_this_sim = [3]
            
            fix = 0 #counter for unfixed mutations in the  simulation
            nfix = 0 #counter for fixed mutations in the simulation
            n = 0 #counter for neutral mut (non-fixating)
            b = 0 #counter for ben mut (non fixating)
            d = 0 #counter for del mut (non fixating)
            
        
            for line in data:
                line = line.split('\t')
                mut_type = line[2]
                mut_fate = line[3]
                edge_type = line[5]
                
                if mut_fate == 'U':
                    nfix = nfix + 1
                    if mut_type == 'N':
                        n = n + 1
                    if mut_type == 'B':
                        b = b + 1
                    if mut_type == 'D':
                        d = d + 1
            
                
                if mut_fate == 'F':
                    fix = fix + 1
                    c_edges_this_sim.append(int(line[4]))
                    if len(line) >= 7:  
                        fb = [float(x) for x in line[6].split('-')]
                        fb_this_sim.extend(fb)
            sim_fb.append(np.mean(fb_this_sim))
            sim_num_comp.append(np.mean(c_edges_this_sim))
            sim_nonfix.append(nfix)
            sim_fix.append(fix)
            if nfix != 0:
                sim_nonfix_ben.append(b/nfix)
                sim_nonfix_del.append(d/nfix)
                sim_nonfix_neu.append(n/nfix)
                
                
    # Bootstrap the simulation-level fb means
    boot_means = []
    for _ in range(10000):
        boot_means.append(np.mean(np.random.choice(sim_fb, size=len(sim_fb), replace=True)))
    fb_mean = np.mean(sim_fb)
    fb_p5 = np.percentile(sim_fb, 5)
    fb_p95 = np.percentile(sim_fb, 95)
    fb_std = np.std(boot_means)
    
    new_row = pd.DataFrame([{
        'size': net_size[i],
        'LF': f"'{LF}",
        'Np': Np,
        'nfile': len(good_data),
        
        'time_mean': np.mean(sim_time),
        'time_p5':   np.percentile(sim_time, 5),
        'time_p95':  np.percentile(sim_time, 95),

        'mut_mean':        round(np.mean(sim_mut), 2),
        'mut_median':      round(np.median(sim_mut), 2),
        'mut_p5':          round(np.percentile(sim_mut, 5), 2),
        'mut_p95':         round(np.percentile(sim_mut, 95), 2),

        'fix_mean':        round(np.mean(sim_fix), 2),
        'fix_p5':          round(np.percentile(sim_fix, 5), 2),
        'fix_p95':         round(np.percentile(sim_fix, 95), 2),

        'Nfix_mean':       round(np.mean(sim_nonfix), 2),
        'Nfix_p5':         round(np.percentile(sim_nonfix, 5), 2),
        'Nfix_p95':        round(np.percentile(sim_nonfix, 95), 2),

        'nonfix_ben_mean': round(np.mean(sim_nonfix_ben), 2),
        'nonfix_ben_p5':   round(np.percentile(sim_nonfix_ben, 5), 2),
        'nonfix_ben_p95':  round(np.percentile(sim_nonfix_ben, 95), 2),

        'nonfix_del_mean': round(np.mean(sim_nonfix_del), 2),
        'nonfix_del_p5':   round(np.percentile(sim_nonfix_del, 5), 2),
        'nonfix_del_p95':  round(np.percentile(sim_nonfix_del, 95), 2),

        'nonfix_neu_mean': round(np.mean(sim_nonfix_neu), 2),
        'nonfix_neu_p5':   round(np.percentile(sim_nonfix_neu, 5), 2),
        'nonfix_neu_p95':  round(np.percentile(sim_nonfix_neu, 95), 2),

        'c_edges_mean':    round(np.mean(sim_num_comp), 2),
        'c_edges_p5':      round(np.percentile(sim_num_comp, 5), 2),
        'c_edges_p95':     round(np.percentile(sim_num_comp, 95), 2),

        'fb_mean':         round(fb_mean, 4),
        'fb_p5':           round(fb_p5, 4),
        'fb_p95':          round(fb_p95, 4),
        'fb_std':          round(fb_std, 4),
    }])

    summary_table = pd.concat([summary_table, new_row], ignore_index=True)

    
    # if net_size[i] in hist_net:
    #     max_len = max(len(sim_time), len(sim_mut), len(sim_fix), len(sim_nonfix),
    #               len(sim_nonfix_ben), len(sim_nonfix_del), len(sim_nonfix_neu),
    #               len(sim_num_comp), len(sim_fb))
    
    #     def pad(arr): return arr + [np.nan] * (max_len - len(arr))

    #     hist_df = pd.DataFrame({
    #        'sim_time': pad(sim_time),
    #        'sim_mut': pad(sim_mut),
    #        'sim_fix': pad(sim_fix),
    #        'sim_nonfix': pad(sim_nonfix),
    #        'sim_nonfix_ben': pad(sim_nonfix_ben),
    #        'sim_nonfix_del': pad(sim_nonfix_del),
    #        'sim_nonfix_neu': pad(sim_nonfix_neu),
    #        'sim_num_comp': pad(sim_num_comp),
    #        'sim_fb': pad(sim_fb)
    #        })
    
    #     hist_df.to_csv(save_path + f'netsize_{net_size[i]}_raw_data.csv', index=False)
    
summary_table.to_csv(save_path + save_file, index=False)  
        