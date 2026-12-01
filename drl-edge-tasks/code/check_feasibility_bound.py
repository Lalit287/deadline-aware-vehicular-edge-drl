#!/usr/bin/env python3
"""Exact check of the on-time ceiling quoted in the paper.

edge.py marks a task feasible when a greedy earliest-finish placement meets its deadline on an idle system.
Here every placement of the task's 1-4 subtasks on the 20 servers is enumerated (up to 20^4 = 160,000), so the
best possible completion time is exact. Output: results/paper/data/feasibility-bound.csv."""
import os
from pathlib import Path
import numpy as np
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import edge

def exact_best(d,t):
    K=len(t['sizes']);size=t['sizes'][0];up=d.upload_s(t,size);pr=d.proc_s(size);n=d.n
    A=np.stack([g.ravel() for g in np.meshgrid(*[np.arange(n)]*K,indexing='ij')],1)  # every placement
    arrive=np.cumsum(up[A],1);free=np.zeros((len(A),n));end=np.zeros(len(A));rows=np.arange(len(A))
    for k in range(K):  # subtasks reach their servers in upload order, so FIFO service follows this order
        j=A[:,k];fin=np.maximum(arrive[:,k],free[rows,j])+pr[j];free[rows,j]=fin;end=np.maximum(end,fin)
    return float(end.min())

if __name__=='__main__':
    cfg=edge.load_config();d=edge.Data.from_csv(cfg);parts=edge.split(d,cfg);E=[exact_best(d,t) for t in d.tasks]
    assert all(len(set(t['sizes']))==1 for t in d.tasks),'subtasks of a task are equal, so their order does not matter'
    rows=[]
    for name,idx in list(parts.items())+[('all',range(len(d.tasks)))]:
        idx=list(idx);g=[d.tasks[i]['feasible'] for i in idx];x=[E[i]<=d.tasks[i]['deadline_s'] for i in idx]
        rows.append(dict(split=name,tasks=len(idx),feasible_greedy_pct=100*float(np.mean(g)),feasible_exact_pct=100*float(np.mean(x)),
                         tasks_where_labels_differ=int(sum(a!=b for a,b in zip(g,x))),
                         tasks_where_greedy_time_is_not_optimal=int(sum(d.tasks[i]['idle_best_s']-E[i]>1e-12 for i in idx))))
    out=edge.STUDY/'results'/'paper'/'data'/'feasibility-bound.csv';edge.dump_csv(out,rows)
    for r in rows:print(r)
    print('written',out)
