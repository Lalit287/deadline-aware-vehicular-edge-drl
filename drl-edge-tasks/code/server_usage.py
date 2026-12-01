#!/usr/bin/env python3
"""Where each policy sends its work: share of subtasks per edge server at 50 tasks/s on the original test split,
same test episodes as paper.py. The proposed agent uses its 5 trained seeds (results/paper/agents/ddqn/models).
Output: results/paper/data/server-usage.csv."""
import os
from multiprocessing import Pool
from pathlib import Path
import numpy as np
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import edge
from paper import load_model

POLICIES=['Earliest finish','Earliest finish + triage','Least loaded']
_W={}
def _init(cfg):_W['data']=edge.Data.from_csv(cfg);_W['cfg']=cfg

def _job(args):
    label,policy,model=args;data,cfg=_W['data'],_W['cfg'];parts=edge.split(data,cfg);w=cfg['workload']
    i=w['arrival_rate_sweep_per_s'].index(w['headline_arrival_rate_per_s']);net=load_model(model) if model else None;count=np.zeros(data.n)
    for e in range(cfg['evaluation']['test_episodes_per_rate']):
        count+=edge.EdgeSim(data,cfg,parts['test'],w['headline_arrival_rate_per_s'],w['episode_s'],100_000+1000*i+e,'DDQN' if net else policy,net=net).run().count
    return label,count

if __name__=='__main__':
    cfg=edge.load_config();data=edge.Data.from_csv(cfg)
    models=sorted(str(p) for p in (edge.STUDY/'results'/'paper'/'agents'/'ddqn'/'models').glob('*.npz'))
    jobs=[('Double DQN (ours)',None,m) for m in models]+[(p,p,None) for p in POLICIES]
    tot={}
    with Pool(8,initializer=_init,initargs=(cfg,)) as pool:
        for label,c in pool.imap_unordered(_job,jobs):tot[label]=tot.get(label,0)+c
    rows=[]
    for label,c in tot.items():
        share=100*c/c.sum()
        rows+=[dict(policy=label,server=j,site=int(data.loc[j]),cpu_mips=float(data.cpu[j]),share_pct=float(share[j])) for j in range(data.n)]
    out=edge.STUDY/'results'/'paper'/'data'/'server-usage.csv';edge.dump_csv(out,sorted(rows,key=lambda r:(r['policy'],r['server'])))
    for label,c in tot.items():
        s=100*c/c.sum();top=np.argsort(-data.cpu)[:2]
        print(f'{label:<26} two fastest servers: {s[top].sum():.1f}%   servers used >1%: {(s>1).sum()}')
    print('written',out)
