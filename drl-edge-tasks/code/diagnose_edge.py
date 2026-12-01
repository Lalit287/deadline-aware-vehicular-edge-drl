#!/usr/bin/env python3
"""How the trained DDQN differs from the rules, at the headline load on the held-out test tasks.
Reruns the first test episodes (same seeds as edge.py) and records each decision against the
estimates every policy sees. Output: <results>/data/diagnosis.csv."""
import argparse, os
from pathlib import Path
import numpy as np
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import edge
from vcmn import Net

def diagnose(data,cfg,parts,policy,net,rate_index,episodes):
    rate=cfg['workload']['arrival_rate_sweep_per_s'][rate_index];acc=dict(feas=[],inf=[],cpu_f=[],cpu_i=[],eft=[],meets=[],util=[],waste=[])
    for e in range(episodes):
        s=edge.EdgeSim(data,cfg,parts['test'],rate,cfg['workload']['episode_s'],100_000+1000*rate_index+e,policy,net=net)
        choose=s.choose
        def spy(t,X,mask,fin,up,rec):  # note, for every decision, whether it was the earliest finish and whether it was estimated on time
            j=choose(t,X,mask,fin,up,rec);ids=np.flatnonzero(mask)
            acc['eft'].append(fin[j]<=fin[ids].min()+1e-12);acc['meets'].append((fin[j]<=rec['deadline'],bool((fin[ids]<=rec['deadline']).any())));return j
        s.choose=spy;s.run();m=s.summary();acc['util'].append(m['mean_server_utilisation']);acc['waste'].append(m['wasted_work_pct'])
        for r in s.records:
            f=data.tasks[r['task']]['feasible'];acc['feas' if f else 'inf'].append(r['outcome']=='on time')
            acc['cpu_f' if f else 'cpu_i'].extend(data.cpu[s.subs[x]['server']] for x in r['subs'])
    meets=np.array(acc['meets']);some=meets[:,1]
    return dict(policy=policy,arrival_rate_per_s=rate,episodes=episodes,on_time_pct_of_feasible_tasks=100*np.mean(acc['feas']),
                mean_cpu_mips_used_for_feasible_tasks=float(np.mean(acc['cpu_f'])),mean_cpu_mips_used_for_infeasible_tasks=float(np.mean(acc['cpu_i'])),
                decisions_choosing_earliest_finish_pct=100*float(np.mean(acc['eft'])),
                decisions_estimated_on_time_when_possible_pct=100*float(meets[some,0].mean()),
                decisions_with_no_server_estimated_on_time_pct=100*float((~some).mean()),
                mean_server_utilisation=float(np.mean(acc['util'])),wasted_work_pct=float(np.mean(acc['waste'])))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',default=str(edge.STUDY/'results'/'main'));p.add_argument('--episodes',type=int,default=3)
    a=p.parse_args();root=Path(a.results);cfg=edge.load_config(root/'data/config-used.json');data=edge.Data.from_csv(cfg);parts=edge.split(data,cfg)
    i=cfg['workload']['arrival_rate_sweep_per_s'].index(cfg['workload']['headline_arrival_rate_per_s']);out=[]
    for model in sorted(root.glob('models/edge-ddqn-seed-*.npz')):out.append(dict(diagnose(data,cfg,parts,'DDQN',Net.load(model),i,a.episodes),model_seed=int(model.stem.split('-')[-1])))
    for pol in ['Earliest finish + triage','Earliest finish','Deadline best-fit','Least loaded']:out.append(dict(diagnose(data,cfg,parts,pol,None,i,a.episodes),model_seed=''))
    edge.dump_csv(root/'data/diagnosis.csv',out)
    for r in out:print(f"{r['policy']:<26}{str(r['model_seed']):>3}  on time (feasible tasks) {r['on_time_pct_of_feasible_tasks']:5.1f}%  CPU used feasible/infeasible "
                       f"{r['mean_cpu_mips_used_for_feasible_tasks']:5.1f}/{r['mean_cpu_mips_used_for_infeasible_tasks']:5.1f} MIPS  earliest-finish choices {r['decisions_choosing_earliest_finish_pct']:5.1f}%  "
                       f"utilisation {100*r['mean_server_utilisation']:4.1f}%  wasted {r['wasted_work_pct']:4.1f}%")
