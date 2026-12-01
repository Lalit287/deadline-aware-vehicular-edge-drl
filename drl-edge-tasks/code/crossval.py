#!/usr/bin/env python3
"""Five-fold cross-validation of the proposed Double DQN against the rule-based policies (paper revision).

The 500 tasks are split into 5 folds of 100. For fold f, fold f is the test set, 75 of the remaining tasks
(the same validation size as the main study) select the checkpoint, and the other 325 train the agent, with
5 seeds per fold. Every task is therefore tested exactly once. Test episodes use the same seeds as paper.py.
Output: results/crossval/data/*.csv (and the trained models under results/crossval/fold-*/models)."""
import argparse, os, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import edge
from edge import BASELINES, Data, EdgeSim
from check_feasibility_bound import exact_best
from vcmn import Net

FOLDS=5
SEEDS=[1,2,3,4,5]
DD='Double DQN (ours)'

def fold_parts(data,cfg,f):
    order=np.random.default_rng(cfg['dataset']['split_seed']).permutation(len(data.tasks))
    folds=np.array_split(order,FOLDS);test=folds[f]
    rest=np.random.default_rng([cfg['dataset']['split_seed'],f]).permutation(np.concatenate([folds[g] for g in range(FOLDS) if g!=f]))
    nval=int(round(cfg['dataset']['split_fractions'][1]*len(order)))
    parts=dict(train=sorted(rest[nval:].tolist()),validation=sorted(rest[:nval].tolist()),test=sorted(test.tolist()))
    assert not (set(parts['train'])&set(parts['validation']) or set(parts['train'])&set(parts['test']) or set(parts['validation'])&set(parts['test']))
    return parts

_W={}
def _init(cfg):_W['data']=Data.from_csv(cfg);_W['cfg']=cfg

def _train(job):
    f,seed,out=job;data,cfg=_W['data'],_W['cfg'];out=Path(out);(out/'models').mkdir(parents=True,exist_ok=True);t0=time.time()
    rows,vals=edge.train(seed,data,cfg,fold_parts(data,cfg,f),out,log=lambda m:None)
    for r in rows+vals:r['fold']=f
    return f,seed,rows,vals,time.time()-t0

def _evaluate(job):
    f,label,policy,model,i,episodes=job;data,cfg=_W['data'],_W['cfg'];parts=fold_parts(data,cfg,f);w=cfg['workload']
    rate=w['arrival_rate_sweep_per_s'][i];net=Net.load(model) if model else None;seed=int(Path(model).stem.split('-')[-1]) if model else '';rows=[]
    for e in range(episodes):
        m=EdgeSim(data,cfg,parts['test'],rate,w['episode_s'],100_000+1000*i+e,'DDQN' if net else policy,net=net).run().summary()
        rows.append(dict(fold=f,policy=label,model_seed=seed,arrival_rate_per_s=rate,episode=100*f+e,**m))  # episode id unique across folds
    return rows

def run(args):
    cfg=edge.load_config();out=Path(args.output);(out/'data').mkdir(parents=True,exist_ok=True)
    if args.quick:
        cfg['ddqn'].update(training_episodes=4,training_episode_s=8.,checkpoints=2,validation_episodes_per_rate=1,warmup_steps=200);cfg['workload']['episode_s']=8.
    seeds=SEEDS[:2] if args.quick else SEEDS;folds=range(2) if args.quick else range(FOLDS);eps=2 if args.quick else cfg['evaluation']['test_episodes_per_rate']
    reps=cfg['evaluation']['bootstrap_reps'];data=Data.from_csv(cfg);t0=time.time()
    tested=sorted(i for f in range(FOLDS) for i in fold_parts(data,cfg,f)['test']);assert tested==list(range(len(data.tasks))),'every task tested once'
    E=[exact_best(data,t) for t in data.tasks]
    fold_info=[dict(fold=f,**{f'{k}_tasks':len(v) for k,v in fold_parts(data,cfg,f).items()},
                    test_feasible_pct=100*float(np.mean([E[i]<=data.tasks[i]['deadline_s'] for i in fold_parts(data,cfg,f)['test']]))) for f in range(FOLDS)]
    edge.dump_csv(out/'data/folds.csv',fold_info)
    with Pool(args.workers,initializer=_init,initargs=(cfg,)) as pool:
        tr=[];va=[]
        for f,s,rows,vals,dt in pool.imap_unordered(_train,[(f,s,str(out/f'fold-{f}')) for f in folds for s in seeds]):
            tr+=rows;va+=vals;print(f'trained fold {f} seed {s} in {dt:.0f}s ({time.time()-t0:.0f}s elapsed)',flush=True)
        edge.dump_csv(out/'data/training.csv',sorted(tr,key=lambda r:(r['fold'],r['seed'],r['episode'])))
        edge.dump_csv(out/'data/validation.csv',sorted(va,key=lambda r:(r['fold'],r['seed'],r['episode'])))
        rates=range(len(cfg['workload']['arrival_rate_sweep_per_s']));jobs=[]
        for f in folds:
            jobs+=[(f,p,p,None,i,eps) for p in BASELINES for i in rates]
            jobs+=[(f,DD,None,str(m),i,eps) for m in sorted((out/f'fold-{f}'/'models').glob('*.npz')) for i in rates]
        rows=[]
        for k,r in enumerate(pool.imap_unordered(_evaluate,jobs),1):
            rows+=r
            if k%50==0:print(f'evaluated {k}/{len(jobs)} jobs ({time.time()-t0:.0f}s elapsed)',flush=True)
    rows.sort(key=lambda r:(r['fold'],r['policy'],str(r['model_seed']),r['arrival_rate_per_s'],r['episode']))
    edge.dump_csv(out/'data/test-episodes.csv',rows)
    strip=lambda R:[{k:v for k,v in r.items() if k!='fold'} for r in R]
    S=edge.summarize(strip(rows),reps);edge.dump_csv(out/'data/summary.csv',S)  # pooled over all folds: 5 x 10 episodes per rate
    allrates=cfg['workload']['arrival_rate_sweep_per_s']
    pairs=[edge.paired(strip(rows),DD,b,r,'success_pct',reps) for r in allrates for b in BASELINES]
    edge.dump_csv(out/'data/paired-differences.csv',pairs)
    per_fold=[];per_fold_gain=[]
    for f in folds:
        R=strip([r for r in rows if r['fold']==f])
        per_fold+=[dict(fold=f,**x) for x in edge.summarize(R,reps) if x['metric']=='success_pct']
        per_fold_gain+=[dict(fold=f,**edge.paired(R,DD,'Earliest finish',r,'success_pct',reps)) for r in allrates]
    edge.dump_csv(out/'data/per-fold-summary.csv',per_fold);edge.dump_csv(out/'data/per-fold-gain.csv',per_fold_gain)
    M={(s['policy'],s['arrival_rate_per_s'],s['metric']):s for s in S}
    print('\nFive-fold cross-validation, on-time % over all 500 tasks (mean [95% CI])')
    for p in [DD,'Earliest finish','Earliest finish + triage','Deadline best-fit','Least loaded']:
        print(f'  {p:<26}'+'  '.join(f"{r:>3}: {M[(p,r,'success_pct')]['mean']:.1f}" for r in allrates))
    for x in pairs:
        if x['versus']=='Earliest finish':print(f"  DDQN - EFT at {x['arrival_rate_per_s']:>3}: {x['mean_difference']:+.2f} [{x['ci_low']:+.2f}, {x['ci_high']:+.2f}]")
    for i in fold_info:print(f"  fold {i['fold']}: test feasible {i['test_feasible_pct']:.1f}%")
    for r in per_fold_gain:
        if r['arrival_rate_per_s']==50:print(f"  fold {r['fold']} gain at 50: {r['mean_difference']:+.2f}")

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output',default=str(edge.STUDY/'results'/'crossval'));p.add_argument('--workers',type=int,default=10)
    p.add_argument('--quick',action='store_true');run(p.parse_args())
