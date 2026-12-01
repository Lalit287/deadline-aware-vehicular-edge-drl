#!/usr/bin/env python3
"""Descriptive statistics of the EdgeSim dataset for the paper (Table I). Units as confirmed by the mentor:
sizes in megabits, deadlines in milliseconds, bandwidth in Mbps, server speed in MIPS.
Output: results/paper/data/dataset-stats.csv."""
import os
import numpy as np
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import edge

if __name__=='__main__':
    cfg=edge.load_config();d=edge.Data.from_csv(cfg);T=d.tasks
    def row(name,unit,v):
        v=np.asarray(v,float);return dict(quantity=name,unit=unit,count=len(v),min=v.min(),median=float(np.median(v)),mean=v.mean(),max=v.max())
    rows=[row('task size','Mb',[t['size'] for t in T]),row('deadline','ms',[1000*t['deadline_s'] for t in T]),
          row('subtasks per task','',[len(t['sizes']) for t in T]),row('server speed','MIPS',d.cpu),row('server bandwidth','Mbps',d.ul),
          row('server memory','',d.mem),row('node uplink bandwidth','Mbps',list(d.dev_ul.values())),
          row('best completion on an idle system','ms',[1000*t['idle_best_s'] for t in T])]
    counts=np.bincount([len(t['sizes']) for t in T]);mobile=sum(t['mobility']=='mobile' for t in T)
    rows.append(dict(quantity='tasks with 1/2/3/4 subtasks',unit='',count=len(T),min='',median='',mean='',max='/'.join(str(c) for c in counts[1:])))
    rows.append(dict(quantity='task records from moving nodes',unit='',count=len(T),min='',median='',mean='',max=mobile))
    rows.append(dict(quantity='servers per site',unit='',count=d.n,min='',median='',mean='',max='/'.join(str(c) for c in np.bincount(d.loc))))
    out=edge.STUDY/'results'/'paper'/'data'/'dataset-stats.csv';edge.dump_csv(out,rows)
    for r in rows:print({k:(round(v,2) if isinstance(v,float) else v) for k,v in r.items()})
    print('written',out)
