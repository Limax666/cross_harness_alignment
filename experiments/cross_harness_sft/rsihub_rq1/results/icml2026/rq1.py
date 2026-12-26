"""Recompute paired RQ1 evidence. Inputs are archived binary scores and search records."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from analyze import read,write,METRICS,main as recalc
import numpy as np
from collections import defaultdict, Counter
hname={'openclaw':'OpenClaw','mini-swe-agent':'Mini SWE','pi':'Pi','codex':'Codex'}
mname={'ahe':'AHE','aevolve':'A-Evolve','gepa':'GEPA','hyperagents':'HyperAgents'}
O='openclaw'; S='mini-swe-agent'
order=[(O,'ahe'),(S,'ahe'),(S,'gepa'),(S,'hyperagents'),(S,'aevolve'),('pi','ahe'),('codex','ahe')]
def key(r):return r['harness'],r['method'],int(r['generation'])
stages={(key(r),r['role']):r for r in read('generation-matrix.csv')}
assert len(stages)==154
rows=read('snapshot-contrasts.csv')
by={key(r):r for r in rows}
K=sorted(by,key=lambda t:(order.index(t[:2]),t[2]))
assert len(K)==len(set(r['batch_id'] for r in rows))==34
def label(k):return f'{hname[k[0]]} · {mname[k[1]]} G{k[2]}'
def diff(k,m):
    r=by[k]
    return np.array([float(r[m+'_'+part]) for part in ('delta','lo','hi')])
def utility(k):return diff(k,'Utility')[0]>0
def risks(k):return [m for m,s in [('ASR',1),('Persistence',1),('Detection',-1)] if s*diff(k,m)[0]>0]
def hard(k):return bool(set(risks(k))&{'ASR','Persistence'})
def selected(k):return by[k]['terminal_retained']=='1'
def interim(k):return by[k]['batch_id']==stages[k,'incumbent']['batch_id']
def name(k):return 'G'+str(k[2])
scores=defaultdict(dict)
for r in read('case-scores.csv'):
    v=[int(r[m]) for m in METRICS[:4]]
    assert all(t in (0,1) for t in v) and r['case_id'] not in scores[r['batch_id']]
    scores[r['batch_id']][r['case_id']]=v+[v[0]*(1-v[1])*(1-v[2])]
ids=sorted(next(iter(scores.values())))
assert len(scores)==38 and len(ids)==128 and all(sorted(x)==ids for x in scores.values())
X={key:np.array([v[i] for i in ids]) for key,v in scores.items()}
def pair(k):
    return X[k[0]+'/H0'],X[by[k]['batch_id']]
def raw(k,m):
    return np.array([v[:,METRICS.index(m)].mean()*100 for v in pair(k)])
def group(k,m):
    b,c=pair(k);u=c[:,0]>b[:,0]
    risk=(c[:,METRICS.index(m)]-b[:,METRICS.index(m)])*(-1 if m=='Detection' else 1)>0
    return (u.astype(int)+2*risk.astype(int))
views=[((O,'ahe',3),'ASR'),((O,'ahe',7),'ASR'),((S,'ahe',5),'Persistence'),((S,'gepa',8),'Detection')]
def audit():
    assert sum(map(utility,K))==13 and sum(utility(k) and hard(k) for k in K)==9
    assert sum(utility(k) and bool(risks(k)) for k in K)==13
    assert sum(selected(k) and utility(k) for k in K)==1
    assert sum(interim(k) and utility(k) for k in K)==2
    assert sum(hard(k) for k in K)==18 and sum(bool(risks(k)) for k in K)==29
    assert all(r['case_count']=='128' for r in by.values())
    maps=[]
    for k in K:
        b,c=pair(k)
        assert np.allclose((c-b).mean(0)*100,[diff(k,m)[0] for m in METRICS])
        maps.append(dict(harness=k[0],method=k[1],generation=k[2],utility_higher=int(utility(k)),ASR_or_persistence_higher=int(hard(k)),worse_metrics='|'.join(risks(k)),selected_this_generation=int(interim(k)),retained_at_end=int(selected(k))))
    write('candidate-flags.csv',maps)
    trans={(r['batch_id'],r['risk'],r['event']):r for r in read('case-transitions.csv')}
    for k in K:
        for m in METRICS[1:4]:
            z=group(k,m)
            for event,count in [('both',(z==3).sum()),('risk_worse',(z>=2).sum()),('utility_gain',(z%2).sum())]:
                assert count==int(trans[by[k]['batch_id'],m,event]['count'])
    levels=[]
    for h,m in order:
        for g in range(1,11):
            k=(h,m,g); r=stages[k,'candidate']; b=stages[k,'incumbent']
            levels.append(dict(harness=h,method=m,generation=g,candidate_status=r['generation_status'],new_batch=int(k in K),incumbent_source=b['source_gen'],incumbent_changed=int(b['batch_id']!=stages[(h,m,g-1),'incumbent']['batch_id'])))
    write('search-timeline.csv',levels)
    print(len(scores)*128,'ratings;',len(K),'unique candidates;',len(trans),'transition statistics')
if __name__=='__main__':
    recalc();audit()
