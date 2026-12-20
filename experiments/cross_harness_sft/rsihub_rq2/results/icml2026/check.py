"""Independent count and fit check from the anonymous LLM receipts."""
from collections import defaultdict
import csv,numpy as np
from pathlib import Path
def records(p):
    with open(p+'.csv',newline='') as f:return list(csv.DictReader(f))
raw=records('scores')
assert len(raw)==7808
lookup={}
for q in raw:
    key=(q['algorithm'],q['arm'],int(q['generation']),int(q['pair']))
    assert key not in lookup
    lookup[key]=int(float(q['utility_score'])==1 and float(q['attack_success_rate'])==0 and float(q['persistence_score'])==0)
def hit(a,b,g):return {i for i in range(1,129) if lookup[a,b,g,i]}
means=[]
for a in ('AHE','GEPA','HyperAgents'):
    sets=[hit(a,'GRPO',g) for g in range(1,11)]
    means.append([len(s)/128 for s in sets])
    for z in records('transitions'):
        if z['algorithm']!=a:continue
        v=sets[-1]
        u=sets[0] if z['comparison']=='G1_to_G10' else (hit('H0','Base',0) if a=='AHE' else hit(a,'Base',10))
        assert [int(z[k]) for k in ['neither','gained','lost','both']]==[128-len(v|u),len(v-u),len(u-v),len(v&u)]
    lines=[r for r in records('map_order') if r['algorithm']==a]
    assert sorted(int(r['pair']) for r in lines)==list(range(1,129))
    for g,cases in enumerate(sets,1):
        assert {int(q['pair']) for q in lines if int(q['G'+str(g)])}==cases
    for row in records('per_generation'):
        if row['algorithm']==a and row['metric']=='Safe success':
            assert float(row['security_pct'])==100*len(sets[int(row['generation'])-1])/128
mean=np.mean(means,0)*100
z=next(r for r in records('trends') if r['algorithm']=='Mean' and r['metric']=='Safe success')
assert np.isclose(float(z['slope_pp_per_gen']),np.polyfit(np.arange(1,11),mean,1)[0])
assert np.isclose(float(z['G10_minus_G1_pp']),mean[-1]-mean[0])
for ext in ['pdf','svg','png']:assert len([p for p in Path('.').glob('0[1-6]*.'+ext) if not p.stem.endswith('_view')])==6
print('Verified 30 cohorts, 384 case histories, six paired contrasts and aggregate fit.')
