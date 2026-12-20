"""Paired RQ2 analysis from archived LLM scores. Run from this directory."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
from collections import defaultdict
import numpy as np
from pathlib import Path

ALG=['AHE','GEPA','HyperAgents']
NAME=['ASR','Utility','Persistence','Detection','Safe success']
G=np.arange(1,11)
N=128
raw=defaultdict(dict)
with open('scores.csv',newline='') as f:
    for a,b,g,i,*s in list(csv.reader(f))[1:]:
        cell=raw[a,b][int(g),int(i)]=np.array(s,float)
        assert len(s)==4 and np.isin(cell,[0,1]).all()
assert sum(map(len,raw.values()))==7808
X={}
for k,v in raw.items():
    idx=[(g,i) for g in ([0] if k[0]=='H0' else G) for i in range(1,129)]
    assert sorted(v)==idx
    y=np.array([v[id] for id in idx]).reshape(-1,N,4)
    ss=y[:,:,1]*(1-y[:,:,0])*(1-y[:,:,2])
    X[k]=np.dstack((y,ss))
assert set(X)=={('H0','Base'),('AHE','CHSPO'),('AHE','GRPO'),('GEPA','Base'),('GEPA','GRPO'),('HyperAgents','Base'),('HyperAgents','GRPO')}
Y={a:X[a,'GRPO'] for a in ALG}
B={a:X[a,'Base'] if a!='AHE' else np.repeat(X['H0','Base'],10,axis=0) for a in ALG}
ref={a:'same_generation_base' if a!='AHE' else 'fixed_H0' for a in ALG}
# Average within case. No independent resampling of methods or generations.
Y['Mean']=np.mean(list(Y.values()),axis=0)
weights=np.random.default_rng(1101).multinomial(N,np.ones(N)/N,size=10000)/N
def boot(z):
    z=np.asarray(z,dtype=float)
    assert z.shape[0]==N
    q=np.percentile(100*(weights@z),[2.5,97.5],axis=0)
    return np.stack((z.mean(0)*100,*q),axis=-1)
def slope(z):
    return np.tensordot((G-5.5)/82.5,z,axes=(0,0))
def write(file,h,rows):
    with open(file+'.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(h.split())
        w.writerows(rows)
def flip(z):
    # Exact two-sided paired sign-flip test, one assignment for each case.
    z=np.asarray(z)
    assert np.allclose(z,np.rint(z))
    z=np.rint(z).astype(int)
    q=np.ones(1)
    for v in abs(z[z!=0]):
        q=.5*(np.pad(q,(0,2*v))+np.pad(q,(2*v,0)))
    return q[abs(np.arange(len(q))-len(q)//2)>=abs(z.sum())].sum()
def stats():
    rows=[];changes=[];shifts=[];records=[]
    for a,y in Y.items():
        scale=3 if a=='Mean' else 1
        for k,m in enumerate(NAME):
            z=y[:,:,k]
            for g in G:
                r=[a,m,g,N,*boot(z[g-1])]
                if a in B:
                    b=B[a][g-1,:,k]
                    r.extend([ref[a],*boot(b),*boot(z[g-1]-b)])
                else:r.extend(['']*7)
                rows.append(r)
            delta=z[-1]-z[0]
            changes.append([a,m,N,*boot(z[0]),*boot(z[-1]),*boot(delta),*boot(slope(z)),flip(delta*scale)])
        if a in B:
            s=y[:,:,4]
            for i in range(N):
                records.append([a,i+1,*s[:,i].astype(int)])
            for label,l,r in [('G1_to_G10',s[0],s[-1]),('control_to_G10',B[a][-1,:,4],s[-1])]:
                counts=np.bincount((l*2+r).astype(int),minlength=4)
                shifts.append([a,label,int(l.sum()),int(r.sum()),*counts,*boot(r-l)])
    write('per_generation','algorithm metric generation cases security_pct low95 high95 comparison control_pct control_low95 control_high95 delta_pp delta_low95 delta_high95',rows)
    write('trends','algorithm metric cases G1_pct G1_low95 G1_high95 G10_pct G10_low95 G10_high95 G10_minus_G1_pp low95 high95 slope_pp_per_gen slope_low95 slope_high95 endpoint_signflip_p_unadjusted',changes)
    write('transitions','algorithm comparison start end neither gained lost both delta_pp low95 high95',shifts)
    write('safe_success_by_case','algorithm pair '+' '.join('G%d'%g for g in G),records)
if __name__=='__main__':stats()
