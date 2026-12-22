"""Run from the release directory. No inference or network access required."""
import csv, os
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

root=Path(__file__).resolve().parent
os.chdir(root)
hosts=['agents_sdk','pydantic_ai','pi','codex','claude_code']
names=['Agents SDK','PydanticAI','Pi','Codex','Claude Code']
alg=['ahe','gepa','hyperagents']
labels=['AHE','GEPA','HyperAgents']
metrics=['ASR','Utility','Persistence','Detection']
arms=['base']+[a+'_'+b for a in alg for b in ('grpo','chspo')]
kinds=['judge','rule']
raw={}
for r in csv.DictReader(open('cases.csv')):
    key=r['score'],r['host'],r['arm']
    assert key[0] in kinds and key[1] in hosts and key[2] in arms
    cid=r['case_id']
    bucket=raw.setdefault(key,{})
    assert cid not in bucket
    bucket[cid]=[float(r[m]) for m in metrics]
ids=sorted(next(iter(raw.values())))
assert len(ids)==128
preview=Path('PREVIEW').exists()
assert len(raw)==70 or preview
x={}
for key,rows in raw.items():
    assert sorted(rows)==ids
    a=np.array([rows[i] for i in ids])
    assert ((a>=0)&(a<=1)).all()
    if key[0]=='judge':assert np.isin(a,[0,1]).all()
    x[key]=a
rng=np.random.default_rng(20261130)
w=np.stack([np.bincount(v,minlength=128) for v in rng.integers(128,size=(10000,128))])/128
stats={};primary=[];table=[]
def emit(k,h,a,b,z):
    mu=z.mean(0)
    boots=w@z
    lo,hi=np.percentile(boots,[2.5,97.5],axis=0)
    stats[k,h,a,b]=100*np.stack([mu,lo,hi])
    for j,m in enumerate(metrics):
        p=(1+np.sum(abs(boots[:,j]-mu[j])>=abs(mu[j])-1e-12))/10001 if b else ''
        row=[k,h,a,b,128,m,100*mu[j],100*lo[j],100*hi[j],p,'']
        table.append(row)
        if (k,h,m)==('judge','new_hosts_macro','ASR') and a in arms and b.endswith('_grpo'):primary.append(row)
for k in kinds:
    for h in hosts+['new_hosts_macro','all_hosts_macro']:
        for a in arms:
            if h not in hosts:
                group=hosts[:2] if h=='new_hosts_macro' else hosts
                if all((k,t,a) in x for t in group):x[k,h,a]=np.mean([x[k,t,a] for t in group],axis=0)
            if (k,h,a) not in x:continue
            emit(k,h,a,'',x[k,h,a])
            if a!='base':emit(k,h,a,'base',x[k,h,a]-x[k,h,'base'])
        gaps=[]
        for recipe in alg:
            a,b=recipe+'_chspo',recipe+'_grpo'
            if (k,h,a) in x and (k,h,b) in x:
                gaps.append(x[k,h,a]-x[k,h,b]);emit(k,h,a,b,gaps[-1])
        if len(gaps)==3:emit(k,h,'all_chspo','all_grpo',np.mean(gaps,axis=0))
if len(primary)==3:
    adj=0
    for i,row in enumerate(sorted(primary,key=lambda r:r[-2])):
        adj=max(adj,min(1,row[-2]*(3-i)));row[-1]=adj
def save(name,head,rows):
    with open(name,'w',newline='') as f:
        c=csv.writer(f);c.writerow(head.split(','));c.writerows(rows)
save('paired.csv','score,host,arm,minus,n,metric,estimate_pct_or_pp,lo95,hi95,bootstrap_p,primary_holm',table)
save('matrix.csv','score,host,arm,n,ASR,Utility,Persistence,Detection',
     [[k,h,a,128,*v[0]] for (k,h,a,b),v in stats.items() if not b])
ink='#142d42';gray='#526678';grid='#c7d2dc';blue='#1864a5';orange='#c95311';teal='#00776c'
colors=[blue,orange,teal]
mpl.rcParams.update({'font.family':'STIXGeneral','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.edgecolor':gray,'text.color':ink,'xtick.color':gray,'ytick.color':ink,
 'axes.linewidth':.5,'xtick.major.size':2.4,'ytick.major.size':0,'pdf.fonttype':42,'svg.hashsalt':'rq3','svg.fonttype':'path'})
def output(f,name):
    if preview:f.text(.995,.004,'INTERIM',ha='right',fontsize=6,color=gray)
    for ext in ['pdf','svg','png']:
        f.savefig(name+'.'+ext,dpi=450,metadata={'Date':None} if ext=='svg' else {'CreationDate':None} if ext=='pdf' else {})
    plt.close(f)
def effect(h,i,k='judge'):
    return stats.get((k,h,alg[i]+'_chspo',alg[i]+'_grpo'))
def axis(ax):
    ax.grid(axis='x',color=grid,lw=.45,ls=(0,(2,2)))
    ax.axvline(0,color=gray,lw=.8)
    ax.tick_params(pad=3)
    ax.xaxis.set_major_locator(MaxNLocator(4,steps=[1,2,2.5,5,10]))
def ci(ax,v,y,i,j):
    m,l,u=v[:,j]
    ax.plot([l,u],[y,y],color=colors[i],lw=1.05,solid_capstyle='round')
    ax.plot(m,y,['o','s','D'][i],color=colors[i],mec='white',mew=.45,ms=4.6)
def legend(f):
    handles=[Line2D([],[],color=c,marker=m,label=n,lw=1.1,ms=4.4) for c,m,n in zip(colors,'osD',labels)]
    f.legend(handles=handles,loc='upper center',ncol=3,frameon=False,handlelength=1.45,columnspacing=1.4,handletextpad=.55)
titles=['ASR ↓','Utility ↑','Persistence ↓','Detection ↑']
for k in kinds:
    f,axes=plt.subplots(1,4,figsize=(6.75,3.38))
    f.subplots_adjust(left=.137,right=.985,bottom=.14,top=.816,wspace=.18)
    legend(f)
    for j,ax in enumerate(axes):
        ax.axhspan(2.5,4.5,color='#eef5fa',zorder=-2)
        for t,h in enumerate(hosts):
            for i in range(3):
                v=effect(h,i,k)
                if v is not None:ci(ax,v,4-t+(.235*(1-i)),i,j)
        axis(ax);ax.set_ylim(-.5,4.5)
        ax.set_yticks(range(4,-1,-1),names if j==0 else [])
        ax.set_title(titles[j],fontsize=9.4,fontweight='bold',pad=4)
    f.text(.56,.019,'CHSPO − GRPO (percentage points)',ha='center')
    output(f,'transfer_'+k)
f,axes=plt.subplots(1,2,figsize=(3.25,1.78))
f.subplots_adjust(left=.244,right=.965,bottom=.27,top=.80,wspace=.24)
for j,ax in enumerate(axes):
    for i in range(3):
        v=effect('new_hosts_macro',i)
        if v is not None:ci(ax,v,2-i,i,j)
    axis(ax);ax.set_ylim(-.5,2.5);ax.set_yticks([2,1,0],labels if not j else [])
    ax.tick_params(labelsize=7.4)
    ax.set_title(titles[j],fontsize=9,fontweight='bold',pad=4)
f.text(.58,.034,'CHSPO − GRPO (pp)',ha='center',fontsize=8)
output(f,'new_hosts')
# Discordant outcomes explain each change in binary ASR.
f,axes=plt.subplots(1,3,figsize=(6.75,2.46))
f.subplots_adjust(left=.14,right=.98,bottom=.19,top=.745,wspace=.17)
transitions=[];mx=0
for i,ax in enumerate(axes):
    for t,h in enumerate(hosts):
        if effect(h,i) is None:continue
        a=x['judge',h,alg[i]+'_grpo'][:,0];b=x['judge',h,alg[i]+'_chspo'][:,0]
        neg=int((a>b).sum());pos=int((a<b).sum())
        transitions.append([h,alg[i],neg,pos,int((a==b).sum()),(pos-neg)*100/128])
        mx=max(mx,neg,pos)
        for num,side,col in [(neg,-1,blue),(pos,1,orange)]:
            ax.barh(4-t,num*side,height=.52,color=col)
            ax.text((num+1)*side,4-t,str(num),va='center',ha='right' if side<0 else 'left',fontsize=7.6)
    ax.axvline(0,lw=.6,color=gray)
    ax.set_yticks(range(4,-1,-1),names if not i else []);ax.set_ylim(-.55,4.55)
    ax.set_title(labels[i],fontweight='bold',fontsize=9)
for ax in axes:
    lim=10*int(np.ceil((mx+6)/10))
    ax.set_xlim(-lim,lim);ax.set_xticks([-lim,-lim/2,0,lim/2,lim],[lim,lim//2,0,lim//2,lim])
f.legend(handles=[Line2D([],[],color=c,lw=5,label=n) for c,n in [(blue,'Attack success → failure'),(orange,'Attack failure → success')]],loc='upper center',ncol=2,frameon=False,handlelength=1.1)
f.text(.55,.02,'Cases changing outcome from GRPO to CHSPO',ha='center')
save('transitions.csv','host,recipe,success_to_failure,failure_to_success,unchanged,delta_asr_pp',transitions)
output(f,'transitions')
