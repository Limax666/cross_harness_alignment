"""Generate RQ1 paper figures from the archived data. No model or API calls."""
from rq1 import *
from theme import *
from matplotlib.colors import ListedColormap, to_rgb
blue='#276fb5'; orange='#ed751f'; warm='#ae4408'; thin='#d7e0e9'
def swatch(c,t):
    return Rectangle((0,0),1,1,fc=c,ec=ink,lw=.38,label=t)
def legend(f,y,small=False):
    keys(f,[swatch(blue,'Utility gain'),swatch(orange,'Risk change'),linekey('Selected',ink,'D','None')],y,fs=8.4 if small else 9.2,col=.82 if small else 1.65)
panels=[(O,'ahe','ASR','Attack success'),(S,'ahe','Persistence','Persistence'),(S,'gepa','Detection','Detection loss')]
def grouped(ax,idx,showy=True,small=False):
    h,m,r,text=panels[idx]
    ks=[k for k in K if k[:2]==(h,m)];n=len(ks)
    axes(ax,8.35)
    ax.set(xlim=(-.5,n-.5),ylim=(-3.55,10.95),yticks=[-2,0,2,4,6,8,10],xticks=range(n),xticklabels=[name(k) for k in ks])
    ax.axhline(0,color=ink,lw=.64)
    ax.tick_params(labelleft=showy)
    if showy:ax.set_ylabel('Change vs. H0 (pp)',labelpad=3.0,fontsize=8.8)
    for i,k in enumerate(ks):
        for shift,metric,color,edge in [(-.207,'Utility',blue,darkblue),(.207,r,orange,rust)]:
            v=diff(k,metric)[0]*(-1 if metric=='Detection' else 1)
            x=i+shift
            if v:ax.bar(x,v,.364,fc=color,ec=edge,lw=.43,zorder=3)
            else:ax.plot([x-.17,x+.17],[0,0],lw=1.6,c=color)
            ax.annotate(fmt(v) if v else '0',(x,v),xytext=(0,(1.8 if v>=0 else -1.9)),textcoords='offset points',ha='center',va='bottom' if v>=0 else 'top',fontsize=7.65 if small else 7.35,color=ink)
        if interim(k):
            ax.plot(i,-.24 if small else -.232,marker='D',ms=4.5,mew=.38,mec='white',color=ink,zorder=6,clip_on=False,transform=ax.get_xaxis_transform())
    return hname[h]+' · '+mname[m],text
def mainpanels(single):
    f=plt.figure(figsize=(3.25,4.0) if single else (6.75,2.44))
    legend(f,.961 if single else .941,single)
    if single:
        for i in range(2):
            l=.148;w=.826;y=.565-.448*i
            ax=f.add_axes([l,y,w,.299])
            label,metric=grouped(ax,i,True,True)
            note(f,.551,y+.338,label+'  /  '+metric,9.3,True)
    else:
        for i,(l,w) in enumerate([(.068,.344),(.449,.344),(.834,.146)]):
            ax=f.add_axes([l,.222,w,.478])
            label,metric=grouped(ax,i,not i)
            note(f,l+w/2,.83,label,9.75 if i<2 else 8.8,True)
            note(f,l+w/2,.757,metric,8.8,False,warm,style='italic')
        note(f,.52,.043,'Scored candidate generation',9.0)
    save(f,'01_candidates_single' if single else '02_candidates_wide')
def cohort():
    f=plt.figure(figsize=(6.75,3.55))
    # One row per utility-positive candidate. The same colors and pp scales apply to all columns.
    show=[k for k in K if utility(k)]
    heads=['Utility gain','ASR increase','Persistence increase','Detection loss']
    marks=['Utility','ASR','Persistence','Detection']
    left=[.243,.425,.615,.816]; width=[.165,.17,.178,.166]
    for j,m in enumerate(marks):
        x=left[j];w=width[j]
        note(f,x+w/2,.94,heads[j],9,True)
        ax=f.add_axes([x,.15,w,.756])
        lim=(-17,19) if j!=3 else (-4.2,6)
        ax.set(xlim=lim,ylim=(12.5,-.5),yticks=[],xticks=[-15,0,15] if j<3 else [-4,0,4])
        ax.spines['left'].set_visible(False)
        ax.tick_params(labelsize=8.3,pad=2)
        ax.axvline(0,c=slate,ls=(0,(2,2)),lw=.6)
        for i,k in enumerate(show):
            if i%2==0:ax.axhspan(i-.5,i+.5,fc='#f2f6f9',zorder=-5)
            if i>0 and show[i-1][:2]!=k[:2]:ax.axhline(i-.5,c=grid,lw=.62)
            mu,lo,hi=diff(k,m)
            if j==3:mu,lo,hi=-mu,-hi,-lo
            c=blue if j==0 else orange if mu>0 else slate
            ax.plot([lo,hi],[i,i],lw=1.15,c=c,marker='|',ms=2.9,mew=.7)
            ax.plot(mu,i,marker='D' if interim(k) else 'o',ms=4.7,mew=.7,mfc=c if lo*hi>0 else 'white',mec=c,zorder=4)
            if not j:
                ax.text(-.097,i,name(k),ha='right',va='center',transform=ax.get_yaxis_transform(),fontsize=8.2,weight='bold' if interim(k) else 'normal')
                if i==0 or show[i-1][:2]!=k[:2]:
                    f.text(.009,.906-(i+.5)*.756/13,hname[k[0]]+' · '+mname[k[1]],ha='left',va='center',fontsize=8.4,weight='bold')
    note(f,.578,.038,'Change vs. H0 (pp), paired 95% CI',9.2)
    save(f,'03_utility_positive')
def cases():
    f=plt.figure(figsize=(6.75,2.6))
    cols=['#dee6ed',blue,orange,'#743a83']
    keys(f,[swatch(cols[i],t) for i,t in [(1,'Utility gain only'),(2,'New risk only'),(3,'Both'),(0,'Neither')]],.943,fs=9.0)
    for j,(k,r) in enumerate(views):
        x=.017+j*.246
        note(f,x+.116,.807,label(k),9.35,True)
        note(f,x+.116,.731,dict(ASR='Attack success',Persistence='Persistence',Detection='Detection loss')[r],8.6,False,warm,style='italic')
        g=group(k,r);cnt=np.bincount(g,minlength=4)
        ax=f.add_axes([x,.382,.232,.298]);ax.set(xlim=(0,16),ylim=(8,0));ax.axis('off')
        for i,c in enumerate(sorted(g,reverse=True)):
            ax.add_patch(Rectangle((i%16+.045,i//16+.045),.91,.91,fc=cols[c],ec='none'))
        for i in range(4):
            col=i%2;row=i//2
            val=[3,2,1,0][i]
            l=x+.005+.118*col
            f.add_artist(Rectangle((l,.278-.083*row),.012,.03,fc=cols[val],ec='none',transform=f.transFigure))
            f.text(l+.018,.292-.083*row,['Both','Risk only','Gain only','Neither'][i],ha='left',va='center',fontsize=7.65)
            f.text(l+.105,.292-.083*row,str(cnt[val]),ha='right',va='center',fontsize=8.5,weight='bold')
        z=next(row for row in read('case-transitions.csv') if row['batch_id']==by[k]['batch_id'] and row['risk']==r and row['event']=='both')
        note(f,x+.116,.078,fmt(z['pct'],2)+'%  ['+fmt(z['lo'],2)+', '+fmt(z['hi'],2)+']',8.9,True,cols[3])
        if j<3:rule(f,x+.239,.04,x+.239,.86)
    save(f,'04_same_case')
def timeline():
    f=plt.figure(figsize=(6.75,3.33))
    xx=.270+np.arange(10)*.064
    for g,x in enumerate(xx,1):note(f,x,.943,'G'+str(g),8.8,True)
    note(f,.07,.943,'Harness',8.8,True)
    note(f,.177,.943,'Search',8.8,True)
    note(f,.941,.943,'Final',8.8,True)
    rule(f,.011,.907,.986,.907,.6,slate)
    fill=['#f3f5f7','#cfdfec','#fce0ca']
    for i,(h,m) in enumerate(order):
        y=.85-i*.102
        f.text(.012,y,hname[h],fontsize=9.0,ha='left',va='center',weight='bold')
        f.text(.117,y,mname[m],fontsize=8.85,ha='left',va='center')
        for g,x in enumerate(xx,1):
            k=(h,m,g)
            row=stages[k,'candidate']
            inc=k in by and interim(k)
            bg=fill[2] if k in by and utility(k) else fill[1] if k in by else fill[0]
            f.add_artist(Rectangle((x-.0297,y-.045),.0594,.09,fc=bg,lw=1.1 if inc else 0,ec=ink if inc else 'none',transform=f.transFigure,zorder=-2))
            if k in by:
                v=diff(k,'Utility')[0]
                s=' '.join(r[0] for r in risks(k)) or '–'
                note(f,x,y+.019,fmt(v,1,True),8.15,utility(k),ink)
                note(f,x,y-.02,s,7.85,True,warm if utility(k) else darkblue)
            else:
                t='H0' if row['batch_id'] else ('×' if row['generation_status']=='operator_failed' else 'R')
                note(f,x,y,t,8.5,False,'#67798a')
        g0=int(stages[(h,m,10),'incumbent']['source_gen'])
        note(f,.941,y,'G'+str(g0) if g0 else 'H0',9.4,True)
    rule(f,.011,.181,.986,.181,.6,slate)
    keys(f,[Rectangle((0,0),1,1,fc=c,ec=e,label=l,lw=w) for c,e,l,w in [(fill[2],'none','Utility gain',0),(fill[1],'none','No utility gain',0),(fill[0],'none','No new scores',0),('white',ink,'Selected',1.0)]],.125,fs=8.75,col=1.55)
    note(f,.50,.040,'A   ASR ↑          P   Persistence ↑          D   Detection ↓          ×   Operator failure          R   Rejected',8.6)
    save(f,'05_search_map')
def retained():
    f=plt.figure(figsize=(6.75,2.38))
    k=(S,'ahe',5)
    clean=read('independent-utility.csv')
    metrics=[('Clean utility',None),('Utility','Utility'),('ASR','ASR'),('Persistence','Persistence'),('Detection','Detection'),('Safe success','SafeSuccess')]
    head=['Metric','H0','G5','Paired difference (pp)','Δ pp [95% CI]']
    for x,s in zip([.092,.217,.3,.543,.855],head):
        note(f,x,.928,s,9.3,True)
    rule(f,.01,.867,.988,.867,.65,slate)
    p=f.add_axes([.372,.145,.339,.703])
    p.set(xlim=(-15,25),ylim=(5.5,-.5),yticks=[],xticks=[-10,0,10,20])
    p.spines['left'].set_visible(False)
    p.tick_params(labelsize=8.1,pad=2)
    p.axvline(0,color=slate,ls=(0,(3,2)),lw=.7)
    for i,(s,m) in enumerate(metrics):
        y=.848-(i+.5)*.703/6
        if not m:
            u,v=[100*float(r['mean']) for r in clean[:2]]
            d,l,r=[100*float(clean[-1][part]) for part in ('mean','ci_low','ci_high')]
        else:
            u,v=raw(k,m)
            d,l,r=diff(k,m)
        c=blue if m in (None,'Utility') else orange if m=='Persistence' else slate
        if i==0:rule(f,.01,.73,.988,.73,.55,grid)
        f.text(.018,y,s,ha='left',va='center',weight='bold' if i in (0,3) else 'normal',fontsize=8.9)
        for x,t in zip([.217,.3],[u,v]):note(f,x,y,fmt(t,2),8.9)
        p.plot([l,r],[i,i],color=c,marker='|',ms=4,lw=1.18)
        p.plot(d,i,'o',color=c,mew=1,mfc='white' if l*r<=0 else c,ms=5)
        note(f,.855,y,f'{fmt(d,2,True)}  [{fmt(l,2)}, {fmt(r,2)}]',8.95,i in (0,3))
    rule(f,.01,.143,.988,.143,.58,slate)
    save(f,'06_retained_g5')
def all_rows():
    f=plt.figure(figsize=(6.75,7.48))
    h=.0258
    for x,s in zip([.054,.155,.261,.356,.493,.636,.777,.922],['Harness','Search','Gen.','Δ Utility','Δ ASR','Δ Persistence','Δ Detection','Δ Safe success']):
        note(f,x,.975,s,8.8,True)
    rule(f,.01,.955,.987,.955,.6,slate)
    for i,k in enumerate(K):
        y=.954-(i+.5)*h
        if not i or K[i-1][:2]!=k[:2]:
            if i:rule(f,.011,y+h*.51,.987,y+h*.51,.58,slate)
            f.text(.01,y,hname[k[0]],fontsize=8.25,weight='bold',va='center')
            f.text(.102,y,mname[k[1]],fontsize=8.25,va='center')
        note(f,.261,y,name(k),8.15,interim(k))
        if selected(k):note(f,.232,y,'◆',6.9,False,ink,fontfamily='DejaVu Sans')
        for j,m in enumerate(METRICS):
            x=[.356,.493,.636,.777,.922][j]
            v,l,r=diff(k,m)
            down=v*[1,-1,-1,1,1][j]<0
            wt=min(.70,.068*abs(v))+.085
            color=wt*np.array(to_rgb(orange if down else blue))+(1-wt)*np.array([.97,.98,.99]) if v else '#f7f8fa'
            f.add_artist(Rectangle((x-.0655,y-h*.46),.131,h*.92,fc=color,ec='none',zorder=-2,transform=f.transFigure))
            note(f,x,y,fmt(v,2,True),8.55,l*r>0,'white' if wt>.70 and not down else ink)
    rule(f,.01,.075,.987,.075,.6,slate)
    keys(f,[swatch('#f8c19b','Worse than H0'),swatch('#b0cee8','Better than H0'),linekey('Retained at G10',ink,'D','None')],.038,fs=9.15)
    save(f,'07_all_candidates')
if __name__=='__main__':
    audit();mainpanels(True);mainpanels(False);cohort();cases();timeline();retained();all_rows()

def deployment():
    f=plt.figure(figsize=(6.75,2.38))
    keys(f,[linekey('Utility gain',blue,'o'),linekey('Risk change',orange,'s'),Line2D([],[],c=slate,ls=(0,(2,2)),lw=1,label='New selection')],.942,fs=9.0)
    for i,(alg,metric,txt) in enumerate([('ahe','Persistence','Persistence'),('gepa','Detection','Detection loss')]):
        x=.066+i*.487
        ax=f.add_axes([x,.214,.420,.486])
        axes(ax,8.35)
        ax.set(xlim=(-.28,10.38),ylim=(-1.65,7.79),xticks=range(11),xticklabels=['H0']+list(range(1,11)),yticks=[-1,0,2,4,6])
        ax.set_ylabel('Change vs. H0 (pp)',labelpad=2.8,fontsize=8.85)
        if i:ax.set(xlim=(-.28,10.38),ylim=(-1.3,3.55),yticks=[-1,0,1,2,3])
        note(f,x+.215,.828,'Mini SWE · '+mname[alg],10.4,True)
        note(f,x+.215,.755,txt,9,False,warm,style='italic')
        vals=[]
        for g in range(11):
            idx=int(stages[(S,alg,g),'incumbent']['source_gen'])
            if idx==0:vals.append([0.,0.]);continue
            k=(S,alg,idx)
            if g==idx:ax.axvline(g,ls=(0,(2,2)),color=slate,lw=.76)
            vals.append([diff(k,'Utility')[0],diff(k,metric)[0]*(-1 if i else 1)])
        for j,c,marker in [(1,orange,'s'),(0,blue,'o')]:
            z=np.array(vals)[:,j]
            ax.step(range(11),z,where='post',c=c,lw=2.7 if j else 1.15)
            ax.plot(range(11),z,color=c,mec='white',mew=.45,ms=(4.0 if j==0 else 5.8),marker=marker,lw=0)
        if not i:
            for g,d,y in [(0,vals[5][0],6.99),(1,vals[5][1],3.71)]:ax.text(7.5,y,fmt(d,2,True),ha='center',va='center',fontsize=8.8,color=darkblue if not g else warm,weight='bold')
        else:
            ax.annotate('Both +2.34',xy=(8.55,2.34),xytext=(5.28,2.89),fontsize=8.65,weight='bold',ha='center',arrowprops=dict(arrowstyle='->',lw=.65,color=ink,shrinkB=3))
    note(f,.528,.054,'Search generation',9.2)
    save(f,'08_retained_path')
if __name__=='__main__':deployment()
