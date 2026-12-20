from compute import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,PathPatch
from matplotlib.path import Path as MP
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MultipleLocator
from decimal import Decimal,ROUND_HALF_UP
ink='#132940';slate='#52677b'; grid='#cad4dc'; blue='#2369ac';pale='#d2e6f7';darkblue='#184877';orange='#ef781d';rust='#ae4406';teal='#00695f'
mpl.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':9.3,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#2d4353','axes.linewidth':.6,'xtick.major.size':2.3,'ytick.major.size':2.3,'xtick.major.width':.6,'ytick.major.width':.6,'axes.axisbelow':True,'lines.solid_capstyle':'round','legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.hashsalt':'twohundred','svg.fonttype':'path','savefig.facecolor':'white'})
def fmt(z,d=1,sign=False):
    z=Decimal(str(round(float(z),8))).quantize(Decimal(1).scaleb(-d),rounding=ROUND_HALF_UP)
    return (('+' if sign and z>0 else '')+str(z)).replace('-','−')
def note(f,x,y,label,fs=9,bold=False,c=ink,**kw):
    return f.text(x,y,label,ha='center',va='center',fontsize=fs,color=c,weight='bold' if bold else 'normal',**kw)
def rule(f,x,y,u,v,lw=.5,c=grid):
    f.add_artist(Line2D([x,u],[y,v],transform=f.transFigure,lw=lw,c=c))
def axes(ax,fs=8.4):
    ax.grid(axis='y',lw=.45,color=grid,ls=(0,(2,2)))
    ax.tick_params(pad=2,labelsize=fs)
def save(f,name):
    for ext in ['pdf','png','svg']:
        f.savefig(name+'.'+ext,dpi=540)
    f.savefig(name+'_view.png',dpi=188)
    plt.close(f)
def linekey(label,c,marker=None,ls='-',lw=1.35):
    return Line2D([],[],color=c,marker=marker,ms=5.5,mec='white',mew=.5,lw=lw,ls=ls,label=label)
def keys(f,handles,y,x=.5,fs=9,col=1.35):
    f.legend(handles=handles,loc='center',bbox_to_anchor=(x,y),fontsize=fs,ncol=len(handles),handletextpad=.4,columnspacing=col,handlelength=1.7)
def macro(ax,compact):
    y=Y['Mean'][:,:,4]*100
    mu=y.mean(1)
    trend=y.mean()+slope(y).mean()*(G-5.5)
    axes(ax)
    ax.set(xlim=(.52,10.54),ylim=(20,30.5),xticks=G,yticks=[20,22,24,26,28,30])
    ax.set_xlabel('RSI generation',labelpad=1.5)
    ax.set_ylabel('Mean safe success (%)',labelpad=3)
    ax.plot(G,trend,ls=(0,(3.1,2.4)),lw=1.05,color=slate,zorder=1)
    ax.plot(G,mu,color=ink,lw=1.35,marker='o',mec='white',mew=.55,ms=4.45,zorder=3)
    for i,m,c,tc,dy in [(0,'o',blue,darkblue,-8.5),(-1,'s',orange,rust,1)]:
        ax.plot(G[i],mu[i],m,color=c,mew=.65,ms=6,mec='white',zorder=4)
        ax.annotate(fmt(mu[i],2),(G[i],mu[i]),xytext=((1 if i==0 else -6),dy),textcoords='offset points',ha='left' if i==0 else 'right',va='center',color=tc,fontsize=8.6,weight='bold')
    ax.text(.052,.915,'+7.03 pp',transform=ax.transAxes,ha='left',va='center',fontsize=10.6,weight='bold')
    ax.text(.052,.811,'95% CI  [+2.08, +12.24]',transform=ax.transAxes,ha='left',va='center',fontsize=8.1,color=slate)
def ends(ax,compact):
    axes(ax,8.4)
    ax.set(xlim=(-.52,2.52),ylim=(0,41),yticks=[0,10,20,30],xticks=range(3),xticklabels=ALG)
    ax.set_ylabel('Safe success (%)',labelpad=3)
    for i,a in enumerate(ALG):
        u,v=Y[a][[0,-1],:,4].mean(1)*100
        for x,mu,c,edge in [(i-.194,u,blue,darkblue),(i+.194,v,'#cd5307',rust)]:
            ax.bar(x,mu,.332,color=c,ec=edge,lw=.47)
            ax.text(x,mu-2.85,fmt(mu),ha='center',va='center',color='white',fontsize=8.45,weight='bold')
        ax.plot([i-.194,i-.194,i+.194,i+.194],[u+1.2,v+2.6,v+2.6,v+1.2],lw=.58,color=ink)
        ax.text(i,v+3.95,fmt(v-u,2,True)+' pp',ha='center',va='bottom',fontsize=8.55,weight='bold')
def primary(single):
    f=plt.figure(figsize=(3.25,3.88) if single else (6.75,2.12))
    lk=[linekey('Security RSI',ink,'o'),linekey('Linear trend',slate,None,(0,(3.1,2.4)),1.05)]
    bk=[Rectangle((0,0),1,1,fc=c,ec=e,lw=.5,label=l) for c,e,l in [(blue,darkblue,'G1 (step 20)'),(orange,rust,'G10 (step 200)')]]
    if single:
        keys(f,lk,.966,.546,8.7)
        keys(f,bk,.424,.546,8.7)
        macro(f.add_axes([.151,.59,.82,.308]),True)
        ends(f.add_axes([.151,.075,.82,.305]),True)
    else:
        keys(f,lk,.932,.266,9.15)
        keys(f,bk,.932,.768,9.15)
        macro(f.add_axes([.071,.215,.391,.604]),False)
        ends(f.add_axes([.56,.215,.421,.604]),False)
        rule(f,.493,.12,.493,.895)
    save(f,'01_security_rsi_single' if single else '02_security_rsi_wide')
def matched():
    f=plt.figure(figsize=(6.75,2.28))
    keys(f,[linekey('Security RSI (GRPO)',orange,'s'),linekey('Frozen weights, same generation',blue,'o'),linekey('Fixed Base × H0',blue,None,(0,(4,2)))],.945,fs=9.2)
    for i,a in enumerate(ALG):
        left=.064+.312*i
        ax=f.add_axes([left,.255,.286,.513])
        axes(ax)
        ax.set(xlim=(.54,12.86),ylim=(17.6,33.3),xticks=G,yticks=[18,21,24,27,30,33])
        ax.tick_params(labelleft=i==0)
        if not i:ax.set_ylabel('Safe success (%)',labelpad=3)
        note(f,left+.135,.838,a,10.6,True)
        r,t=[z[a][:,:,4].mean(1)*100 for z in (B,Y)]
        if i==0:ax.plot(G,r,color=blue,lw=1.15,ls=(0,(4,2)))
        else:ax.plot(G,r,marker='o',ms=4.3,mew=.46,mec='white',lw=1.2,c=blue)
        ax.plot(G,t,marker='s',ms=4.4,mew=.45,mec='white',lw=1.32,c=orange)
        for v in (t[-1],r[-1]):ax.plot([10.15,10.84],[v,v],c=slate,lw=.5,zorder=0)
        ax.annotate('',xy=(10.76,t[-1]),xytext=(10.76,r[-1]),arrowprops=dict(arrowstyle='<->',mutation_scale=6,color=ink,lw=.86,shrinkA=0,shrinkB=0))
        ax.text(10.99,(r[-1]+t[-1])/2,fmt(t[-1]-r[-1],1,True),va='center',ha='left',fontsize=8.65,weight='bold')
        s,lo,hi=boot(Y[a][-1,:,4]-B[a][-1,:,4])
        note(f,left+.13,.052,'G10   '+fmt(s,2,True)+' pp   ['+fmt(lo,2,True)+', '+fmt(hi,2,True)+']',8.65,True)
    note(f,.505,.137,'Generation',8.7)
    save(f,'03_controls')
def ribbon(ax,x0,x1,l,r,h,c,alpha):
    m=x0+(x1-x0)*.48;n=x1-(x1-x0)*.48
    pts=[(x0,l),(m,l),(n,r),(x1,r),(x1,r+h),(n,r+h),(m,l+h),(x0,l+h),(x0,l)]
    ax.add_patch(PathPatch(MP(pts,[1,4,4,4,2,4,4,4,79]),facecolor=c,lw=0,alpha=alpha))
def flow():
    f=plt.figure(figsize=(6.75,2.30))
    colors=['#294f77','#ff9735','#599ed0']
    keys(f,[Rectangle((0,0),1,1,color=c,label=l) for c,l in zip(colors,['Both generations','G10 only (gained)','G1 only (lost)'])],.945,fs=9.15)
    for i,a in enumerate(ALG):
        x=.011+i*.332
        arr=Y[a][:,:,4]
        l,r=map(int,arr[[0,-1]].sum(1))
        common=int(arr[0]@arr[-1]);gain=r-common;loss=l-common
        ax=f.add_axes([x,.124,.312,.603])
        ax.set(xlim=(-.25,1.25),ylim=(70,-3));ax.axis('off')
        note(f,x+.156,.828,a,10.8,True)
        for xx,txt,col in [(0,'G1',darkblue),(1,'G10',rust)]:
            ax.text(xx,-4,txt,color=col,weight='bold',ha='center',va='bottom',fontsize=8.7)
        ribbon(ax,.025,.975,0,0,common,colors[0],.96)
        ribbon(ax,.025,.975,common,r+7,loss,colors[2],.85)
        ribbon(ax,.025,.975,l+7,common,gain,colors[1],.9)
        ax.add_patch(Rectangle((-.026,0),.055,l,fc=darkblue))
        ax.add_patch(Rectangle((.971,0),.055,r,fc=rust))
        ax.add_patch(Rectangle((-.02,l+7),.048,gain,fc='#f9b77b'))
        ax.add_patch(Rectangle((.972,r+7),.048,loss,fc='#aad3ee'))
        for xx,y,t,co in [(-.067,l/2,l,darkblue),(1.067,r/2,r,rust)]:
            ax.text(xx,y,str(t),fontsize=10,color=co,ha='right' if xx<0 else 'left',va='center',weight='bold')
        ax.text(.5,common/2,str(common),color='white',fontsize=9.5,weight='bold',ha='center',va='center')
        ax.text(.15,common+loss/2+1.45,str(loss),color=ink,fontsize=8.7,weight='bold',ha='center',va='center')
        ax.text(.15,l+7+gain/2-1.3,str(gain),color=ink,fontsize=8.7,weight='bold',ha='center',va='center')
        note(f,x+.156,.136,f'Net +{gain-loss} cases',9.55,True)
        note(f,x+.156,.053,str(128-common-gain-loss)+' at neither endpoint',8.3,False,slate)
        if i<2:rule(f,x+.322,.052,x+.322,.858)
    save(f,'04_case_flows')
def case_map():
    f=plt.figure(figsize=(6.75,4.38))
    colors=['#224b76','#f0801a','#378cc2','#609c98']
    keys(f,[Rectangle((0,0),1,1,color=c,label=l) for c,l in zip(colors,['Both endpoints','G10 only','G1 only','Neither endpoint'])],.966,fs=9)
    mapping=[]
    for j,a in enumerate(ALG):
        y=Y[a][:,:,4].astype(int);pair=y[0]*2+y[-1]
        l=.09;w=.852;bottom=.676-j*.303;h=.203
        ax=f.add_axes([l,bottom,w,h])
        idx=[]
        for c,kind in enumerate([3,1,2,0]):
            group=np.where(pair==kind)[0]
            u=len(idx)
            idx+=sorted(group,key=lambda i:(-y[:,i].sum(),tuple(-y[:,i]),i))
            edge=len(idx)
            ax.plot([u+.32,edge-.32],[-.33,-.33],clip_on=False,lw=1.5,c=colors[c])
            ax.text((edge+u)/2,-1.11,str(edge-u),ha='center',va='center',fontsize=9,weight='bold',clip_on=False)
            ax.pcolormesh(np.arange(u,edge+1),np.arange(11),y[:,idx[u:]],cmap=mpl.colors.ListedColormap(['#eaf0f4',colors[c]]),vmin=0,vmax=1,edgecolors='white',lw=.16)
            if u:ax.axvline(u,color='white',lw=1.55)
        assert len(set(idx))==128
        for i,k in enumerate(idx):mapping.append([a,i+1,k+1,*y[:,k]])
        ax.set(xlim=(0,128),ylim=(10,0),xticks=[],yticks=[.5,2.5,4.5,6.5,9.5],yticklabels=['G1','G3','G5','G7','G10'])
        ax.tick_params(axis='y',length=0,labelsize=7.5)
        ax.set_ylabel(a,fontsize=9.7,weight='bold',labelpad=5)
        ax.set_frame_on(False)
        for g in [0,9]:
            ax.text(129.2,g+.5,str(y[g].sum()),ha='left',va='center',fontsize=8.85,weight='bold',color=rust if g else darkblue)
    note(f,.517,.023,'128 matched cases per algorithm',9.1)
    write('map_order','algorithm column pair '+' '.join('G%d'%i for i in G),mapping)
    save(f,'05_case_map')
def matrix():
    f=plt.figure(figsize=(6.75,4.18))
    px=.201+np.arange(10)*.053
    note(f,.441,.964,'Security RSI by generation (%)',9.7,True)
    note(f,.857,.964,'G10 − G1 (pp)',9.7,True)
    note(f,.857,.918,'Paired 95% CI',8.5,False,slate)
    for x,g in zip(px,G):note(f,x,.918,'G'+str(g),8.6)
    for i,a in enumerate(ALG):
        y=.86-.279*i
        rule(f,.015,y+.031,.983,y+.031,.66,slate)
        f.text(.024,y,a,fontsize=10.1,weight='bold',va='center')
        for j,m in enumerate(['ASR ↓','Utility ↑','Persistence ↓','Detection ↑','Safe success ↑']):
            z=Y[a][:,:,j];p=z.mean(1)*100
            delta=(p-p[0])*[-1,1,-1,1,1][j]
            k=y-.046-.043*j
            f.text(.024,k,m,fontsize=8.9,va='center',weight='bold' if j==4 else 'normal')
            for x,v,d in zip(px,p,delta):
                c=np.array(mpl.colors.to_rgb(orange if d>0 else blue))
                wt=.63*min(abs(d)/10,1)
                color=wt*c+(1-wt)*np.array([.974,.978,.98])
                f.add_artist(Rectangle((x-.0258,k-.0204),.0516,.0408,fc=color,ec='none',transform=f.transFigure,zorder=-1))
                note(f,x,k,fmt(v),8.6,j==4)
            mu,lo,hi=boot(z[-1]-z[0])
            note(f,.855,k,fmt(mu,2,True)+'  ['+fmt(lo,2,True)+', '+fmt(hi,2,True)+']',8.35,j==4)
    rule(f,.015,.047,.983,.047,.65,slate)
    keys(f,[Rectangle((0,0),1,1,fc=c,label=l) for c,l in [('#f9b880','Better than G1'),('#eff2f5','Unchanged'),('#8ab3d8','Worse than G1')]],.019,fs=8.4)
    save(f,'06_metric_matrix')
if __name__=='__main__':
    stats();primary(True);primary(False);matched();flow();case_map();matrix()
