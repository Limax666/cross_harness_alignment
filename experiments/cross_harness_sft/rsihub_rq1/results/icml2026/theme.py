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
