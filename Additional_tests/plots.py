"""Render supplementary figures S2 and S3 from the deposited arrays."""
import numpy as np
import matplotlib as mpl
mpl.use('pgf')
from matplotlib import pyplot as plt
mpl.rcParams.update({'font.family':'serif','font.size':10,'pgf.texsystem':'pdflatex',
                     'pgf.rcfonts':False,'pgf.preamble':r'\usepackage{amsmath,amssymb,txfonts}\usepackage[T1]{fontenc}'})
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
from map_io import load_maps
z=load_maps();c=z['c']; d=(c!=c[0]).any(0);u=(c==0).any(0);pos=(c<0).any(0)
colors=['#d0d4d6','#e3eef7','#91bdd9','#285a95','#1f9986','#704e84','#c03623']
labels=['Unresolved','P1','P2','P3','P4','P5--P16',r'$\lambda_{\max}>3\times10^{-4}$']
def key(fig,colors,labels,y,n):
    fig.legend(handles=[Patch(facecolor=k,label=v) for k,v in zip(colors,labels)],loc='center',bbox_to_anchor=(.5,y),ncol=n,frameon=False,fontsize=9.5,columnspacing=1.05,handlelength=1.1,handletextpad=.35)
def grid():
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.45))
    fig.subplots_adjust(left=.088,right=.974,top=.854,bottom=.185,wspace=.26,hspace=.43)
    return fig,axes.flat
fig,axes=grid()
for k,ax in enumerate(axes):
    if k<3:
        v=np.where(c[k]<0,6,np.minimum(c[k],5))
        title=['(a) IC1: (0.30, 0.050)','(b) IC2: (0.05, 0.002)','(c) IC3: (0.05, 0.030)'][k]
        pal=colors
    else:
        pal=['#edf0f2','#385791','#b92515','#d79222']
        v=np.where(~d,0,np.where(u,3,np.where(pos,2,1)))
        title='(d) Comparison of the three states'
    ax.imshow(v,cmap=ListedColormap(pal),vmin=0,vmax=len(pal)-1,extent=(.5,3,0,.95),aspect='auto',interpolation='none',origin='lower')
    ax.set(xticks=[.5,1,1.5,2,2.5,3],yticks=[0,.3,.6,.9],ylabel='$A$')
    if k>=2: ax.set_xlabel(r'$\Omega/\Omega_{\mathrm{bio}}$',labelpad=0)
    ax.set_title(title,fontsize=10,pad=4)
key(fig,colors,labels,.965,7)
key(fig,pal,['Same label','Different periods','Periodic / positive','Unresolved mismatch'],.032,4)
fig.savefig('FigS2.pdf',dpi=450);plt.close(fig)
fig,axes=grid()
fig.subplots_adjust(bottom=.115,top=.86,left=.103,wspace=.32,hspace=.34)
z=np.load('phase.npz')
for ax,c,t in zip(axes,z['c'],['(a) $0$',r'(b) $\pi/2$',r'(c) $\pi$',r'(d) $3\pi/2$']):
    ax.imshow(c<0,cmap=ListedColormap(['#1f77b4','#d62728']),extent=(.02,.98,.001,.15),aspect='auto',origin='lower',interpolation='none')
    ax.set(xticks=[.1,.3,.5,.7,.9],yticks=[.01,.05,.10,.15],ylabel='$x_0$')
    if t[1] in 'cd':ax.set_xlabel('$s_0$',labelpad=0)
    ax.set_title(t+r' $\quad$ '+('%.2f'%((c<0).mean()*100))+r'\% positive',fontsize=10,pad=4)
key(fig,['#1f77b4','#d62728'],['Period 3',r'$\lambda_{\max}>5\times10^{-4}$'],.964,2)
fig.savefig('FigS3.pdf',dpi=450)
