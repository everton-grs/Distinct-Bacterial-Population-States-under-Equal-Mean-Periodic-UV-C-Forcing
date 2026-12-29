"""Generate the comparison for the three contiguous intervals on row 305."""
import numpy as np
import matplotlib as mpl
mpl.use('pgf')
from matplotlib import pyplot as plt
mpl.rcParams.update({'font.family':'serif','font.size':10,'pgf.texsystem':'pdflatex',
                     'pgf.rcfonts':False,'pgf.preamble':r'\usepackage{amsmath,amssymb,txfonts}\usepackage[T1]{fontenc}'})
def series(name,k,key):
    d=np.genfromtxt(name+'.csv',names=True,delimiter=',')
    z=d[(d['i'+k]==305*(4 if k else 1))&(d['Omega_ratio']>1.686)&(d['Omega_ratio']<1.697)]
    return z['Omega_ratio'],z['lambda_'+key]*1000
x,y=series('boundary','','80_180')
u,v=series('refined','4','2560_720')
fig,ax=plt.subplots(figsize=(7.1,2.83))
fig.subplots_adjust(left=.103,bottom=.228,right=.98,top=.805)
ax.axhspan(-.3,.3,color='#dcdee2')
ax.axhline(0,color='#8d9299',lw=.6)
ax.scatter(x,y,s=86,facecolors='none',edgecolors='#b33e0b',linewidth=1.6,label='Original grid and integration',zorder=4)
ax.scatter(u,v,s=24,marker='s',color='#104f75',label='Refined grid and integration',zorder=5)
ax.annotate('Period 5 after refinement',xy=(u[8],v[8]-.5),xytext=(1.6937,-6.8),ha='center',size=9.3,arrowprops={'arrowstyle':'->','lw':.8})
ax.set(xlim=(1.68555,1.69687),ylim=(-10.2,6.5),yticks=[-9,-6,-3,0,3,6],ylabel=r'$10^3\,\lambda_{\max}$',xlabel=r'Normalized angular frequency, $\Omega/\Omega_{\mathrm{bio}}$')
ax.set_xticks(np.arange(1.686,1.697,.002))
ax.spines[['top','right']].set_visible(False)
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.37),frameon=False,ncol=2,handletextpad=.25)
import subprocess
from pathlib import Path
from shutil import copyfile
fig.savefig('plot.pgf')
Path('plot.tex').write_text(r'''\documentclass{article}
\usepackage{amsmath,amssymb,txfonts}
\usepackage[T1]{fontenc}
\usepackage{pgf}
\usepackage[paperwidth=7.1in,paperheight=2.83in,margin=0pt]{geometry}
\pagestyle{empty}
\begin{document}
\noindent\input{plot.pgf}%
\end{document}
''')
subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','plot.tex'],check=True)
copyfile('plot.pdf','../FigS1.pdf')
