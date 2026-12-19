import numpy as np,sys,os,pickle,subprocess
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import patheffects as pe
from pathlib import Path
from metrics import get,info,crossings,branches
sys.path.extend(['../mechanism','../folds'])
from geometry import X,ii,seq,loop,L,points,active
m=pickle.load(open('../folds/target16.cache','rb'))[0]
ink='#102c45';sub='#46627b';light='#dae5ee';blue='#185ba2';teal='#00776d';air='#a8e6dd';orange='#c24c17';warm='#f5a14a';slate='#91aec5';red='#a82f41';grey='#f0f5f8'
cl=LinearSegmentedColormap.from_list('scientific',['#193958','#2764a2','#189795','#86d09b','#ffdc69','#f87737','#b11e3f'])
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':ink,'axes.labelcolor':ink,'xtick.color':sub,'ytick.color':sub,'axes.titleweight':'bold','axes.titlepad':10,'axes.titlesize':14,'axes.edgecolor':'#bdcfde','axes.spines.top':False,'axes.spines.right':False,'xtick.labelsize':10.8,'ytick.labelsize':10.8,'axes.axisbelow':True,'grid.color':'#e0eaf0','pdf.fonttype':42,'lines.linewidth':2,'xtick.major.size':3,'ytick.major.size':3,'path.simplify':False,'figure.max_open_warning':40})
def inputs(name):
 d=get(name)
 q=np.memmap(name+'/u.f32',dtype='f',mode='r').reshape(-1,len(X),2)
 assert len(q)==len(d)
 return d,q
idx=2;R,H=points(idx)
j,k=ii[idx];out=np.array(loop)[::-1];out=out[np.where(out==j)[0][0]:np.where(out==k)[0][0]+1]
a,b=[np.argmin(np.linalg.norm(X[seq]-[1.875-p*np.tan(np.deg2rad(.2)),p],axis=1)) for p in X[[j,k],1]]
inner=seq[a:b+1];mem=inner[np.where(inner==R)[0][0]:np.where(inner==H)[0][0]+1]
ids=m.ids[:,::2]//2
tri=ids[:,[0,3,1,4,2,5]]
elems=(X[tri,1].mean(1)>X[j,1])&(X[tri,1].mean(1)<X[k,1])
def fields(u,e):
 G=m.G[e];V=u.ravel()[m.ids[e]]
 a,b,c,d,h=np.moveaxis((G@V[:,None,:,None])[...,0]+[1,0,0,1,1],-1,0)
 J=(a*d-b*c)*h
 g=np.hypot(a+d,b-c)/2;w=np.hypot(a-d,b+c)/2
 stretch=np.maximum(g+w,h)
 s=(g+w)**2;t=(g-w)**2;r=h*h
 vm=m.mu/J*np.sqrt(((s-r)**2+(r-t)**2+(s-t)**2)/2)
 return (stretch.max(1)-1)*100,vm.max(1)
def colors(t):return blue if t==0 else orange
def white(t):t.set_path_effects([pe.withStroke(linewidth=3,foreground='white')])
