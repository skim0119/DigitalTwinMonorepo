"""Render mirrored meridians and the measured tip response at equal pressure."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
from chamber import OUT

cases = [('R5','R5 slope','#465675'),('four','4 grooves','#8859ad'),
         ('one','1 inward groove','#b75a20'),('a14','1 outward arch','#00816c')]
fig=plt.figure(figsize=(12,7))
plt.rcParams.update({'text.color':'#152b46','font.size':12})
fig.text(.045,.92,'Single chamber under pressure',size=23,weight='bold')
fig.text(.045,.864,'Axisymmetric FEM   /   Section through the rotation axis   /   Blue shows the pressurized cavity')
readout=fig.text(.955,.92,'',ha='right',size=21,weight='bold')
chart=fig.add_axes([.075,.105,.60,.34])
chart.set(xlim=(0,5.05),ylim=(0,4.8),xlabel='Gauge pressure (psi)',ylabel='Axial travel (mm)')
chart.grid(color='#dce5ee')
chart.spines[['top','right']].set_visible(False)
cursor=chart.axvline(0,ls=':',color='#718297')
fig.text(.72,.41,'Deviation from linear',size=14,weight='bold')
fig.text(.72,.365,'Maximum error as % of travel',size=11)
items=[]
grid=np.linspace(0,5,501)
table=[grid]
for i,(name,label,col) in enumerate(cases):
    d=np.load(OUT/f'{name}-0.55.npz')
    p,x=d['curve'].T
    assert p[-1]>=5 and np.all(np.diff(p)>0)
    y=np.interp(grid,p,x)
    table.append(y)
    err=100*abs(y/y[-1]-grid/5).max()
    fig.text(.72,.30-i*.061,label,color=col,weight='bold')
    fig.text(.95,.30-i*.061,f'{err:.1f}%',ha='right',color=col,weight='bold')
    chart.plot(p,x,c=col,lw=2.5)
    dot,=chart.plot([],[],'o',color=col,ms=9,mec='white')
    center=.14+i*.24
    fig.text(center,.79,label,color=col,ha='center',weight='bold',size=15)
    val=fig.text(center,.744,'',ha='center',color=col,weight='bold')
    a=fig.add_axes([center-.115,.457,.23,.278])
    a.set(xlim=(-18,18),ylim=(-1,24),aspect='equal')
    a.axis('off')
    a.axhline(18.196,color='#9babbc',ls='--',lw=1)
    a.axvline(0,color='#8296aa',ls=':',lw=1)
    parts=[]
    for sign in (-1,1):
        air,=a.fill([0],[0],color='#98d9fa')
        solid,=a.fill([0],[0],color=col)
        parts.append((sign,air,solid))
    items.append((p,x,d['section'],int(d['wet']),parts,dot,val))
np.savetxt(OUT/'travel.csv',np.array(table).T,delimiter=',',fmt='%.5f',
           header='psi,'+','.join(k+'_mm' for k,_,_ in cases),comments='')
def draw(P):
    readout.set_text(f'{P:.2f} psi')
    cursor.set_xdata([P,P])
    for p,x,z,n,parts,dot,val in items:
        j=np.searchsorted(p,P,side='right')
        section=z[j-1]+(z[j]-z[j-1])*(P-p[j-1])/(p[j]-p[j-1])
        y=np.interp(P,p,x)
        val.set_text(f'+{y:.2f} mm')
        dot.set_data([P],[y])
        for sign,air,solid in parts:
            coords=section*[sign,1]
            solid.set_xy(coords)
            air.set_xy(np.vstack([[0,0],coords[:n]]))

if __name__=='__main__':
    draw(5)
    fig.savefig(OUT/'comparison.png',dpi=150)
    writer=FFMpegWriter(fps=15,codec='libx264',extra_args=['-pix_fmt','yuv420p','-crf','16'])
    with writer.saving(fig,OUT/'chamber.mp4',100):
        for P in np.interp(np.arange(150),[0,12,127,149],[0,0,5,5]):
            draw(P)
            writer.grab_frame()
