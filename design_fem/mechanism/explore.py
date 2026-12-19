from graphics import *
import io,re
mpl.rcParams['svg.fonttype']='none'
def render_svg(f,idx):
    io1=io.StringIO()
    f.savefig(io1,format='svg',metadata={'Date':None})
    plt.close(f)
    t=io1.getvalue()
    t=t[t.index('<svg '):]
    t=re.sub(r'(<svg .*?)width=".*?" height=".*?"',r'\1',t,count=1)
    t=re.sub(r'\bid="([^"]+)"',rf'id="s{idx}_\1"',t)
    return t.replace('href="#',f'href="#s{idx}_').replace('url(#',f'url(#s{idx}_')
def compare(s,k):
    f=fig(528,240)
    for i,v in enumerate([X*0,s]):
        ax=f.add_axes([.012+.505*i,0,.47,.99])
        drawone(ax,v,not i,False)
        Y=body(v);g=Y[H,0]-Y[R,0];l=Y[ii[2,1],0]
        label(ax,*Y[R],18.0+i,11.5,'Rim',ink)
        label(ax,*Y[H],19.8,6.4,'Hub',orange)
        ax.text(l/2,-19.3,f'{l:.2f} mm',size=10.3,ha='center',weight='bold')
        ax.set_xlim(-2.1,27.2)
    return render_svg(f,k)
def perbody(s,k):
    f=fig(420,177)
    ax=f.add_axes([.112,.25,.858,.7]);ex=strokes(s)[0]
    ax.bar(np.arange(1,21),ex,color=[orange if i==2 else teal if active[i] else secondary for i in range(20)],width=.78)
    ax.set(xticks=[1,3,5,8,12,16,20],xticklabels=[1,3,5,8,12,16,20],yticks=[0,2,4,6,8],ylim=(0,9.5),xlim=(.1,20.9),xlabel='Body number from base',ylabel='Body extension (mm)')
    ax.grid(axis='y')
    ax.text(3,ex[2]+.29,f'{ex[2]:.2f}',ha='center',size=8.5,color=orange,weight='bold')
    return render_svg(f,k+30)
def armview(s,k):
    f=fig(700,100)
    ax=f.add_axes([.006,0,.987,1]);ax.axis('off');ax.set_aspect('equal')
    ax.set_xlim(-1,354);ax.set_ylim(-25,25);Y=X+s
    for sign in [1,-1]:
        ax.fill(Y[seq,1],sign*Y[seq,0],fc=air,ec='none')
        ax.fill(Y[loop,1],sign*Y[loop,0],fc=wall,ec=ed,lw=.45)
    ax.axvline(L,ls='--',lw=1.1,color=secondary)
    for sign in [1,-1]:
        ax.plot(Y[mem,1],Y[mem,0]*sign,color=orange,lw=1.55)
    ax.axvline(Y[ii[-1,1],1],color=teal,lw=1.35)
    return render_svg(f,k+60)
styles="""
*{box-sizing:border-box}body{font:16px/1.45 Arial,Helvetica,sans-serif;background:#fff;color:#132f47;margin:auto;padding:28px 24px;max-width:1120px}
header{display:flex;justify-content:space-between;color:#007266;font-weight:bold;letter-spacing:1.3px;border-bottom:1px solid #cadbe2;padding-bottom:10px;font-size:13px}
h1{font-size:clamp(26px,3vw,34px);line-height:1.16;margin:18px 0 6px}p{margin:0 0 14px}h2{font-size:18px;margin:0 0 5px}
nav{display:grid;grid-template-columns:repeat(10,1fr);gap:5px;margin:6px 0 12px}label{display:block;background:#eef3f7;padding:9px 2px;text-align:center;cursor:pointer;border-radius:4px;font-weight:bold}
label:hover{background:#d1e4e9}input{width:1px;height:1px;position:absolute;clip-path:inset(50%);overflow:hidden}
section{display:none}svg{display:block;width:100%;height:auto}svg text{font-family:Arial,Helvetica,sans-serif!important;font-size:11px!important}.flex>div:first-child svg text{font-size:12px!important}
ul{padding:12px 0;margin:8px 0 18px;display:grid;grid-template-columns:repeat(4,1fr);list-style:none;background:#eaf5f4;row-gap:9px}li{padding-left:16px;font-size:14px;color:#37576b}li b{display:block;font-size:24px;color:#006b62}
.flex{display:grid;grid-template-columns:1.09fr 1fr;gap:24px}.flex>div{min-width:0}small{display:block;font-size:14px;color:#405e74;line-height:1.45}
.twins{display:flex;justify-content:space-around;color:#34516b;font-weight:bold;font-size:14px;margin-top:8px}.slab{margin:16px 0 10px;padding-top:13px;border-top:1px solid #cadbe2}em{color:#b04011;font-weight:bold;font-style:normal}
footer{margin:16px 0 0;border-top:1px solid #cadbe2;padding:12px 0 0}
@media(max-width:760px){body{padding:15px}nav{grid-template-columns:repeat(5,1fr)}ul{grid-template-columns:repeat(2,1fr)}li b{font-size:21px}li{padding-left:10px}.flex{display:block}.flex>div+div{margin-top:18px}header{letter-spacing:.4px;font-size:11px}label{padding:10px 0}}
"""
pp=sorted([(0,0*X),*zip(b['P'],b['U']),(a['P'][0],a['U'][0])],key=lambda t:t[0])
inputs=labels=panels=''
for k,(p,s) in enumerate(pp):
    name=f'{p:.2f}' if k==5 else str(int(p))
    styles+=f'#p{k}:checked~nav [for=p{k}]{{background:#007569;color:#fff}}#p{k}:focus-visible~nav [for=p{k}]{{outline:3px solid #c24616}}#p{k}:checked~#case{k}{{display:block}}\n'
    inputs+=f'<input id="p{k}" name="pressure" type="radio" aria-label="{name} psi" {"checked" if k==5 else ""}>'
    labels+=f'<label for="p{k}">{name}</label>'
    Y=body(s);d=Y[H,0]-Y[R,0];dx=s[ii[-1,1],1]
    count=sum((X+s)[points(i)[1],1]>(X+s)[points(i)[0],1] for i in np.where(active)[0])
    status='ahead of' if d>0 else 'behind'
    panels+=f"""<section id="case{k}"><ul>
<li>Arm length<b>{L+dx:.2f} mm</b></li><li>Tip travel<b>{dx:.2f} mm</b></li>
<li>Overall extension<b>{dx/L*100:.2f}%</b></li><li>Body 3 gain<b>{strokes(s)[0][2]:.2f} mm</b></li></ul>
<div class="flex"><div><h2>Body 3 in longitudinal section</h2>
<div class="twins"><span>At rest</span><span>At {name} psi</span></div>
{compare(s,k)}
<small>The hub is <em>{abs(d):.2f} mm {status} the rim</em> along the axis. The orange line follows the air side of the diaphragm. Both views use the same scale.</small></div>
<div><h2>Stroke along the arm</h2>
<div style="margin:12px 0">{perbody(s,k)}</div>
<small><em>Body 3</em> is one of 16 active bodies. At {name} psi, {count} of the 16 hubs have passed their rims. Bodies 14, 16, 18 and 20 are passive.</small></div></div>
<div class="slab"><h2>Full arm at {name} psi</h2><small>The dashed line marks the resting tip. The green line marks its position at the selected pressure.</small>{armview(s,k)}</div></section>"""
t='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SpiRob R3 | How the diaphragm opens</title><style>'''+styles+'''</style><body>
<header><span>SPIROB &nbsp; / &nbsp; R3</span><span>AXISYMMETRIC FEM &nbsp; / &nbsp; SLACK TENDONS</span></header>
<h1>How the diaphragm opens</h1>
<p>Compare <b>10 and 15 psi</b> to see the hub move past the rim. As the cone opens toward the tip, the attached joint moves with it.</p>
<main aria-label="Pressure comparison"><b>Select gauge pressure (psi)</b>'''+inputs+'<nav aria-label="Gauge pressure in psi">'+labels+'</nav>'+panels+'''</main>
<footer><small>Each setting shows a computed equilibrium or the unloaded reference. The model does not resolve motion between states, including any snap-through. The assumed TPU 95A properties have yet to be measured. Pressure values are simulation inputs only.</small></footer></body></html>'''
file=Path('output/SpiRob-R3-pressure.html')
file.write_text(t)
print(file,file.stat().st_size)
