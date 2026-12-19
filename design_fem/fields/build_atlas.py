from atlas import *
import subprocess, multiprocessing as mp
groups=['Tendon pulling','Pressure','25% target','Equal preload','Other lines slack','Axial compression','Small bending','Profile study','Linear FEM','Transient','Exploratory']
def index():
    r=[]
    for fp in O.glob('*.npz'):
        a=np.load(fp)
        group=str(a['group']);k=fp.stem
        order=re.search(r'([\d.]+) psi',str(a['load']))
        p=float(order.group(1)) if order else 0
        sort=(groups.index(group),p,str(a['label']),str(a['load']),k)
        r.append((sort,k))
    return [k for _,k in sorted(r)]
def compute(order):
    headers=['page','case','study','model','load','method','turn_deg']
    for h in ['principal_strain_pct','von_Mises_MPa','principal_stress_MPa']:
        headers.extend([h,h+'_region',h+'_ref_z_mm',h+'_ref_r_mm',h+'_side'])
    results=[];bodyout=[]
    for page,k in enumerate(order,1):
        a=Map(k)
        row=[page,k,a.group,a.label,a.load,a.method,a.turn]
        for m in range(3):
            j,v,_=a.pick(m);i=j%len(a.t)
            lab=['pull','opposite'][j//len(a.t)] if a.turn>.01 else (['positive','negative'][j//len(a.t)] if a.group=='Small bending' else 'symmetric')
            row.extend([v,a.location(j),a.z[i],a.r[i],lab])
        results.append(row)
        for n in np.unique(a.body):
            vals=a.V[:,a.body==n].reshape(-1,4)
            bodyout.append([page,k,n,*vals[:,:3].max(0),vals[:,3].min()])
    for f,h,rr in [('peaks.csv',headers,results),('body-peaks.csv',['page','case','body_including_neck_before','strain_pct','VM_MPa','max_principal_MPa','min_principal_MPa'],bodyout)]:
        with open(f,'w') as out:
            wr=csv.writer(out);wr.writerow(h);wr.writerows(rr)
    return results
def single(pair):
    page,key=pair
    filename=ROOT/'pages'/('%03d.pdf'%page)
    a=Map(key)
    f=a.page(page)
    f.savefig(filename,dpi=215)
    if key in ['ax-40-0.15','ax-0-0.15','ax-23.4457-0.15','plus','target16','comp-5.88399','bellfine','ax-40-0.2']:
        f.savefig(key+'.png',dpi=155)
    plt.close(f)
    return str(filename)
def guide(rows):
    for n in range(0,len(rows),28):
        fig=plt.figure(figsize=(14,8.5))
        fig.text(.041,.941,'SpiRob    /    Stress and strain atlas',weight='bold',fontsize=21)
        fig.text(.955,.945,'Index  %d of %d'%(n//28+1,(len(rows)+27)//28),ha='right',size=12,color=teal,weight='bold')
        fig.text(.042,.901,'Use the sheet number in the upper right of each map. Peaks are calculated independently for each quantity.',size=11,color=muted)
        for j,r in enumerate([['Sheet','Study','Design','Load','Strain','Stress']]+[[v[0],v[2],v[3],v[4],fmt(v[7])+'%',fmt(v[12])+' MPa'] for v in rows[n:n+28]]):
            y=.85-j*.0276
            if j%2==0:fig.add_artist(Rectangle((.038,y-.008),.925,.0275,facecolor='#eaf1f4' if j else ink,zorder=0))
            for i,(x,v) in enumerate(zip([.046,.10,.239,.515,.869,.954],r)):
                fig.text(x,y,str(v),ha='right' if i>3 else 'left',fontsize=9.05 if i in (2,3) else 9.4,color='white' if j==0 else ink,weight='bold' if i==0 or j==0 else 'normal')
        fig.text(.042,.026,'Strain is maximum principal engineering strain. Stress is von Mises stress. Reduced bending and print assumptions limit interpretation.',color=muted,fontsize=9.5)
        yield fig
def build():
    order=index();results=compute(order)
    (ROOT/'pages').mkdir(exist_ok=True)
    with PdfPages('Index.pdf') as pdf:
        for fig in guide(results):
            pdf.savefig(fig);plt.close(fig)
    if '--index' in sys.argv:return
    with mp.get_context('spawn').Pool(3) as pool:
        files=[]
        for fname in pool.imap(single,list(enumerate(order,1))):
            files.append(fname)
            if len(files)%10==0:print(len(files),flush=True)
    subprocess.run(['pdfunite','Index.pdf',*files,'All-fields.pdf'],check=True)
    highlights=['ax-40-0.15','ax-23.4457-0.15','ax-0-0.15','ax-10-0.15','ax-30-0.15','ax-40-0.2','ax-23.4457-0.2','ax-0-0.2','comp-5.88399','target16','plus','extra','guarded','bellfine','basefine','balancedfine','widefine','full20','3d-0.36-10-0','ramp5-603']
    subprocess.run(['pdfunite',*[files[order.index(k)] for k in highlights],'Highlights.pdf'],check=True)
if __name__=='__main__':build()
