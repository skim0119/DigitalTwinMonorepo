from viz import *
from classify import get as readcase, bodies,zones, locate
import csv,json,hashlib
folder=Path('out/records');folder.mkdir(exist_ok=True)
names=['fine','slow','baseline','lower','holds']
def summaries():
 with open(folder/'loops.csv','w') as fp, open(folder/'crossings.csv','w') as fe:
    w=csv.writer(fp);w.writerow('case steps psi_mm normalized_area_percent max_separation_mm p_at_max_psi cross3_up_psi cross3_down_psi pressure_work_mJ rayleigh_loss_mJ end_mm min_mm max_mm peak_principal_strain_percent vonMises_MPa'.split())
    cs=csv.writer(fe);cs.writerow('case body crossing time_s pressure_psi tip_travel_mm tip_speed_mm_s'.split())
    for n in names:
        d=get(n);o=info(n)
        if o:w.writerow(o)
        for i,y in enumerate(d[:,38:].T):
            for j,r in enumerate(crossings(d,y)):cs.writerow([n,np.where(active)[0][i]+1,'opening' if j%2==0 else 'closing',*r[[1,4,5,7]]])
 allrows=[]
 with open(folder/'slice-audit.csv','w') as file, open(folder/'chambers.csv','w') as fs:
    cw=csv.writer(fs);cw.writerow(['case','body',*['L_mm_'+s.replace(' ','_') for s in zones]])
    sw=csv.writer(file);sw.writerow(['case','layers','h','mass_g','support_path_m','pneumatic_support_m','pneumatic_chambers_hit','fold_support_m','deep_folds_hit','fold_max_insertion_mm','support_in_guides_m','tip_vent_support_m','first_fold_layer','last_fold_layer','warning'])
    for base in ['side','tilt','tip']:
        for method in ['none','all','bed','tree']+(['b85','b94'] if base=='side' else []):
            case=base+'-'+method
            path=Path('slices')/case
            info1=json.load(open(path/'result.json'))['sliced_plates'][0]
            q=np.memmap(path/'samples.bin','f',mode='r').reshape(-1,14)
            f=(q[:,7]<=3)&np.isin(q[:,6],[3,4])
            h=q[f]
            mins=maxs=0;mx=0.
            if len(h):
                rad=bodies[h[:,5].astype(int)-1,1,1]
                mx=max(rad-h[:,4]);mins=int(min(h[:,11]));maxs=int(max(h[:,11]))
            sup=np.loadtxt(path/'support.csv',delimiter=',',skiprows=1)
            for i,z in enumerate(sup):cw.writerow([case,i+1,*z])
            su=sup.sum(axis=0)*.001
            layers=int(np.fromfile(path/'tool.bin','f',offset=(os.stat(path/'tool.bin').st_size-40))[-1])
            row=[case,layers,round(info1['total_predication']/3600,3),round(info1['filaments'][0]['total_used_g'],2),sum(su),su[1]+su[2],(sup[:,1]>0).sum(),su[3]+su[4],(sup[:,4]>0).sum(),round(mx,4),su[5],su[6],mins,maxs,info1['warning_message']]
            sw.writerow(row);allrows.append(row)
            if method in ['all','tree','b94'] and base=='side':
                with open(folder/(case+'-support-by-layer.csv'),'w') as fw:
                    ww=csv.writer(fw);ww.writerow(['layer','z_mm',*['L_mm_'+s.replace(' ','_') for s in zones]])
                    acc=np.zeros((layers+1,len(zones)));zz=np.zeros(layers+1)
                    sel=q[q[:,7]<=3];li=sel[:,11].astype(int)
                    np.add.at(acc,(li,sel[:,6].astype(int)),sel[:,8]);zz[li]=sel[:,10]
                    for i in np.where(zz)[0]:ww.writerow([i,round(zz[i],3),*acc[i].round(4)])
 d,p,R=readcase('side-b94');a=np.load(d/'unbacked.npz');p=a['p'];xy=a['xy'];wet=a['dist'];fd=a['fd']
 with open(folder/'side-b94-overhangs.csv','w') as fw:
    cw=csv.writer(fw);cw.writerow(['rank','layer','z_mm','body','mean_axial_mm','mean_radius_mm','path_length_mm','mean_air_distance_mm','mean_fold_distance_mm','role','X0_mm','Y0_mm','X1_mm','Y1_mm'])
    hits=np.bincount(p[:,5].astype(int),weights=p[:,3])
    for rank,k in enumerate(np.argsort(-hits)):
        if hits[k]<.4:break
        hit=p[:,5]==k;m=p[hit]
        typ=['','support','interface','transition','overhang','bridge','outer','inner','other'][int(m[0,4])]
        cw.writerow([rank+1,int(m[0,7]),round(float(m[0,2])+.08,3),int(xy[hit,2][0]),*xy[hit,:2].mean(axis=0).round(3),round(hits[k],4),round(wet[hit].mean(),3),round(fd[hit].mean(),3),typ,*m[0,:2].round(3),*m[-1,:2].round(3)])
if __name__=='__main__':summaries()
