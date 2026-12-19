from pathlib import Path
s=Path('movie.py').read_text().replace("fps=30","fps=24").replace("name=['fine','holds'][part];d,uu=inputs(name)","name='stressrun';d=get('baseline');uu=np.memmap(name+'/u.f32',dtype='f',mode='r').reshape(-1,len(X),2)")
s=s.replace("title='Pressure cycle'","title='von Mises stress   /   R3 pressure cycle'").replace("Follow the orange diaphragm in body 3. The dashed line marks the resting tip.","The colors show peak stress within each element. The dashed line marks the resting tip.").replace("Max. principal strain","von Mises stress (MPa)").replace('0,55','0,11').replace("[0,25,55],['0%','25%','55%']","[0,5.5,11],['0','5.5','11']")
s=s.replace("fc=slate,ec=ink,lw=.65","fc='none',ec=ink,lw=.36,zorder=4").replace('mods.append((sg,q,z,e))',"""whole=PolyCollection([],cmap=cl,clim=(0,11),edgecolors='face',linewidths=.34,antialiaseds=True,zorder=2)
    ax.add_collection(whole)
    mods.append((sg,q,z,e,whole))""").replace('for sg,q,z,e in mods:',"""stress=fields(uu[ix],slice(None))[1]
    assert abs(stress.max()-state[13])<.01,(ix,stress.max(),state[13])
    for sg,q,z,e,whole in mods:
        whole.set_verts(Y[tri]*[1,sg]);whole.set_array(stress)""").replace('v=fields(uu[ix],elems)[0]','v=stress[elems]').replace("mm.set_data(*(Y[mem]*[1,sg]).T)","mm.set_visible(False)").replace("ft(.766,.196,'Body 3 extension'","ft(.766,.196,'Whole arm peak'").replace("f'{state[20]:+.2f} mm'","f'{state[13]:.2f} MPa'").replace("fn=f'part{part}.mp4'","fn='out/SpiRob-R3-stress.mp4'").replace('for part in [0,1]','for part in [0]').replace("qa/movie-","qa/stress-").replace('keys[-1][0]*fps','20*fps').replace('frame(k2/fps)','frame(k2/fps*1.6)').replace("([0,6.5,14,23.5,31]","([0,6.5,14,23.5,31]")
Path('stressmovie.py').write_text(s)
