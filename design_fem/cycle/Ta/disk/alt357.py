s=open('side357.py').read().replace('exec(s)','')
exec(s)
s=s[:s.index(' d,p=')]+''' return tm.creation.revolve(np.array([[0,-.3],[12,-.3],[12,15],[5,20],[2,21],[2,30],[0,30],[0,-.3]]),sections=96)
'''+s[s.index('with zipfile'):]
s=s.replace("support_threshold_angle='35'","support_threshold_angle='45',support_base_pattern_spacing='1.2',support_interface_top_layers='3'").replace('1 0 0 0 0 1 0 -1 0 0 134.9 -103.627','0.8660254 0 0.5 -0.5 0 0.8660254 0 -1 0 0 134.9 -103.627')
# rotate about each center
for i,x in enumerate([78.5,122.5,166.5]):
 pass
s=s.replace(' D.update(support_type',""" for x in [78.5,122.5,166.5]:
  a=a.replace('0 134.9 -103.627" printable',f'{x*(1-.8660254)+60} 134.9 {16.373-.5*x-.8660254*120}" printable',1)
 D.update(support_type""")
exec(s)
