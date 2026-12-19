import trimesh as tm, numpy as np
m=tm.load('SpiRob-R2.stl')
print(m.is_volume,m.is_watertight,m.body_count,m.volume,m.bounds,m.euler_number)
from PIL import Image,ImageDraw,ImageFont
im=Image.new('RGB',(1800,1000),'#f3f6f8')
d=ImageDraw.Draw(im)
def label(x,y,t,size=30,c='#13344a'):
 d.text((x,y),t,font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf',size),fill=c)
label(60,36,'SpiRob   /   Integral pneumatic fold',52)
label(60,119,'L1    •    Longitudinal sections through the third body',32)
for i,angle in enumerate([0,np.pi/6]):
 x=450+900*i
 label(x-390,207,['Between tendon holes','Through two tendon holes'][i],33)
 s=m.section([np.sin(angle),0,np.cos(angle)],[0,0,0])
 def xy(a,b):return (x+22*a,580-22*(b-51))
 paths=[[(p[0]*np.cos(angle)-p[2]*np.sin(angle),p[1]) for p in l] for l in s.discrete]
 from shapely.geometry import Polygon
 for l in sorted(paths,key=lambda l:-Polygon(l).area):
  d.polygon([xy(*p) for p in l],fill='#156e72',outline='#103e50',width=2)
 if i:
  for h in [1,-1]:
   d.line([xy(h*(15-y/27),y) for y in [37,65]],fill='#ee9b2c',width=7)
 from PIL import ImageDraw
 ImageDraw.floodfill(im,xy(0,51),'#b1defa' if False else (177,222,250))
d.rectangle((0,0,1800,265),fill='#f3f6f8')
label(60,36,'SpiRob   /   Integral pneumatic fold',52)
label(60,119,'L1    •    Longitudinal sections through the third body',32)
label(60,207,'Between tendon holes',33)
label(960,207,'Through two tendon holes',33)
d.rectangle((0,893,1800,1000),fill='#f3f6f8')
label(60,920,'Teal   /   TPU',30,'#156e72')
label(470,920,'Blue   /   Air from base',30,'#296f9b')
label(1050,920,'Gold   /   Tendon centerlines',30,'#b36b12')
im.save('R2-section.png')
im.resize((810,450)).save('r2s.png')
