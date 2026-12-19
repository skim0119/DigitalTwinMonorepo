from math import *
import subprocess
from PIL import Image,ImageDraw,ImageFont
out=Image.new('RGB',(1800,1140),'#f4f6f7')
d=ImageDraw.Draw(out)
def label(x,y,t,size,b=False,color='#17314a'):
 d.text((x,y),t,font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',size),fill=color)
label(60,36,'SpiRob   /   Pneumatic link concepts',52,True)
label(60,111,'L1 scale   •   32.75 mm outer collar   •   Illustrative geometry only',29)
for j,(title,desc) in enumerate([('Round bellows','Two continuous annular folds'),('Diamond bellows','Alternating triangular facets'),('Guided bellows','Inner bellows with sliding posts')]):
 x=j*600
 label(x+52,192,title,37,True)
 label(x+52,244,desc,27)
 for state in range(2):
  h=14+4*state
  f=open('link.pov','w')
  def p(s):print(s,file=f)
  p('''#version 3.7;
global_settings{assumed_gamma 1}
background{color rgb <0.905,0.922,0.93>}
camera{orthographic location <0,37,-95> look_at <0,11,0> right x*54 up y*37}
light_source{<-45,65,-45> rgb 1.25 area_light x*12,z*12,4,4 adaptive 1}
light_source{<35,20,-30> rgb 0.48 shadowless}
#declare T=texture{pigment{rgb <.025,.41,.37>} normal{gradient y .09 scale .19} finish{ambient .21 diffuse .79 specular .2}}
#declare C=texture{pigment{rgb <.07,.133,.206>} normal{gradient y .07 scale .19} finish{ambient .28 diffuse .78 specular .18}}
#declare G=texture{pigment{rgb <.96,.44,.075>} finish{ambient .24 diffuse .75}}
''')
  def cyl(a,b,r,X=0,Z=0,t=''):
   p(f'cylinder{{<{X},{a},{Z}>,<{X},{b},{Z}>,{r} {t}}}')
  for a in [0,h+2]:
   p('difference{');cyl(a,a+2,16.375);cyl(a-1,a+3,2)
   for k in range(3):
    u=k*2*pi/3+.4
    cyl(a-1,a+3,1.05,14.6*cos(u),14.6*sin(u))
   p('texture{C}}')
  n=10 if j==1 else 150
  def pt(i,k):
   u=2*pi*(k+(.5 if j==1 and i%2 else 0))/n
   r=(12 if j==2 else 15.6)-(0 if i%2 else 3.3-state*.85)
   return f'<{r*cos(u)},{2+i*h/4},{r*sin(u)}>'
  p('mesh{')
  for i in range(4):
   for k in range(n):
    a,b,c,e=pt(i,k),pt(i,k+1),pt(i+1,k),pt(i+1,k+1)
    if i%2:a,b=b,a;c,e=e,c
    p(f'triangle{{{a},{b},{c}}} triangle{{{b},{c},{e}}}')
  p('texture{T}}')
  if j==2:
   for k in range(3):
    u=k*2*pi/3-.65
    X,Z=14.25*cos(u),14.25*sin(u)
    cyl(2,13,1.9,X,Z,'texture{C}')
    cyl(13,h+2,1.12,X,Z,'texture{G}')
  f.close()
  subprocess.run('povray -D +W1080 +H740 +A0.2 +Ilink.pov +Olink.png'.split(),check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  out.paste(Image.open('link.png').resize((540,370)),(x+30,285+state*390))
  label(x+55,290+state*390,['REST','EXTENDED'][state],19,True,'#16786c')
label(56,1070,'Both rows use the same scale. The 4 mm stroke is a design target, not a measured response.',29)
out.save('SpiRob-concepts.png')
