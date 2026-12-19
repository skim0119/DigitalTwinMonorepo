import snap as v
from PIL import Image,ImageDraw
import numpy as np
pic=Image.new('RGB',(2400,996),'white')
def label(x,y,t,sz,b=False,col=v.ink):
 ImageDraw.Draw(pic).text((x,y),t,font=v.font(sz,b),fill=col,anchor='lm')
label(55,68,'One degree of twist    /    The wrinkles reorganize after the hub stops',23,True)
label(55,143,'Hub held at 40° from 0.800 ms onward     •     All four frames are solved states     •     Red crests, blue troughs',15,False,v.gray)
for k,i in enumerate([300,368,400,799]):
 a=v.frame(i)
 x=605*k
 pic.paste(a.crop((1015,178,1447,609)).resize((538,538)),(x+26,187))
 pic.paste(a.crop((24,720,755,957)).resize((575,186)),(x+11,789))
 label(x+146,748,f'{v.D[i,0]:.3f} ms',18,True)
pic.save('transient/timeline.png');pic.resize((960,398)).save('checkt.png')
