import snap as v
from PIL import Image,ImageDraw
import numpy as np,ctypes as ct
pics=[]
for j in range(300,799,4):
 data,_=v.fields(v.Q[j]);data[:,:,3]=.5+data[:,:,2]/1.6
 im=np.full((640,640,3),255,dtype='uint8')
 v.view.render(640,640,*v.ptr(im),len(v.rr),len(v.tt),*v.ptr(data,v.tone),*map(ct.c_double,[np.pi/2,0.,29,320,320,1,-1,np.deg2rad(40)]))
 img=Image.new('RGB',(400,456),'white')
 img.paste(Image.fromarray(im).resize((390,390),Image.Resampling.LANCZOS),(5,4))
 d=ImageDraw.Draw(img)
 d.text((200,412),f'Hub fixed at 40°     /     {v.D[j,0]:.3f} ms',fill=v.ink,font=v.font(9,True),anchor='mm')
 d.text((200,439),'Red = crest     •     Blue = trough',fill=v.gray,font=v.font(8,False),anchor='mm')
 if not pics:pal=img.quantize(colors=192)
 pics.append(img.quantize(palette=pal,dither=Image.Dither.NONE))
pics[0].save('transient/wrinkles.gif',save_all=True,append_images=pics[1:],duration=[700]+[60]*93+[40]*30+[1200],loop=0)
