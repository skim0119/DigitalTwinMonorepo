import films as v
from PIL import Image,ImageDraw
v.prep(True)
pic=Image.new('RGB',(1960,820),'white')
v.draw=ImageDraw.Draw(pic)
v.txt(32,34,'Thin annulus   /   Candidate secondary buckling',23,v.ink,True)
v.txt(32,67,'0.24 mm   •   Identical camera and stress scale   •   Height ×2.5   •   30 × 150 spline spans',15,v.gray)
for i,t in enumerate([39,40]):
 img=v.frame(t,24,13)
 pic.paste(img.crop((7,183,987,606)),(980*i,245))
 v.draw=ImageDraw.Draw(pic)
 v.txt(245+490*i,106,['39°    /    3 crests    /    78.6 N·mm','40°    /    6 crests    /    76.5 N·mm'][i],17,v.ink,True,'mm')
pic.paste(img.crop((35,622,945,685)).resize((1274,88)),(343,663))
v.txt(490,389,'The change between equilibria is mesh-sensitive. The calculation excludes self-contact and material damage.',14,v.gray,a='mm')
pic.save('films/transition.png')
pic.resize((980,410)).save('trans.png')
