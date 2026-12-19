from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from pypdf import PdfReader,PdfWriter,Transformation
import io,os
W,H=612.,792.
tmp=Path('tmp/pdfs')
out=Path('output/pdf/SpiRob-R3-extension-mechanism.pdf')
fonts=Path('../femenv/lib/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf')
for name,file in [('D','DejaVuSans.ttf'),('DB','DejaVuSans-Bold.ttf')]:
 pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
for name,file in [('A','Arial.ttf'),('B','Arial Bold.ttf')]:
 pdfmetrics.registerFont(TTFont(name,'/System/Library/Fonts/Supplemental/'+file))
ink='#142F47';body='#213E54';muted='#445f74';light='#ccdae2';teal='#006e66';orange='#b54113';bg='#eaf5f4';tint='#eff4f7'
c=canvas.Canvas(str(tmp/'text.pdf'),pagesize=(W,H))
figs=[[],[],[],[]];titles=[]
def txt(x,y,t,size=11.4,font='A',col=ink,align='left'):
 width=pdfmetrics.stringWidth(t,font,size)
 if align=='right':x-=width
 if align=='center':x-=width/2
 assert x>5 and x+width<W-5,(t,x,width)
 c.setFillColor(HexColor(col));c.setFont(font,size);c.drawString(x,H-y,t)
def paragraph(x,y,t,w=528,size=11.4,leading=15.3,col=body,font='A',limit=None):
 lines=simpleSplit(t,font,size,w)
 for k,s in enumerate(lines):txt(x,y+k*leading,s,size,font,col)
 if limit and y+(len(lines)-1)*leading>limit:print('OVERFLOW',y,t[:35],y+(len(lines)-1)*leading,limit)
 return y+len(lines)*leading
def rule(x0,x1,y,col=light,weight=.7):
 c.setLineWidth(weight);c.setStrokeColor(HexColor(col));c.line(x0,H-y,x1,H-y)
def box(x,y,w,h,color):
 c.setFillColor(HexColor(color));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def start(page,section,title,lead):
 global n
 n=page;titles.append(title)
 txt(42,32,'SPIROB   /   R3',10,'DB',teal)
 txt(570,32,section.upper(),9,'DB',muted,'right')
 rule(42,570,45)
 txt(41,81,title,23.6,'DB')
 paragraph(42,106,lead,size=12.35,leading=16.25,col=body,limit=139)
 rule(42,570,750)
 txt(42,768,'MECHANISM NOTE     /     12 DEC 2026',8.15,'DB',muted)
 txt(570,768,f'0{n}    /    04',8.5,'DB',muted,'right')
def head(y,t):txt(42,y,t,13.4,'DB')
def fig(name,y):
 figs[n-1].append((name,y))
def caption(y,s,limit=None):
 paragraph(42,y,s,size=9.55,leading=12.5,col=muted,limit=limit)
def table(y,labels,x,rows,rh=23,highlight=None):
 box(42,y,528,23,ink)
 for i,h in enumerate(labels):txt(x[i],y+15.2,h,9.3,'DB','#FFFFFF','right' if i else 'left')
 for j,row in enumerate(rows):
    h=y+23+rh*j
    if highlight is not None and j==highlight:box(42,h,528,rh,bg)
    elif j%2==1:box(42,h,528,rh,'#f4f7f9')
    for i,v in enumerate(row):
        txt(x[i],h+rh*.67,v,10.7,'B' if j==highlight or not i else 'A',teal if j==highlight else ink,'right' if i else 'left')
 rule(42,570,y+23+len(rows)*rh)
def note(y,h,label,text):
 box(42,y,528,h,bg);box(42,y,3,h,teal)
 txt(56,y+18,label,10.45,'DB',teal)
 paragraph(56,y+36,text,w=499,size=10.95,leading=14.1,limit=y+h-6)
def ref(y,title,url):
 txt(42,y,title,9.2,'A',teal)
 c.linkURL(url,(42,H-y-4,42+pdfmetrics.stringWidth(title,'A',9.2),H-y+10),relative=0,thickness=0)
start(1,'01   /   The moving part','How SpiRob R3 extends',
'Air pressure pushes a folded wall inside each active body toward the tip. As the wall turns outward, it carries the next joint forward. Sixteen small changes in length add up along the arm.')
head(155,'How an inverted cone moves the joint')
fig('body3',167)
caption(482,'Body 3 in longitudinal section, with the base on the left and the tip on the right. Both views use the same scale. The model has slack tendons. Blue is TPU, turquoise is air, and orange marks the flexible wall.',503)
rule(42,570,516)
for y,num,heading,t in [
(539,'1','One inlet supplies all 16 chambers.',
 'Air enters at the base and flows through a shared central passage. A 1.25 mm seal inside body 19 separates this passage from the vent at the tip. The six tendon paths run outside the air chambers.'),
(603,'2','The recessed wall bends and stretches.',
 'Air pushes perpendicular to the chamber walls. The thick rim resists motion, so the thin conical diaphragm (orange) bows toward the tip. In body 3 its inner edge, the hub, moves past the rim.'),
(667,'3','The moving hub advances the next joint.',
 'The hub and the downstream shoulder are one continuous piece of TPU. Body 3 gains 6.86 mm in length while its largest outside diameter changes by only about 0.02 mm in the simulation.')]:
 txt(42,y,num,13.4,'DB',teal);txt(66,y,heading,11.85,'DB')
 paragraph(66,y+18,t,w=501,size=11.2,leading=14.6,limit=y+49)
txt(42,734,'All dimensions and pressures are model results for R3. Printed performance has yet to be measured.',9.5,'B',muted)
c.showPage()
start(2,'02   /   Mechanics','Why the cone can snap through',
'As the cone flattens, it can take less pressure to hold the hub farther forward. At a fixed supply pressure, the hub may then jump to a new position.')
head(156,'Track the same two points on body 3')
paragraph(42,176,'Measure the hub and rim markers from the upstream shoulder, along the arm axis. The signed distance is the hub position minus the rim position. Its change of sign shows the diaphragm turning outward.',limit=196)
table(206,['Gauge pressure','Rim (mm)','Hub (mm)','Hub minus rim','Body length'],[52,235,323,448,559],[
['0 psi','10.95','6.76','-4.19 mm','17.20 mm'],
['10 psi','11.39','8.19','-3.20 mm','18.68 mm'],
['15 psi','11.84','13.00','+1.16 mm','23.49 mm'],
['23.45 psi','12.09','13.59','+1.50 mm','24.06 mm']],rh=21.3,highlight=3)
paragraph(42,334,'The signed axial separation increases by 5.69 mm, about 83% of the 6.86 mm stroke. The other 1.17 mm comes from deformation between the two markers and their respective shoulders.',limit=354)
head(384,'The larger and smaller bodies behave differently')
fig('branch',394)
caption(608,'Separate displacement-controlled module calculations. Each module includes its adjacent neck portions. Dots show sampled equilibria, with the vertical scale limited to 30 psi for clarity.',630)
paragraph(42,650,'For body 3, the sampled pressure peaks near 10.6 psi and falls to 4.2 psi before rising again. Under pressure control the diaphragm may skip part of this descending segment and snap to a longer shape. This is an elastic instability of the geometry. It does not require TPU to yield. [1]',size=11.15,leading=14.5,limit=685)
paragraph(42,704,'These turning points belong to the isolated module. The full arm shares a single pressure supply, and the tendons couple the bodies. Its switching pressure, speed and return path remain unmeasured.',size=11.15,leading=14.5,limit=730)
c.showPage()
start(3,'03   /   Whole-arm motion','Where the 67.07 mm comes from',
'With the tendons slack, the model reaches 25% extension at 23.45 psi. The first eight bodies supply 49.11 mm, or 73% of the travel. The narrower bodies near the tip open less.')
fig('arm',142)
caption(315,'Both sections use the same scale. Bodies 1 through 13, 15, 17 and 19 contain diaphragms. At 23.45 psi, the hub passes the rim in bodies 1 through 10. The other six active bodies extend without fully reversing the slope.',333)
fig('stroke',350)
caption(562,'The shaded interval spans the large change from 5.06% extension at 10 psi to 19.12% at 15 psi. The model resolves the two endpoints. It does not establish the path between them.',579)
head(604,'The bending joints contribute very little axial motion')
paragraph(42,625,'At the 25% target, the 16 active bodies add 67.10 mm. The four passive bodies add 0.03 mm. The necks and base segment shorten by 0.06 mm in total. This supports keeping the original necks as bending joints while the bodies supply extension.',size=11.35,leading=14.6,limit=658)
note(671,64,'Why pressure can do axial work',
'For slow, lossless motion, p dV = dU + F dx. As the cavity grows from 10.57 to 21.04 mL, gauge pressure p does work to store elastic energy U in the TPU and move against a load F. [2]')
c.showPage()
start(4,'04   /   Load and limits','Tendon preload changes the stroke',
'Even with the arm straight, equal tendon tension opposes extension. The drive must let the lines pay out as the bodies lengthen. Unequal tension also bends the arm.')
table(146,['Tension per line','Pressure','Arm extension','Peak strain','Peak stress'],[52,235,357,458,559],[
['Slack','23.45 psi','25.00%','37.9%','7.89 MPa'],
['0.10 kgf','23.45 psi','17.47%','34.8%','7.27 MPa'],
['0.10 kgf','38.35 psi','25.00%','47.2%','9.86 MPa'],
['0.10 kgf','40.00 psi','25.53%','48.5%','10.12 MPa']],rh=22,highlight=2)
caption(274,'In the three preloaded cases, six lines at 0.10 kgf each apply a combined 5.88 N. The model distributes that compressive load over the distal end. Extension is relative to the unloaded length of 268.30 mm.',293)
head(318,'Body 3 at 25% whole-arm extension and 38.35 psi')
fig('local',328)
caption(531,'The circles mark the peak elements near the outer turn of the diaphragm in the deformed section. Peak strain is the largest local stretch minus one. The arm extends 25% while this small region stretches about 47%.',550)
head(573,'What to verify on a printed arm')
paragraph(42,593,'Track the two ends of body 3 and the overall tip while recording pressure, tendon tension and payout during inflation and unloading. A jump in local length would support snap-through. Compare the return curve and residual length, then check the fold and thin distal necks for leakage.',size=10.95,leading=14,limit=628)
paragraph(42,644,'The axisymmetric finite element model assumes a fixed base and isotropic neo-Hookean TPU 95A (E = 20 MPa, ν = 0.47). It omits guide holes, print layers, self-contact, gas dynamics and damage. Without printed material tests, these estimates cannot establish a safe pressure or cycle life.',size=10.25,leading=13.2,col=muted,font='D',limit=688)
rule(42,570,696)
txt(42,711,'R3 simulation records and supporting literature',9.7,'DB')
txt(42,725,'Data from the R3 16-cone pressure sweep, isolated-module traces, preload solutions and final-state stress atlas.',9.15,'A',muted)
ref(739,'[1] Electropneumatic Oscillators Using Nonlinear Inflatables','https://doi.org/10.1002/aisy.202400695')
tt='[2] Wang et al., Ultralong Stretchable Soft Actuator (2023)'
txt(570,739,tt,9.2,'A',teal,'right')
c.linkURL('https://doi.org/10.1186/s10033-023-00835-3',(570-pdfmetrics.stringWidth(tt,'A',9.2),H-743,570,H-729),relative=0,thickness=0)
c.showPage();c.save()
reader=PdfReader(tmp/'text.pdf');writer=PdfWriter()
for i,page in enumerate(reader.pages):
 for nm,y in figs[i]:
    fg=PdfReader(tmp/(nm+'.pdf')).pages[0]
    page.merge_transformed_page(fg,Transformation().translate(tx=42,ty=H-y-float(fg.mediabox.height)))
 writer.add_page(page);writer.add_outline_item(titles[i],i)
writer.add_metadata({'/Title':'How SpiRob R3 extends','/Subject':'Pressure, diaphragm inversion and tendon preload in the 16-cone SpiRob','/Author':'SpiRob design study'})
with open(out,'wb') as stream:writer.write(stream)
print(out,out.stat().st_size,'bytes')
