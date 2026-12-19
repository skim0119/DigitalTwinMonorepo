import zipfile
from pathlib import Path
D=Path('inverse35')
with zipfile.ZipFile(D/'inverse-study.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for pat in ('notes.txt','solver.py','trial.py','rank.py','custom.py','zoom.py','formcheck.py','figures.py','*.json','*-?.log','path*.log','edge17.npz','path32_34.npz','cycles35.csv','search.csv','comparison35.pdf','forming.png','comparison35.png','fields35.png'):
  for f in D.glob(pat):z.write(f)
 for file in ('energy.cpp','freeze/load.cpp'):z.write(file)
 for f in ['Tcycle21','Ccycle21','Kcycle21','cycleedge17','cyclepath32_34','meshedge17','meshpath32_34']:
  root=Path('twist') if f[0] in 'TCK' else D
  for file in ['data.csv','000.npz','025.npz','050.npz']:
   p=root/'runs'/f/file
   if p.exists():z.write(p)
 z.writestr('replay.sh','''set -e
c++ -O3 -std=c++17 -fPIC -shared energy.cpp -o energy.dylib
c++ -O3 -std=c++17 -fPIC -shared freeze/load.cpp -o freeze/load.dylib
python3 inverse35/custom.py cycle edge17
python3 inverse35/custom.py cycle path32_34
python3 inverse35/figures.py
''')
with zipfile.ZipFile(D/'inverse-study.zip') as z:assert z.testzip() is None
