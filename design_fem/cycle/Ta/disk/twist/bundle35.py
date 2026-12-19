from pathlib import Path
import zipfile
D=Path('twist')
with zipfile.ZipFile(D/'study35.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for fn in ['comparison35.pdf','comparison35.png','fields35.png','cycles35.csv','diagnostics35.csv','methods35.txt','search.csv','best.json']:z.write(D/fn,fn)
 z.write(D/'runs/Sreturn/data.csv','rolling_return.csv')
 for k in 'TLKSHC':
  z.write(D/(k+'clear.csv'),'proximity/'+k+'.csv')
  for step in ('000','025','050'):z.write(D/'runs'/(k+'cycle21')/(step+'.npz'),'fields/'+k+'_'+step+'.npz')
 for fn in ('three.py','reset.py','curve3.py','trio/a_40.npz','freeze/load.cpp'):z.write(fn,'source/'+fn)
 z.writestr('source/disk.py',Path('disk.py').read_text().split('def run(')[0].replace('./energy.dylib','./freeze/load.dylib'))
 for fn in ['base.py','search.py','rank.py','adapt.py','opt.sh','verify.py','summary35.py','comparison35.py','diagnostics35.py','smooth35.py','clearance35.py','test35.py','best.json']:z.write(D/fn,'source/twist/'+fn)
 z.writestr('source/run.sh','''set -e
# From source/ with Python, NumPy, SciPy, Matplotlib and a C++ compiler.
mkdir -p twist/runs
c++ -O3 -std=c++17 -fPIC -shared freeze/load.cpp -o freeze/load.dylib
for k in T L K S H; do
 python3 twist/search.py cycle $k 21
 python3 twist/verify.py $k
done
python3 twist/smooth35.py 21
python3 twist/smooth35.py 27
python3 twist/comparison35.py
python3 twist/diagnostics35.py
''')
with zipfile.ZipFile(D/'study35.zip') as z:assert z.testzip() is None
