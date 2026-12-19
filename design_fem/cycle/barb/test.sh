set -e
for s in demo fine;do
(cd slices/side-$s && /Applications/QIDIStudio.app/Contents/MacOS/QIDIStudio --orient 0 --arrange 0 --slice 0 --outputdir "$PWD" demo.3mf > run.log 2>&1)
../../femenv/bin/python classify.py side-$s
../../femenv/bin/python risk.py side-$s
done
