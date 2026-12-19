set -e
py="$PWD/../../femenv/bin/python"
q=/Applications/QIDIStudio.app/Contents/MacOS/QIDIStudio
"$py" -c "import qs;qs.mesh('side')"
(cd slices/side-tree && "$q" --load-settings 'machine.json;process.json' --load-filaments filament.json --orient 0 --arrange 0 --export-3mf "$PWD/review.3mf" ../side.stl > proj.log 2>&1)
"$py" block.py 94
(cd slices/side-b94 && "$q" --orient 0 --arrange 0 --slice 0 --outputdir "$PWD" block.3mf > run.log 2>&1)
"$py" classify.py side-b94
