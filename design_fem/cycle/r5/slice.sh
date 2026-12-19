set -e
py="$PWD/../../femenv/bin/python"
q=/Applications/QIDIStudio.app/Contents/MacOS/QIDIStudio
"$py" -c "import qs;qs.mesh('side')"
(cd slices/side-tree && "$q" --load-settings 'machine.json;process.json' --load-filaments filament.json --orient 0 --arrange 0 --export-3mf "$PWD/review.3mf" ../side.stl > proj.log 2>&1)
"$py" block.py 94
"$py" - <<'PY'
import zipfile as z
with z.ZipFile('../five/R4-Five-no-timelapse.3mf') as ref,z.ZipFile('slices/side-b94/block.3mf') as a,z.ZipFile('R5-Five.3mf','w',z.ZIP_DEFLATED) as b:
 for n in a.namelist():b.writestr(n,(ref if n=='Metadata/project_settings.config' else a).read(n))
PY
mkdir -p slices/side-ready
(cd slices/side-ready && "$q" --orient 0 --arrange 0 --slice 0 --outputdir "$PWD" ../../R5-Five.3mf > run.log 2>&1)
"$py" classify.py side-ready
