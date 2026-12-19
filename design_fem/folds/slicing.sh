#!/bin/zsh
B=/Applications/BambuStudio.app/Contents/MacOS/BambuStudio
for n in target16 extra guarded bellfine; do mkdir -p "$n-slice"; "$B" --load-settings "machine.json;process.json" --load-filaments filament.json --arrange 1 --slice 0 --outputdir "$PWD/$n-slice" --export-3mf "$n.3mf" "$n-diagonal.stl" > "$n-slice/log" 2>&1; tail -5 "$n-slice/log"; done
for n in side lean tip; do mkdir -p "$n-slice"; "$B" --load-settings "machine.json;supported.json" --load-filaments filament.json --arrange 1 --slice 0 --outputdir "$PWD/$n-slice" --export-3mf "$n.3mf" "$n-diagonal.stl" > "$n-slice/log" 2>&1; tail -5 "$n-slice/log"; done
