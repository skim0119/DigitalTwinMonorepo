set -e
cd KC3
/Applications/QIDIStudio.app/Contents/MacOS/QIDIStudio --orient 0 --arrange 0 --slice 0 --outputdir "$PWD" "$PWD/SpiRob-KS-3link.3mf" >slice.log 2>&1
head -12 plate_1.gcode
