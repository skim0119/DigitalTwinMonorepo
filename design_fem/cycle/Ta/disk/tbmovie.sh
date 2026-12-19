set -e
while [ $(wc -l <TB/25/data.csv) -lt 64 ];do sleep 1;done
../../../femenv/bin/python tbview.py
ffmpeg -loglevel error -y -framerate 5 -i TB/f%03d.png -vf 'fps=30,tpad=stop_mode=clone:stop_duration=1' -pix_fmt yuv420p -c:v libx264 -crf 15 -movflags +faststart TB/TB-cycle.mp4
ffprobe -v error -show_entries stream=width,height,duration TB/TB-cycle.mp4
