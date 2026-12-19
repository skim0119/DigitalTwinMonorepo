set -e
export MPLCONFIGDIR=$PWD/tmp
while ! grep -q 'cycle completed' stressrun.log;do sleep 1;done
for i in 0 1 2 3;do
 ../femenv/bin/python stressmovie.py "$i" >stress$i.log 2>&1 &
done
wait
printf "file 'stress%s.mp4'\n" 0 1 2 3 > stressfiles.txt
ffmpeg -v error -y -f concat -safe 0 -i stressfiles.txt -c copy -movflags +faststart out/SpiRob-R3-stress.mp4
ffprobe -v error -show_entries stream=duration,nb_frames,width,height out/SpiRob-R3-stress.mp4
