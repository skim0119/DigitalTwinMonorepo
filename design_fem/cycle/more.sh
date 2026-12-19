py=../femenv/bin/python
for k in side-tree tilt-tree tip-tree; do
 while ! grep -q "$k " trees.log;do sleep 3;done
 if [ -f "slices/$k/plate_1.gcode" ];then
  $py -u classify.py $k >>treeclass.log 2>&1
  $py -u risk.py $k >>risk.log 2>&1
 fi
done
