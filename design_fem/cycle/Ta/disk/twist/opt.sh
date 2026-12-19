set -e
py=../../../femenv/bin/python
for stage in zoom fine check; do
 num=24
 if [ "$stage" = fine ]; then num=12; fi
 $py twist/adapt.py $stage make $num
 for j in 0 1 2 3 4 5; do $py twist/adapt.py $stage $j > twist/$stage$j & done
 wait
 $py twist/rank.py $stage
done
