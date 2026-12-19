set -e
py=../../../femenv/bin/python
$py twist/verify.py pick
for j in L K S H;do $py twist/search.py cycle $j 21 > twist/${j}21 & done
$py twist/verify.py T >twist/T27 &
for j in L K S H;do $py twist/verify.py $j > twist/${j}27;done
wait
