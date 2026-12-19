set -e
py=../../../femenv/bin/python
for i in {1..60}; do if [ "$(cat inverse35/second-?.log|wc -l)" -eq 72 ]; then break; fi;sleep 2;done
$py inverse35/zoom.py third
bash inverse35/batch.sh third 16 7
$py inverse35/zoom.py fourth
bash inverse35/batch.sh fourth 21 5
