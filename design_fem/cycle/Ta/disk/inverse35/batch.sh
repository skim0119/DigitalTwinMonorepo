set -e
for j in 0 1 2 3 4 5;do ../../../femenv/bin/python inverse35/trial.py "$1" "$j" "$2" "$3" > inverse35/"$1"-"$j".log & done
wait
