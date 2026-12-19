for i in {1..100}; do
 if [ "$(cat twist/check[0-5] 2>/dev/null | wc -l)" -ge 20 ]; then bash twist/final.sh; exit; fi
 sleep 2
done
