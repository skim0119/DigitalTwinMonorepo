from ref import *
j=int(sys.argv[1]);k='ABC'[j//3]
z=(top(get('grade?'),k)[:2]+top(get('step?'),k)[:1])[j%3]
print(json.dumps(trial('fine'+z[0],z[1],21)),flush=True)
