import sys,subprocess,json,select,threading
from contextlib import contextmanager
import lap_bridge as bridge
from pathlib import Path
cmd='set -e; source ~/miniconda3/etc/profile.d/conda.sh; conda activate loihi; test "$CONDA_DEFAULT_ENV" = loihi; cd ~/github/kapohobay/researcy/explore-architecture; python -u host_stream.py'
@contextmanager
def board(folder):
    with subprocess.Popen(['ssh','-T','-o','BatchMode=yes','loihi',cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0) as p:
        try:
            token=bridge.dotenv_values(bridge.ROOT/'.env',interpolate=False)['LOIHI_TOKEN']
            p.stdin.write((token+'\n').encode())
            tag,name=json.loads(p.stdout.readline())
            assert tag=='ready'
            print('Host recording',name,flush=True)
            (folder/'remote.txt').write_text(name)
            yield p
        finally:
            p.stdin.close()
            p.wait(timeout=8)
def stream(poll,post,p,teacher):
    if not teacher:raise ValueError()
    while True:
        if select.select([p.stdout],[],[],.002)[0]:
            msg=json.loads(p.stdout.readline())
            if msg[0]=='done':return tuple(msg[1])
            post(msg)
        q=poll(.001)
        if q is None:
            p.stdin.close()
            for line in p.stdout:
                msg=json.loads(line)
                if msg[0]=='done':return tuple(msg[1])
            raise RuntimeError('Incomplete')
        if q is not False:p.stdin.write((json.dumps(q)+'\n').encode())
bridge.board=board
bridge.stream=stream
