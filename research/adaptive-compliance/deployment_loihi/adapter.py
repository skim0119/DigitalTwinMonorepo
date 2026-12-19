"""Loihi-host adapter for the existing local kapohobay service. No motor output."""
from contextlib import ExitStack,contextmanager
import sys
from pathlib import Path
from efference import Sensor,np
sys.path.insert(0,str(Path.home()/'github/kapohobay-server'))
from loihi_client import LoihiClient

@contextmanager
def connect():
    net=Sensor(np.load(Path(__file__).resolve().parents[3]/"data/adaptive-compliance/models/copy.npy",allow_pickle=False))
    with ExitStack() as cleanup:
        client=LoihiClient()
        cleanup.callback(client.close)
        s=client.status()
        cfg=s['config']
        if (s['state']!='empty' or s['backend']!='loihi1' or s['fault'] or
            s['logging'] or cfg['mode']!='external' or cfg['ticks']!=1 or cfg['max_age_ms']!=100):
            raise RuntimeError('Need an idle physical single-tick server')
        client.load_network('spirob_dual_add_v1')
        cleanup.callback(client.shutdown)
        client.initialize()
        client.start_logging(level=3)
        cleanup.callback(client.stop_logging)
        client.start()
        cleanup.callback(client.stop)
        i=0
        def send(q):
            nonlocal i
            result=client.step([x/32 for x in q],sequence=i,timeout_ms=100)
            if result.source_sequence!=i or result.network_tick!=i+1 or result.payout_mm!=0:
                raise RuntimeError('Unexpected reply')
            i+=1
            return result.output
        if list(send([0]*6))!=[0]*6:
            raise RuntimeError('Nonquiet startup')
        previous=None
        def tick(t,phase,load_N,command_kgf):
            nonlocal previous
            load=np.asarray(load_N,float)
            cmd=np.asarray(command_kgf,float)
            if load.shape!=(6,) or cmd.shape!=(6,) or not np.isfinite([load,cmd]).all() or not np.isfinite([t,phase]).all():
                raise ValueError('Invalid sensory sample')
            if previous is None:
                pred=load.copy()
            else:
                last,old,pred=previous
                if not 0<t-last<=.2:
                    raise RuntimeError('Stale or unordered samples')
                pred=pred+(-np.expm1(-.05/.3))*(old*9.80665-pred)
            previous=t,cmd.copy(),pred
            return net.tick(t,phase,load-pred,load,cmd,send)
        yield tick
