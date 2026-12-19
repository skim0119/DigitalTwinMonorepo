"""Frozen command-history predictor fitted to three unobstructed laps."""
from pathlib import Path
import numpy as np
import json
class Copy:
    def __init__(self, weights=None):
        self.weights=weights
        self.history=[]

    def predict(self,phase,cmd):
        # cmd is the already issued command, not the next controller target.
        c=np.asarray(cmd)*9.80665
        past=self.history
        v=np.zeros(6)
        features=[np.ones(1),c]
        for lag in (1,4,10):
            u,r=past[-lag] if len(past)>=lag else (c,v)
            features.extend((c-u,r))
        h=phase*np.arange(1,4)
        self.x=np.concatenate(features+[np.cos(h),np.sin(h)])
        if self.weights is None:
            return v
        return np.clip(self.x@self.weights,-1.,1.)

    def update(self,cmd,residual):
        self.history=(self.history+[(np.array(cmd)*9.80665,np.array(residual))])[-10:]


def predictor():
    w = np.asarray(json.loads((Path(__file__).resolve().parents[3] / "data/adaptive-compliance/models").joinpath("motor_copy.json").read_text()))
    if w.shape != (49,6) or not np.isfinite(w).all():
        raise ValueError("Invalid predictor")
    return Copy(w)
