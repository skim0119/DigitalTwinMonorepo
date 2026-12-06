"""Archived case-12 plant in model motor order."""
import json
import sys

import numpy as np
import simulate_circle as sim

run = sim.ROOT / "numeric-rigidlink/output/hysteresis/spirob12-tendon-gains50-20261204T032138Z"
implementation = run / "implementation"
sys.path.insert(0, str(implementation))
from spirob_quasistatic import OverdampedSpiRob

fit = json.loads((run / "sliding/fit.json").read_text())
params = fit["material_and_robot"].copy()
params["geometry_file"] = implementation / "taper_arm_geometry_joint.csv"
angles = np.argsort(params["tendon_order"]) * np.pi / 3
directions = np.column_stack((np.cos(angles), np.sin(angles)))


def robot(_scale=1.0):
    return OverdampedSpiRob(**params, substeps=4), directions


# Native channel i takes this model channel (zero based).
NATIVE_FROM_MODEL = np.array([0, 2, 3, 5, 4, 1])
