"""Replay independent held-out trials without changing any model parameters."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from fitting.arm_v2_data import load_run, MODEL_TO_BASE_YAW
from fitting.arm_v2_model import constants, inverse, log, product, rotate, simulate
from spirob.config import load_config, overdamped_parameters


def evaluate(path, params, yaw, rate, reduced):
    run = load_run(path, params, reduced, 1 / rate, yaw)
    p, q = simulate(constants(params), run['initial'], run['inputs'], run['indices'])
    dp = p + rotate(q, run['offset']) - run['pos']
    dq = log(product(inverse(product(q, run['mount'])), run['ori']))
    errors = np.stack([np.linalg.norm(dp, axis=-1),
                       np.degrees(np.linalg.norm(dq, axis=-1))], axis=-1)
    w = run['weights']
    rms = np.sqrt((w * errors**2).sum(axis=0) / w.sum(axis=0))
    markers = json.loads(path.with_suffix('.json').read_text())['markers']
    return {name: dict(position_mm=float(pos), orientation_deg=float(ori))
            for name, (pos, ori) in zip(markers, rms)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('config', type=Path)
    parser.add_argument('--settings', type=Path, help='Use the same yaw and replay settings as the fit')
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text()) if args.settings else {}
    yaw = np.radians(settings.get('yaw_deg', np.degrees(MODEL_TO_BASE_YAW)))
    rate = settings.get('substeps_per_second', 240)
    reduced = settings.get('reduced_weight', .25)
    jax.config.update('jax_enable_x64', True)
    params = overdamped_parameters(load_config(args.config.resolve()))
    paths = sorted(args.data.glob('run*.csv'))
    if not paths:
        parser.error('No validation runs found')
    result = {p.name: evaluate(p, params, yaw, rate, reduced) for p in paths}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
