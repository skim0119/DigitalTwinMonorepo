"""Shared phase definitions for historical retune analysis and new recordings."""

import numpy as np

ORDER = (1, 0, 2, 3, 5, 4)
RUNS = ('probe', 'levels', 'creep', 'cycles', 'pairs', 'validation')


def program(run):
    """Yield phase, duration and endpoint. Interpolate linearly from previous."""
    base = np.full(6, .1)
    yield 'initial', 12, base
    order = ORDER[::-1] if run in ('cycles', 'validation') else ORDER
    for k, i in enumerate(order):
        def point(value, other=.1):
            target = base.copy()
            target[i] = value
            target[order[(k+1) % 6]] = other
            return target

        if run == 'probe':
            steps = [(2, .45), (2, .45), (2, .1), (3, .1)]
        elif run == 'levels':
            steps = [(3, .8), (3, .8), (3, 1.5), (4, 1.5), (3, 2.4),
                     (4, 2.4), (5, 1.2), (4, 1.2), (5, .1), (8, .1)]
        elif run == 'creep':
            steps = [(6, 2.), (35, 2.), (6, .1), (35, .1)]
        elif run == 'cycles':
            steps = [(5, 2.5), (4, .6), (3, 1.9), (4, .1)] * 3
        elif run == 'pairs':
            steps = [(4, 1.6), (4, 1.1, 1.1), (4, .1, 1.6),
                     (6, 1.6), (4, .1), (6, .1)]
        elif run == 'validation':
            steps = [(5, 1.3), (3, .55), (5, 1.75, .7), (7, 1.75, .7),
                     (5, .1, 1.35), (3, .1), (10, .1)]
        else:
            raise ValueError(run)
        for n, (duration, *values) in enumerate(steps):
            yield f'{run}_m{i}_{n}', duration, point(*values)
    yield 'final', 20, base
