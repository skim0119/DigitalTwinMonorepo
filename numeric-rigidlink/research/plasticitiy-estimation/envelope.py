"""Load-duration and measurement-to-command timing checks. Simulation only."""

from pathlib import Path
import sys
from time import perf_counter
import jax
import jax.numpy as j
import numpy as np
import loop as l
import simulate as s
import kernel as k


def dose(path):
    levels = np.array([4, 5, 6, 8, 10, 12, 15, 17, 20, 24, 30, 33, 40])
    u = (np.eye(6)[None] * levels[:, None, None]).reshape(-1, 6)

    @jax.jit
    @jax.vmap
    def run(force):
        def second(st, i):
            def step(a, carry):
                x, peak = carry
                t = i + (a + 1) * s.DT
                nxt, _ = k.advance(x, j.minimum(t, 1.0) * force, s.DT, s.C)
                return nxt, j.maximum(peak, j.linalg.norm(x[2][:, :2], axis=1))

            nxt, peak = jax.lax.fori_loop(0, s.HZ, step, (st, j.zeros(19)))
            return nxt, (peak, k.log(nxt[1]))

        return jax.lax.scan(second, s.blank(), j.arange(180))[1]

    peak, p = jax.device_get(run(u))
    y = s.C["yield_angle"][:, 0] * (1 - s.C["bend_yield_spread"])
    rho = (peak / y).max(2).reshape(len(levels), 6, 180)
    for i, a in enumerate(levels):
        first = np.where(rho[i].max(1) > 1, np.argmax(rho[i] > 1, axis=1) + 1, -1)
        print(a, first, rho[i].max().round(3))
    np.savez_compressed(path / "tc-envelope.npz", levels=levels, peak=peak, p=p, y=y)


def timing():
    # Warm singleton planning, all 49 rollouts, time through host action selection.
    x = jax.vmap(lambda _: s.blank())(j.arange(1))
    f = np.ones((1, 5))
    t = j.zeros((1, 19, 3))
    x, _ = l.play(x, f, l.ACT[20:21])
    samples = []
    for _ in range(7):
        start = perf_counter()
        act = np.asarray(l.choices(x, f, t)).argmin(1)
        samples.append(perf_counter() - start)
    print("planning", act, samples)


if __name__ == "__main__":
    dose(Path(sys.argv[1]))
    timing()
