"""Independent noise draws at selected operating points, twice the mechanical resolution."""

from work_speed import command, field, run, resample, metrics, save


def confirm(case):
    path, sec = case
    n = round(100 * sec)
    xy = command(path, n)
    free = run(xy, sub=8)
    target = resample(run(command(path, 600), sub=8)[600:, 6:9], n)
    rows = []
    for mode in ("passive", "shared"):
        for seed in [-1] if mode == "passive" else range(100, 164):
            r = run(xy, field, mode, free, seed, 8)
            rows.append(
                dict(
                    path=path,
                    seconds=sec,
                    controller=mode,
                    seed=seed,
                    **metrics(r, target),
                )
            )
    return rows


if __name__ == "__main__":
    from multiprocessing import get_context

    cases = [("eight", t) for t in (2.25, 2.5, 6, 6.5, 7)] + [
        ("loop", t) for t in (3, 5.5, 6, 6.5, 7, 8)
    ]
    with get_context("spawn").Pool(3) as pool:
        save("work_confirm.csv", sum(pool.map(confirm, cases), []))
