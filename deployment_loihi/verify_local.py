"""Verify the published local experiment and trace-level ablations."""

import csv
import numpy as np
from local_study import root, paths, setup, field, trial, metrics


def read(file):
    with (root / file).open() as fp:
        return {(r["path"], r["mode"], int(r["seed"])): r for r in csv.DictReader(fp)}


def verify():
    old = read("field_results.csv")
    data = read("local_results.csv")
    rename = {"end_mm": "end_tip_mm", "max_mm": "max_tip_mm", "final_load_N": "final_N"}
    for key, path in paths.items():
        w, ref, free, _ = setup(path)
        total = changed = direct = 0
        for seed in range(32):
            shared = data[key, "shared", seed]
            for col, val in old[key, "on", seed].items():
                if col not in ("mode", "path"):
                    np.testing.assert_allclose(
                        float(shared[rename.get(col, col)]),
                        float(val),
                        rtol=1e-9,
                        atol=1e-9,
                    )

            def replay(inhibition):
                return trial(
                    w, field, ref, seed, local=(6, 0.22, inhibition, 0), record=True
                )

            selected = replay(0.1)
            h = selected[-1]
            for col, val in metrics(selected, free).items():
                np.testing.assert_allclose(
                    val, float(data[key, "local", seed][col]), rtol=1e-9, atol=1e-9
                )
            np.testing.assert_array_equal(h[1:, 12:18], h[:-1, 6:12])
            np.testing.assert_array_equal(h[:, 18:], replay(0)[-1][:, 18:])
            direct += np.count_nonzero(h[:, :6] != h[:, 6:12])
            changed += int(np.any(h[:, 18:] != replay(0.8)[-1][:, 18:]))
            total += int(h[:, :6].sum())
            for mode in ("clear_local", "clear_shared"):
                assert float(data[key, mode, seed]["peak_payout_mm"]) == 0
        print(
            key,
            total,
            "sensory spikes,",
            direct,
            "S/E mismatches,",
            changed,
            "trials changed at weight 0.8",
        )


if __name__ == "__main__":
    verify()
