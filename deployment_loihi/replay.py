"""Replay simulated gauge errors on the Loihi 1 emulator or NxSDK board."""

import argparse
import hashlib
import tempfile
import json
from pathlib import Path
import platform

import nengo
import nengo_loihi
import numpy as np
from nengo_loihi.hardware.nxsdk_shim import nxsdk_version

import circuit
from circuit import FIRST, LAP, START
from host import decode_ring, project, release_mm, shortening_mm

ROOT = Path(__file__).resolve().parent
CASES = ("clear", "mid", "distal", "inner", "worst")


def fixture(name):
    with np.load(ROOT / "fixtures.npz", allow_pickle=False) as data:
        prefix = name + "_"
        return {k[len(prefix) :]: data[k] for k in data.files if k.startswith(prefix)}


def recorded(path, phase):
    """User CSV columns are consecutive 100 Hz indices and six gauge errors."""
    rows = np.loadtxt(str(path), delimiter=",")
    if (
        rows.shape != (LAP, 7)
        or not np.isfinite(rows).all()
        or not np.array_equal(rows[:, 0], np.arange(LAP))
        or not np.isfinite(phase)
    ):
        raise ValueError(
            "Expected 600 finite rows [sample 0..599, e0, ..., e5] and finite phase"
        )
    # The expected ring is used solely to align the preloaded sensor data.
    # It is never transmitted as a stimulus to the CPG.
    ring = fixture("clear")["ring"]
    rhythm = decode_ring(np.tile(ring[::4], (2, 1)), phase)[4 * LAP + 3 :: 4]
    return dict(phase=phase, ring=ring, gauges=rows[:, 1:], rhythm=rhythm)


def stimulus(d):
    selected = project(d["gauges"], d["rhythm"][:, :2])
    if "residual" in d:
        np.testing.assert_allclose(selected, d["residual"], atol=1e-12, rtol=0)
    return np.sign(selected) * np.maximum(np.abs(selected) - 0.08, 0)


def check_timing(raw):
    times, cells = np.nonzero(raw[:, :120])
    expected = np.arange(FIRST, len(raw), 5)
    np.testing.assert_array_equal(times, expected, err_msg="CPG spike timing")
    np.testing.assert_array_equal(
        cells, np.arange(len(expected)) % 120, err_msg="CPG sequence"
    )
    np.testing.assert_array_equal(
        raw[1:, 152:], raw[:-1, 120:152], err_msg="E/I relay timing"
    )
    if raw[:START, 120:].any():
        raise RuntimeError("Unexpected activity during warm-up")


def compare(d, raw):
    """Score the entire second lap, including silent bins and both polarities."""
    check_timing(raw)
    expected = np.zeros_like(d["ring"])
    expected[::4] = raw[START:, :120]
    np.testing.assert_array_equal(expected, d["ring"])
    rhythm = decode_ring(raw[FIRST:, :120], d["phase"])[4 * LAP :]
    np.testing.assert_allclose(rhythm[3::4], d["rhythm"], atol=1e-12, rtol=0)
    reflex = raw[START:, 120:152]
    release = release_mm(reflex)
    commands = shortening_mm(rhythm[:, 2:], np.repeat(release, 4))
    outputs = dict(
        release_mm=release,
        shortening_mm=commands,
        rhythm=rhythm,
        gauges=d["gauges"],
        phase=d["phase"],
    )
    metrics = dict(cpg_spikes=int(expected.sum()), reflex_spikes=int(reflex.sum()))
    if "reflex" not in d:
        return metrics, outputs
    np.testing.assert_allclose(
        release_mm(d["reflex"]), d["release"], atol=1e-12, rtol=0
    )
    ref = shortening_mm(d["rhythm"][:, 2:], d["release"])
    err = commands[3::4] - ref
    diff = np.argwhere(reflex != d["reflex"])
    metrics.update(
        study_reflex_spikes=int(d["reflex"].sum()),
        differing_bins=len(diff),
        first_difference=diff[0].tolist() if len(diff) else None,
        max_release_error_mm=float(np.max(abs(release - d["release"]))),
        max_command_error_mm=float(np.max(abs(err))),
        rms_command_error_mm=float(np.sqrt(np.mean(err**2))),
    )
    outputs.update(study_shortening_mm=ref, study_reflex=d["reflex"])
    return metrics, outputs


def preflight():
    model, _, board = circuit.build(np.zeros(LAP))
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        nengo=nengo.__version__,
        nengo_loihi=nengo_loihi.__version__,
        nxsdk=str(nxsdk_version) if circuit.HAS_NXSDK else None,
        chips=len(board.chips),
        cores=len(board.chips[0].cores),
        resources={b.label: b.utilization() for b in model.blocks},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", choices=["emulator", "hardware"], default="emulator"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--case", choices=CASES + ("all",), default="all")
    source.add_argument(
        "--gauges", type=Path, help="Aligned sample number and six errors in N"
    )
    parser.add_argument(
        "--phase", type=float, help="Study phase in radians for --gauges"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "build")
    parser.add_argument(
        "--preflight", action="store_true", help="Validate without executing"
    )
    args = parser.parse_args()
    if (args.gauges is None) != (args.phase is None):
        parser.error("Supply --gauges and --phase together")
    if not __debug__:
        parser.error(
            "Disable Python optimization to keep NengoLoihi validation enabled"
        )
    info = preflight()
    if args.target == "hardware":
        if not circuit.HAS_NXSDK:
            parser.error(
                "NxSDK unavailable. Use the configured Loihi 1 host. No fallback."
            )
        circuit.HardwareInterface.check_nxsdk_version()
    if args.preflight:
        print(json.dumps(info, indent=2))
        return

    dest = args.out / args.target
    dest.mkdir(parents=True, exist_ok=True)
    if args.target == "hardware":
        dest = Path(tempfile.mkdtemp(prefix="run-", dir=str(dest)))
        print("Board capture directory", dest, flush=True)
    names = CASES if args.case == "all" else [args.case]
    if args.gauges:
        names = ["recorded"]
    for name in names:
        d = recorded(args.gauges, args.phase) if args.gauges else fixture(name)
        drive = stimulus(d)
        oracle = circuit.run(drive)
        metrics, outputs = compare(d, oracle)
        if name == "worst":
            # This known quantization case differs from the floating-point reflex.
            expected = (
                "99fc94759fdb518d77034c1d38db2908eac08ca67c59dabbb1998a57da6ca1d8"
            )
            if hashlib.sha256(oracle.tobytes()).hexdigest() != expected:
                raise RuntimeError("Integer regression changed for placement 80206")
        elif not args.gauges and metrics["differing_bins"]:
            raise RuntimeError("Bundled regression fixture failed: %s" % metrics)
        raw = oracle
        if args.target == "hardware":
            raw = circuit.run(drive, "hardware")
            # Keep the first faulty capture even when timing checks would fail.
            np.savez_compressed(
                dest / (name + "_capture.npz"), raw=raw, emulator=oracle
            )
            mismatch = np.argwhere(raw != oracle)
            if len(mismatch):
                raise RuntimeError(
                    "%s: %d board/emulator mismatches, first [row, cell] %s"
                    % (name, len(mismatch), mismatch[0].tolist())
                )
            metrics, outputs = compare(d, raw)
        np.savez_compressed(dest / (name + ".npz"), raw=raw, drive=drive, **outputs)
        report = dict(
            target=args.target,
            case=name,
            environment=info,
            metrics=metrics,
            board_matched_emulator=True if args.target == "hardware" else None,
        )
        (dest / (name + ".json")).write_text(json.dumps(report, indent=2) + "\n")
        print(args.target, name, json.dumps(metrics))


if __name__ == "__main__":
    main()
