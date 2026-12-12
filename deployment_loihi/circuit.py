"""Integer Loihi 1 blocks for the SpiRob CPG and adaptive E-I reflex."""

import warnings

import numpy as np
from scipy.sparse import csr_matrix

from nengo_loihi.block import Axon, LoihiBlock, Synapse
from nengo_loihi.builder import Model
from nengo_loihi.builder.discretize import discretize_weights
from nengo_loihi.builder.validate import validate_model
from nengo_loihi.emulator import EmulatorInterface
from nengo_loihi.hardware import HAS_NXSDK, HardwareInterface
from nengo_loihi.hardware.allocators import Greedy
from nengo_loihi.hardware.validate import validate_board
from nengo_loihi.inputs import SpikeInput
from nengo_loihi.probe import LoihiProbe

Q = 6656  # threshold mantissa units per normalized reflex input
FIRST = 5  # zero-based probe row of the first emission
LAP = 600
START = FIRST + LAP  # discard one warm-up lap for the readout
U_DECAY = 286


def block(model, label, n, threshold, du, dv):
    """Install register values directly. No second model discretization."""
    group = LoihiBlock(n, label=label)
    c = group.compartment
    c.dtype = np.int32
    c.decay_u = np.full(n, du, np.int32)
    c.decay_v = np.full(n, dv, np.int32)
    c.vth = np.broadcast_to(np.asarray(threshold) * 64, (n,)).astype(np.int32)
    c.bias = np.zeros(n, np.int32)
    c.vmin, c.vmax = 0, 2**23 - 1
    c.noise_exp = 1  # NxSDK field zero after the builder shift, noise disabled
    c.refract_delay[:] = 1
    c.scale_u = c.scale_v = False
    model.add_block(group)
    return group


def connect(source, dest, weights, exponent=-1):
    """Each row addresses the nonzero destinations of a single axon."""
    raw = np.asarray(weights, np.int32) * 64
    syn = Synapse(len(raw))
    syn.set_weights(csr_matrix(raw))
    syn.format(weight_exp=exponent)
    cfg = syn.synapse_cfg
    np.testing.assert_array_equal(discretize_weights(cfg, raw / cfg.scale), raw)
    syn.weights = [w.astype(np.int32) for w in syn.weights]
    dest.add_synapse(syn)
    axon = Axon(len(raw))
    axon.target = syn
    source.add_axon(axon)


def inject(model, dest, weights, exponent, times, label):
    src = SpikeInput(len(weights), label=label)
    model.add_input(src)
    connect(src, dest, weights, exponent)
    for tick, indices in times:
        src.add_spikes(tick, indices, permanent=True)


def encode(drive):
    """Pre-emphasize each polarity so only adaptation retains a long tail."""
    x = np.asarray(drive, float)
    if x.ndim != 1 or not np.isfinite(x).all() or np.any(np.abs(x) * Q > 16383):
        raise ValueError("Expected a finite 1-D drive within the 14-bit range")
    a = np.rint(Q * np.maximum(np.column_stack((x, -x)), 0)).astype(np.int32)
    a[1:] -= (a[:-1] * (4095 - U_DECAY) + 2048) // 4096
    return a


def sensory_inputs(model, e, drive):
    delta = encode(drive)
    for first_bit, exponent in [(0, -1), (7, 6)]:
        weights = []
        events = [[] for _ in drive]
        for side in range(2):
            for sign in (1, -1):
                for bit in range(first_bit, first_bit + 7):
                    value = 1 << bit
                    active = np.maximum(sign * delta[:, side], 0) & value
                    for t in np.flatnonzero(active):
                        events[t].append(len(weights))
                    weights.append(sign * value * (np.arange(24) // 12 == side))
        times = ((START + t, ids) for t, ids in enumerate(events) if ids)
        inject(model, e, weights, exponent, times, "gauge bits %d+" % first_bit)


def build(drive):
    model = Model(dt=0.01)
    ring = block(model, "CPG", 120, 335, 511, 512)
    identity = np.eye(120, dtype=int)
    # One pulse crosses on tick five. Self-inhibition cancels residual current.
    connect(ring, ring, 120 * np.roll(identity, 1, axis=1) - 62 * identity)
    inject(model, ring, 120 * identity[:1], -1, [(1, [0])], "start")

    e_th = np.rint(Q * (0.65 + 0.06 * np.arange(12)))
    # Strict greater-than on chip. Four E events must fire the 0.50 I cell.
    i_th = np.ceil(Q * (0.35 + 0.15 * np.arange(4))) - 1
    e = block(model, "E", 24, np.tile(e_th, 2), U_DECAY, 614)
    i = block(model, "I", 8, np.tile(i_th, 2), 4095, 614)
    de = block(model, "delayed E", 24, 1, 4095, 4095)
    di = block(model, "delayed I", 8, 1, 4095, 4095)
    same = np.kron(np.eye(2, dtype=int), np.ones((12, 12), int))
    ei = same[:, ::3]
    opposite = 1 - ei.T
    connect(e, i, 832 * ei, 2)
    connect(e, e, -500 * np.eye(24), 1)  # slow self-adaptation
    connect(e, e, 100 * same)
    connect(i, e, -912 * opposite, 2)
    # One tick later, subtract the residual of fast recurrent inputs.
    connect(e, de, 4 * np.eye(24))
    connect(i, di, 4 * np.eye(8))
    connect(de, e, -93 * same)
    connect(di, e, 848 * opposite, 2)
    sensory_inputs(model, e, drive)

    probe = LoihiProbe(target=[ring, e, i, de, di], key="spiked")
    model.add_probe(probe)
    validate_model(model)
    board = Greedy()(model, n_chips=1)
    validate_board(board)
    return model, probe, board


class StrictEmulator(EmulatorInterface):
    strict = True  # raise on current or accumulator overflow


def run(drive, target="emulator"):
    model, probe, _ = build(drive)
    if target == "hardware":
        if not HAS_NXSDK:
            raise RuntimeError("NxSDK missing. Run on a configured Loihi 1 host.")
        backend = HardwareInterface(
            model, use_snips=False, n_chips=1, allocator=Greedy(), seed=1
        )
    elif target == "emulator":
        # NengoLoihi 1.1 fills integer scratch arrays with NaN before assignment.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                "invalid value encountered in cast",
                RuntimeWarning,
                module="numpy.core.numeric",
            )
            backend = StrictEmulator(model, seed=1)
    else:
        raise ValueError("Unknown target")
    steps = START + len(drive)
    with backend as sim:
        sim.run_steps(steps)
        raw = np.asarray(sim.collect_probe_output(probe))
    if raw.shape != (steps, 184) or not np.isin(raw, [0, 1]).all():
        raise RuntimeError("Malformed spike probes: %s" % (raw.shape,))
    return raw.astype(np.uint8)
