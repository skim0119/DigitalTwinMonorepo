"""Host-side projection and tendon readout. All commands are simulation values."""

import numpy as np

ANGLES = np.arange(6) * np.pi / 3


def project(gauges, xy):
    """Six measured-minus-clear tensions (N), paired with measurement phase."""
    if gauges.shape != (len(xy), 6) or xy.shape != (len(xy), 2):
        raise ValueError("Expected six gauges and two phase components per sample")
    if not (np.isfinite(gauges).all() and np.isfinite(xy).all()):
        raise ValueError("Nonfinite gauge or phase data")

    def component(lead):
        weights = xy @ np.array([np.cos(ANGLES - lead), np.sin(ANGLES - lead)])
        return (weights * gauges).sum(axis=1) / 3

    radial, lead = component(0), component(0.6)
    selected = np.where(radial * lead < 0, radial, lead)
    return np.r_[0.0, 0.0, selected][0 : len(xy)]  # two-sample age


def decode_ring(raster, phase):
    """Expand 100 Hz events onto the original 400 Hz grid and filter."""
    pole = 1 + 63 * (1 - np.exp(-2j * np.pi / 2400))
    weights = (
        20 * pole**4 * np.exp(1j * (phase - 3 * np.pi + np.arange(120) * np.pi / 60))
    )
    impulses = np.zeros(4 * len(raster), complex)
    impulses[::4] = raster @ weights
    states = np.zeros(4, complex)
    for k, x in enumerate(impulses):
        for j in range(4):
            states[j] += (x - states[j]) / 64
            x = states[j]
        impulses[k] = x
    return np.column_stack(
        (impulses.real, impulses.imag, (impulses[:, None] * np.exp(-1j * ANGLES)).real)
    )


def release_mm(reflex):
    """Signed, slew-limited payout from the opponent E populations."""
    counts = reflex[:, :24].astype(float).reshape(-1, 2, 12).sum(axis=2)
    target = y = 0.0
    output = []
    for plus, minus in counts:
        target = np.clip(np.exp(-0.04) * target + 1.2 * (plus - minus) / 12, -12, 12)
        y += np.clip(0.18 * (target - y), -0.6, 0.6)
        output.append(y)
    return np.array(output)


def shortening_mm(cosines, release):
    y = release[:, None]
    return 2 + 13 * cosines - 0.5 * (np.abs(y) + y * cosines)
