import numpy as np


def section_properties(lengths, inner, outer):
    second = np.pi / 4 * (outer**4 - inner**4)
    compliance = lengths / second
    return second, compliance[:-1] + compliance[1:]
