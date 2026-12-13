"""Print the correlation coefficient alpha(f) between two ET-Delta interferometers for both presets.

``alpha(f) = C_12(f) / sqrt(C_11(f) C_22(f))`` is the coherence of the Newtonian-noise strain of interferometers
1 and 2 in the twelve-test-mass model. It does not depend on the level of the seismic spectrum, so a unit
spectrum is used. For identical corners every pair of interferometers has the same alpha, and alpha is real.

The two presets are provisional. For each of them the P fraction ``p`` of the incoming field is the
equipartition value of its medium and ``1/3``. Run it with ``python docs/examples/twelve_tm_alpha.py``; the table
it prints is the one of ``docs/twelve_test_mass_model.md``.
"""

from __future__ import annotations

import warnings

import numpy as np

from gwmock_newtonian_noise.twelve import TwelveTestMassConfig, compute_twelve_tm_covariance, p_equipartition, preset

FREQUENCIES = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0)
PRESETS = ("et_lf_triangle", "simplified_400m")


def alpha(name: str, p: float) -> np.ndarray:
    """Return the correlation of interferometers 1 and 2 at ``FREQUENCIES`` for a preset and a P fraction.

    Args:
        name: A preset name.
        p: P fraction of the incoming field.

    Returns:
        The real correlation coefficients, one per frequency.
    """
    config = TwelveTestMassConfig.model_validate({"preset": name, "field": {"spectrum": 1.0, "p": p}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the presets are provisional and say so
        matrix = compute_twelve_tm_covariance(config, FREQUENCIES).channel_matrix
    return (matrix[:, 0, 1] / np.sqrt(matrix[:, 0, 0].real * matrix[:, 1, 1].real)).real


def main() -> None:
    """Print one row per preset and P fraction."""
    print("preset           p     " + " ".join(f"{f:>6g} Hz" for f in FREQUENCIES))
    for name in PRESETS:
        medium = preset(name)["medium"]
        for label, p in (("p_eq", p_equipartition(medium["c_p"], medium["c_s"])), ("1/3", 1.0 / 3.0)):
            print(f"{name:<16} {label:<5} " + " ".join(f"{value:>+9.3f}" for value in alpha(name, p)))


if __name__ == "__main__":
    main()
