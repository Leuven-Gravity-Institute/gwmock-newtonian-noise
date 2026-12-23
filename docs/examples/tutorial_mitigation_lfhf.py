"""Tutorial: seismic mitigation (``kappa``) and the LF/HF combination with a cavern-acoustic term.

It takes the arguments and the instrument curves of the gwmock tutorial, reduces the seismic field with ``kappa``,
adds a high-frequency stream and a cavern-acoustic term with ``mode="lfhf"``, and reads the weights and the expected
channel matrix of the output. The last step does the same algebra on arrays, without a simulator. gwmock is not
needed. Every value is illustrative, not a site and not a detector curve. Run it with
``python docs/examples/tutorial_mitigation_lfhf.py``; the output is shown on ``docs/tutorials/mitigation_lfhf.md``.
With ``--write-psd FOLDER`` it only writes the PSD files into ``FOLDER/psd``, ready for ``gwmock simulate``.
"""

from __future__ import annotations

import runpy
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from gwmock_newtonian_noise.combination import combined_covariance, interpolate_psd, lf_total_psd, lfhf_weights
from gwmock_newtonian_noise.gwmock_wrapper import NewtonianNoiseWithInstrument
from gwmock_newtonian_noise.twelve import TwelveTestMassConfig, compute_twelve_tm_covariance

HERE = Path(__file__).parent
DETECTORS = ("E1", "E2", "E3")
SHOWN = np.array([3.0, 5.0, 10.0, 20.0])  # Hz

# The options this tutorial adds to ``orchestration.noise.arguments`` of a gwmock file.
OPTIONS = """\
kappa: 3.0
mode: lfhf
hf_psd_files: {E1: psd/hf_E1.txt, E2: psd/hf_E2.txt, E3: psd/hf_E3.txt}
cavern_psd_files: {E1: psd/cav_E1.txt, E2: psd/cav_E2.txt, E3: psd/cav_E3.txt}
a_ac: 1.0
"""


# 1. The PSD files: the instrument curves of the gwmock tutorial (now the LF instrument), an HF curve that is worse
#    at low and better at high frequency, and a cavern-acoustic strain PSD. All are illustrative shapes in 1/Hz.
def write_psd_files(folder: Path) -> None:
    """Write ``psd/instrument_*.txt``, ``psd/hf_*.txt`` and ``psd/cav_*.txt`` into ``folder``."""
    runpy.run_path(str(HERE / "tutorial_gwmock.py"))["write_psd_files"](folder)
    frequencies = np.geomspace(0.1, 10_000.0, 2000)
    curves = {"hf": 1e-48 * ((15.0 / frequencies) ** 10 + 1.0), "cav": 3e-45 * (5.0 / frequencies) ** 6}
    for label, psd in curves.items():
        for name in DETECTORS:
            np.savetxt(folder / "psd" / f"{label}_{name}.txt", np.column_stack([frequencies, psd]))


def asd(matrix: np.ndarray, channel: int = 0) -> np.ndarray:
    """Return the amplitude spectral density of one channel of a channel matrix ``(frequencies, 3, 3)``."""
    return np.sqrt(np.real(matrix[:, channel, channel]))


def row(label: str, values: np.ndarray, spec: str = "10.2e") -> str:
    """Return one line of a table over the frequencies ``SHOWN``."""
    return f"{label:26s}" + "".join(f"{value:{spec}}" for value in values)


def tutorial_arguments(folder: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the gwmock tutorial's backend arguments and this tutorial's options, with the files in ``folder``."""
    settings = yaml.safe_load((HERE / "tutorial_gwmock.yaml").read_text(encoding="utf-8"))
    arguments, options = settings["orchestration"]["noise"]["arguments"], yaml.safe_load(OPTIONS)
    for mapping in (arguments, options):
        for key in [key for key in mapping if key.endswith("_psd_files")]:
            mapping[key] = {detector: folder / path for detector, path in mapping[key].items()}
    # A lower seismic level than in the gwmock tutorial, so that the Newtonian noise and the instrument noise both
    # matter. ``n_grid_points`` only makes this script faster.
    arguments["nn_config"]["field"]["spectrum"] = 1e-19
    arguments["n_grid_points"] = 128
    return arguments, options


def mitigation(arguments: dict[str, Any]) -> np.ndarray:
    """Steps 2 and 3: ``kappa`` and its conflicts; return the Newtonian-noise matrix without mitigation."""
    model = arguments["nn_config"]

    # 2. Mitigation. ``kappa`` divides the amplitude of the seismic field, so the Newtonian-noise PSD is divided
    #    by kappa^2. The backend applies it once, as the ``level_factor`` 1 / kappa^2 of the field at each corner.
    print("== mitigation")
    for kappa in (3.0, (3.0, 1.0, 1.0)):
        backend = NewtonianNoiseWithInstrument(**arguments, kappa=kappa)
        record = backend.metadata["newtonian_body12_et"]
        print(f"kappa {kappa}: level_factor " + ", ".join(f"{value:.3f}" for value in record["level_factor"]))

    #    The same factors written into the model configuration show the effect on the Newtonian noise alone.
    def newtonian_matrix(kappas: tuple[float, float, float]) -> np.ndarray:
        fields = [{**model["field"], "level_factor": 1.0 / kappa**2} for kappa in kappas]
        config = TwelveTestMassConfig.model_validate({**model, "field": fields})
        return compute_twelve_tm_covariance(config, SHOWN).channel_matrix

    unmitigated = newtonian_matrix((1.0, 1.0, 1.0))
    print("Newtonian-noise ASD [1/sqrt(Hz)]")
    print(row("f [Hz]", SHOWN, "10.0f"))
    print(row("no mitigation, E1", asd(unmitigated)))
    print(row("kappa 3, E1", asd(newtonian_matrix((3.0, 3.0, 3.0)))))
    one_corner = newtonian_matrix((3.0, 1.0, 1.0))
    for channel, detector in enumerate(DETECTORS):
        print(row(f"kappa (3, 1, 1), {detector}", asd(one_corner, channel)))

    # 3. ``kappa`` is refused when the configuration already sets the level in another way.
    print("== conflicts")
    with_factor = {**model, "field": {**model["field"], "level_factor": 0.25}}
    target = {
        "mode": "channel_mean",
        "target": {"frequencies": [1.0, 100.0], "values": [1e-43, 1e-49]},
        "provenance": "illustrative target",
    }
    for config in (with_factor, {**model, "normalisation": target}):
        try:
            NewtonianNoiseWithInstrument(**{**arguments, "nn_config": config}, kappa=3.0)
        except ValueError as error:
            print(f"ValueError: {error}")
    return unmitigated


def combination(arguments: dict[str, Any], options: dict[str, Any]) -> None:
    """Steps 4 to 7: the LF/HF combination, its expected spectrum, its samples and the acoustic term."""
    # 4. The LF/HF combination. The sum of LF instrument noise, Newtonian noise and acoustic term is the LF
    #    stream; the weights follow from the spectra of this run and add up to one.
    combined = NewtonianNoiseWithInstrument(**arguments, **options)
    frequencies, w_lf, w_hf = combined.weights()
    bins = np.searchsorted(frequencies, SHOWN)
    print("== LF/HF combination")
    print(f"components: {', '.join(combined.metadata['newtonian_body12_et']['components'])}")
    print(row("f [Hz]", frequencies[bins], "10.0f"))
    print(row("weight LF, E1", w_lf[bins, 0], "10.3f"))
    print(row("weight HF, E1", w_hf[bins, 0], "10.3f"))

    # 5. The spectrum to expect. ``combined_covariance`` is the analytic channel matrix of the output.
    _, matrix = combined.combined_covariance()
    expected = matrix[bins]
    coherence = np.real(expected[:, 0, 1]) / (asd(expected, 0) * asd(expected, 1))
    print(row("ASD of the output, E1", asd(expected)))
    print(row("coherence E1-E2", coherence, "+10.3f"))

    # 6. Samples. The first half block is the start-up transient of the weighting filter: leave it out.
    fs, detectors = combined.sampling_frequency, combined.detectors
    strain = combined.generate(128.0, fs, detectors)
    transient = combined.metadata["newtonian_body12_et"]["block_duration"] / 2.0
    kept = {detector: series[int(transient * fs) :] for detector, series in strain.items()}
    print("== samples")
    print(f"channels: {', '.join(strain)}, {strain['E1'].size} samples each")
    print(f"start-up transient: {transient:g} s, samples to analyse: {kept['E1'].size}")

    # 7. The acoustic term. ``a_ac`` scales its amplitude; 0 gives the samples of a run without the files.
    without = {key: value for key, value in options.items() if key not in ("cavern_psd_files", "a_ac")}
    runs = {
        "a_ac = 0": NewtonianNoiseWithInstrument(**{**arguments, **options, "a_ac": 0.0}),
        "no cavern files": NewtonianNoiseWithInstrument(**arguments, **without),
    }
    off, absent = (backend.generate(64.0, fs, detectors) for backend in runs.values())
    print("== cavern-acoustic term")
    print(f"a_ac = 0 equals no cavern files: {all(np.array_equal(off[d], absent[d]) for d in detectors)}")
    print(row("ASD, a_ac = 0, E1", asd(runs["a_ac = 0"].combined_covariance()[1][bins])))
    print(row("ASD, a_ac = 1, E1", asd(expected)))


def without_simulator(folder: Path, unmitigated: np.ndarray) -> None:
    """Step 8: the same combination on arrays, for a scan over ``kappa``."""

    # 8. Without a simulator: the same formulas on arrays, here for a scan over ``kappa``. One evaluation of the
    #    model is enough, because a common ``kappa`` divides the whole Newtonian-noise matrix by kappa^2.
    def curve(label: str) -> np.ndarray:
        return interpolate_psd(SHOWN, *np.loadtxt(folder / "psd" / f"{label}_E1.txt", unpack=True), label=label)

    s_instrument, s_hf, s_cavern = curve("instrument"), curve("hf"), curve("cav")
    print("== without a simulator")
    print(row("f [Hz]", SHOWN, "10.0f"))
    for kappa in (1.0, 3.0, 10.0):
        c_nn = unmitigated / kappa**2
        s_lf = lf_total_psd(c_nn, s_instrument, s_cavern, a_ac=1.0)
        low, _ = lfhf_weights(s_lf, s_hf[:, None])
        total = combined_covariance(c_nn, s_instrument, s_hf, s_cavern, a_ac=1.0)
        print(row(f"kappa {kappa:g}: weight LF, E1", low[:, 0], "10.3f"))
        print(row(f"kappa {kappa:g}: ASD, E1", asd(total)))


def main() -> None:
    """Run the steps of the tutorial."""
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        write_psd_files(folder)
        arguments, options = tutorial_arguments(folder)
        unmitigated = mitigation(arguments)
        combination(arguments, options)
        without_simulator(folder, unmitigated)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--write-psd":  # noqa: PLR2004 -- the option and its folder.
        write_psd_files(Path(sys.argv[2]))
    else:
        main()
