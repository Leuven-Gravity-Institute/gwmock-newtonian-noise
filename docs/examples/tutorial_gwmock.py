"""Tutorial: instrument noise plus the twelve-test-mass Newtonian noise, as gwmock runs it.

It writes illustrative instrument PSD files, reads the ``noise.arguments`` of ``tutorial_gwmock.yaml`` and builds
the ``newtonian_body12_et`` backend from them in this process, without gwmock, to show what a run produces. Every
value is illustrative, not a site and not a detector curve. Run it with ``python docs/examples/tutorial_gwmock.py``;
the output is shown on ``docs/tutorials/gwmock.md``. With ``--write-psd FOLDER`` it only writes the PSD files into
``FOLDER/psd``, ready for ``gwmock simulate``.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

from gwmock_newtonian_noise.gwmock_wrapper import NewtonianNoiseWithInstrument

YAML_FILE = Path(__file__).with_name("tutorial_gwmock.yaml")


# 1. Instrument PSD files: two columns, frequency in Hz and strain PSD in 1/Hz, one file per interferometer. The
#    curve is an illustrative shape (a steep low-frequency wall, a flat floor and a rise at high frequency), not a
#    detector curve, and it holds no Newtonian noise: the backend adds that itself. It covers 0.1 Hz to 10 kHz, so
#    any sampling frequency up to 20 kHz works.
def write_psd_files(folder: Path) -> None:
    """Write ``psd/instrument_E1.txt`` ... ``E3.txt`` into ``folder``."""
    frequencies = np.geomspace(0.1, 10_000.0, 2000)
    psd = 1e-47 * ((10.0 / frequencies) ** 8 + 1.0 + (frequencies / 200.0) ** 2)
    (folder / "psd").mkdir(parents=True, exist_ok=True)
    for name in ("E1", "E2", "E3"):
        np.savetxt(folder / "psd" / f"instrument_{name}.txt", np.column_stack([frequencies, psd]))


def main() -> None:
    """Build the backend from the tutorial YAML and print what a run produces."""
    # 2. The YAML file. gwmock passes ``orchestration.noise.arguments`` to the backend as keyword arguments.
    settings = yaml.safe_load(YAML_FILE.read_text(encoding="utf-8"))
    noise = settings["orchestration"]["noise"]
    arguments = noise["arguments"]
    run = settings["globals"]["simulator-arguments"]
    print("== configuration")
    print(f"backend: {noise['backend']}")
    print(f"arguments: {', '.join(arguments)}")
    same = arguments["sampling_frequency"] == run["sampling-frequency"] and arguments["duration"] == run["duration"]
    print(f"backend and globals agree on sampling frequency and duration: {same}")

    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        write_psd_files(folder)
        # The file paths in the YAML are relative to the folder gwmock runs in; here, the temporary folder.
        files = {detector: folder / path for detector, path in arguments["instrument_psd_files"].items()}

        # 3. The backend, built from the same arguments gwmock would pass.
        backend = NewtonianNoiseWithInstrument(**{**arguments, "instrument_psd_files": files})
        fs, duration = backend.sampling_frequency, arguments["duration"]
        chunk = backend.generate(duration, fs, backend.detectors)
        print("== one output file's worth of noise")
        print(f"channels: {', '.join(backend.detectors)}")
        for detector, strain in chunk.items():
            print(f"{detector}: {strain.size} samples ({duration:g} s at {fs:g} Hz), dtype {strain.dtype}")
        print(f"components: {', '.join(backend.metadata['newtonian_body12_et']['components'])}")

        # 4. Seeds. The run seed fixes every sample; another seed gives other noise.
        again = NewtonianNoiseWithInstrument(**{**arguments, "instrument_psd_files": files})
        repeat = again.generate(duration, fs, again.detectors)
        print("== seeds")
        print(f"same seed, same samples: {all(np.array_equal(chunk[d], repeat[d]) for d in chunk)}")
        other = again.generate(duration, fs, again.detectors, seed=43)
        print(f"another seed, other samples: {not np.array_equal(other['E1'], chunk['E1'])}")

        # 5. Chunks. gwmock draws a long run as consecutive chunks of one stream; with chunks of a multiple of
        #    32 s they equal one long call sample for sample.
        stream = again.generate_stream(32.0, fs, again.detectors, seed=42)
        pieces = [next(stream) for _ in range(2)]
        joined = np.concatenate([piece["E1"] for piece in pieces])
        print("== chunks")
        print(f"two 32 s chunks equal one 64 s call: {np.array_equal(joined, chunk['E1'])}")

        # 6. High sampling rates: options that only change where the Newtonian-noise model is evaluated. Here
        #    at the tutorial's rate, to show the arguments; the instrument noise keeps the full band.
        fast = NewtonianNoiseWithInstrument(
            **{**arguments, "instrument_psd_files": files, "nn_high_frequency_cutoff": 20.0, "n_grid_points": 64}
        )
        options = fast.metadata["newtonian_body12_et"]
        print("== high-rate options")
        print(f"nn_high_frequency_cutoff: {options['nn_high_frequency_cutoff']:g} Hz")
        print(f"n_grid_points: {options['n_grid_points']}")
        print(f"channels: {', '.join(fast.detectors)}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--write-psd":  # noqa: PLR2004 -- the option and its folder.
        write_psd_files(Path(sys.argv[2]))
    else:
        main()
