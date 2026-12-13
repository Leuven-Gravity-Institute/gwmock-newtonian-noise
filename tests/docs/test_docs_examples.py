"""The documentation example prints the numbers that the model page tabulates; the preset table matches the code."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gwmock_newtonian_noise.twelve import preset

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "docs" / "examples" / "twelve_tm_alpha.py"
PAGE = ROOT / "docs" / "twelve_test_mass_model.md"
FREQUENCIES = ("1", "2", "3", "5", "7", "10")
#: A signed number with the three decimals of the page table.
NUMBER = re.compile(r"^[+-]\d+\.\d{3}$")


def _example_rows() -> dict[tuple[str, str], list[str]]:
    """Run the example in a fresh single-thread interpreter and return ``(preset, p) -> values`` as printed."""
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    start = time.perf_counter()
    done = subprocess.run(  # noqa: S603 -- runs this interpreter on the repository's example file
        [sys.executable, "-I", str(EXAMPLE)], capture_output=True, text=True, check=False, env=environment, timeout=120
    )
    assert done.returncode == 0, done.stderr
    assert time.perf_counter() - start < 30.0
    lines = done.stdout.strip().splitlines()
    assert lines[0].split()[0] == "preset"
    assert [t for t in lines[0].split() if t not in ("preset", "p", "Hz")] == list(FREQUENCIES)
    rows = {}
    for line in lines[1:]:
        name, label, *values = line.split()
        rows[(name, label)] = values
    return rows


def _page_rows() -> dict[tuple[str, str], list[str]]:
    """Return the same mapping from the alpha table of the model page."""
    rows = {}
    for line in PAGE.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 8 and cells[0].startswith("`") and all(NUMBER.match(c) for c in cells[2:]):
            label = "p_eq" if "eq" in cells[1] else cells[1]
            rows[(cells[0].strip("`"), label)] = cells[2:]
    return rows


@pytest.fixture(scope="module")
def example_rows() -> dict[tuple[str, str], list[str]]:
    """The printed table, parsed."""
    return _example_rows()


class TestAlphaExample:
    """``docs/examples/twelve_tm_alpha.py``: runs fast, prints both presets and both ``p``, matches the page."""

    def test_prints_every_preset_and_p_at_the_six_frequencies(self, example_rows) -> None:
        """Two presets times ``p_eq`` and ``1/3``, six well-formed numbers each."""
        assert set(example_rows) == {
            (name, label) for name in ("et_lf_triangle", "simplified_400m") for label in ("p_eq", "1/3")
        }
        for values in example_rows.values():
            assert len(values) == len(FREQUENCIES)
            assert all(NUMBER.match(v) for v in values), values

    def test_output_equals_the_table_on_the_model_page(self, example_rows) -> None:
        """The page table is the example's output to the table's three decimals (no row missing on either side)."""
        page = _page_rows()
        assert page, "the alpha table was not found on the model page"
        assert page == example_rows

    def test_correlation_physics_sanity(self, example_rows) -> None:
        """Alpha is negative at 1 Hz and changes sign with frequency; coherences stay below one."""
        for values in example_rows.values():
            numbers = [float(v) for v in values]
            assert numbers[0] < 0.0 < numbers[-1]
            assert all(abs(n) < 1.0 for n in numbers)


class TestPresetTable:
    """The preset table of the model page repeats the values of ``preset(...)``."""

    @staticmethod
    def _table() -> dict[str, tuple[str, str]]:
        rows = {}
        for line in PAGE.read_text(encoding="utf-8").splitlines():
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) == 3 and cells[0] and not set(cells[0]) <= {"-", " "}:
                rows[cells[0]] = (cells[1], cells[2])
        return rows

    @staticmethod
    def _number(text: str) -> float:
        text = text.replace(" ", "")
        if "/" in text:
            numerator, denominator = text.split("/")
            return float(numerator) / float(denominator)
        return float(text)

    def test_values_equal_the_code(self) -> None:
        """Speeds, density, distances, cavity length, tube spacing, depth, cavern radius and ``p`` agree."""
        table = self._table()
        keys = {
            "$c_P$ (m/s)": lambda v: v["medium"]["c_p"],
            "$c_S$ (m/s)": lambda v: v["medium"]["c_s"],
            "$\\rho_0$ (kg/m³)": lambda v: v["medium"]["density"],
            "input-mass distance $d_{\\mathrm{ITM}}$ from vertex (m)": lambda v: v["geometry"]["d_itm"],
            "end-mass distance $d_{\\mathrm{ETM}}$ from far vertex (m)": lambda v: v["geometry"]["d_etm"],
            "cavity length $L$ (m)": lambda v: v["geometry"]["cavity_length"],
            "tube spacing (m)": lambda v: v["geometry"]["tube_spacing"],
            "depth (m)": lambda v: v["geometry"]["depth"],
            "cavern radius $R$ (m)": lambda v: v["cavern_radius"],
            "$p$ of the incoming field": lambda v: v["p"],
        }
        assert set(keys) <= set(table), set(keys) - set(table)
        for column, name in enumerate(("et_lf_triangle", "simplified_400m")):
            values = preset(name)
            for label, getter in keys.items():
                assert self._number(table[label][column]) == pytest.approx(getter(values), rel=1e-12), (name, label)
