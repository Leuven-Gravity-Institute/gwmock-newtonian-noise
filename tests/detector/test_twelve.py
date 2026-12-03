"""Tests for the 12-test-mass ET-Δ layout (geometry and along-beam strain projection)."""

from __future__ import annotations

import numpy as np
import pytest

from gwmock_newtonian_noise.detector import (
    MASS_ROLES,
    N_TEST_MASSES,
    TwelveMassLayout,
    mass_index,
    shared_vertex_layout,
)

D_ITM = 64.12
D_ETM = 536.35
CAVITY = 10_000.0


def _layout(
    d_itm: float = D_ITM,
    d_etm: float = D_ETM,
    tube_spacing: float = 0.0,
    inner_arm: str = "positive",
    cavity_length: float = CAVITY,
) -> TwelveMassLayout:
    return TwelveMassLayout(
        d_itm=d_itm,
        d_etm=d_etm,
        cavity_length=cavity_length,
        tube_spacing=tube_spacing,
        inner_arm=inner_arm,  # type: ignore[arg-type]
        depth=300.0,
    )


def _random_metric(rng: np.random.Generator) -> np.ndarray:
    h = rng.normal(size=(3, 3))
    return 0.5 * (h + h.T)


class TestStructure:
    """Identifiers, shapes, corner grouping and input validation."""

    def test_ids_positions_beams_shapes(self) -> None:
        """Ids positions beams shapes."""
        layout = _layout(tube_spacing=3.8)
        assert len(layout.identifiers) == N_TEST_MASSES == 12
        assert layout.identifiers[0] == "IF0.ITM1"
        assert layout.identifiers[-1] == "IF2.ETM2"
        assert len(set(layout.identifiers)) == 12
        assert layout.positions.shape == (12, 3)
        assert layout.beam_vectors.shape == (12, 3)
        np.testing.assert_allclose(np.linalg.norm(layout.beam_vectors, axis=1), 1.0)
        np.testing.assert_allclose(layout.positions[:, 2], 300.0)
        assert layout.strain_coefficients().shape == (3, 12)
        assert layout.strain_coefficients_3d().shape == (3, 12, 3)

    def test_mass_index_and_validation(self) -> None:
        """Mass index and validation."""
        assert mass_index(1, "ETM2") == 4 + MASS_ROLES.index("ETM2")
        with pytest.raises(ValueError, match="detector"):
            mass_index(3, "ITM1")
        with pytest.raises(ValueError, match="role"):
            mass_index(0, "BS")

    def test_corner_blocks_partition_and_membership(self) -> None:
        """Corner blocks partition and membership."""
        layout = _layout()
        blocks = layout.corner_blocks()
        assert len(blocks) == 3
        assert all(len(block) == 4 for block in blocks)
        assert sorted(i for block in blocks for i in block) == list(range(12))
        ids = layout.identifiers
        for corner, block in enumerate(blocks):
            assert [ids[i] for i in block] == [
                f"IF{corner}.ITM1",
                f"IF{corner}.ITM2",
                f"IF{(corner - 1) % 3}.ETM1",
                f"IF{(corner + 1) % 3}.ETM2",
            ]
            # Geometric check: every mass of a block lies near its corner vertex.
            near = np.linalg.norm(layout.positions[list(block), :2] - layout.geometry.vertices[corner, :2], axis=1)
            assert near.max() < D_ETM + 10.0

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"d_itm": -1.0}, "d_itm"),
            ({"d_etm": float("nan")}, "d_etm"),
            ({"tube_spacing": -0.1}, "tube_spacing"),
            ({"cavity_length": 0.0}, "cavity_length"),
            ({"inner_arm": "left"}, "inner_arm"),
        ],
    )
    def test_validation(self, kwargs: dict, match: str) -> None:
        """Validation."""
        with pytest.raises(ValueError, match=match):
            _layout(**kwargs)

    def test_depth_validation(self) -> None:
        """Depth validation."""
        with pytest.raises(ValueError, match="depth"):
            TwelveMassLayout(
                d_itm=1.0, d_etm=1.0, cavity_length=100.0, tube_spacing=0.0, inner_arm="positive", depth=-1.0
            )

    def test_side_length(self) -> None:
        """Side length."""
        layout = _layout(tube_spacing=3.8)
        assert layout.side_length == pytest.approx(CAVITY + D_ITM + D_ETM)
        assert layout.geometry.arm_length == pytest.approx(layout.side_length)

    def test_pair_distances_corner_validation(self) -> None:
        """Pair distances corner validation."""
        with pytest.raises(ValueError, match="corner"):
            _layout().pair_distances(3)

    def test_strain_shape_validation(self) -> None:
        """Strain shape validation."""
        with pytest.raises(ValueError, match="displacements"):
            _layout().strain(np.zeros((11, 3)))


class TestStrain:
    """Along-beam strain projection: GW limit, null-stream cancellation, reductions."""

    @pytest.mark.parametrize("tube_spacing", [0.0, 3.8, 25.0])
    @pytest.mark.parametrize("inner_arm", ["positive", "negative"])
    @pytest.mark.parametrize(("d_itm", "d_etm"), [(D_ITM, D_ETM), (0.0, 0.0), (300.0, 123.0)])
    def test_gw_limit(self, tube_spacing: float, inner_arm: str, d_itm: float, d_etm: float) -> None:
        """Gw limit."""
        layout = _layout(d_itm=d_itm, d_etm=d_etm, tube_spacing=tube_spacing, inner_arm=inner_arm)
        h = _random_metric(np.random.default_rng(1))
        displacements = 0.5 * layout.positions @ h  # dx_m = h . x_m / 2 (h symmetric)
        expected = layout.geometry.gw_response(h)
        np.testing.assert_allclose(layout.strain(displacements).real, expected, atol=1e-12)
        # Along-beam form gives the same answer.
        along = np.einsum("mi,mi->m", layout.beam_vectors, displacements)
        np.testing.assert_allclose(layout.strain_coefficients() @ along, expected, atol=1e-12)

    def test_common_displacement_gives_zero(self) -> None:
        """Common displacement gives zero."""
        layout = _layout(tube_spacing=3.8)
        vector = np.random.default_rng(2).normal(size=3)
        displacements = np.tile(vector, (12, 1))
        np.testing.assert_allclose(layout.strain(displacements), 0.0, atol=1e-15)

    @pytest.mark.parametrize("corner", [0, 1, 2])
    def test_corner_wise_null_stream_cancellation(self, corner: int) -> None:
        """Corner wise null stream cancellation."""
        layout = _layout(tube_spacing=3.8)
        vector = np.random.default_rng(3).normal(size=3)
        displacements = np.zeros((12, 3))
        displacements[list(layout.corner_blocks()[corner])] = vector
        strains = layout.strain(displacements).real
        assert np.sum(strains) == pytest.approx(0.0, abs=1e-15)
        assert np.max(np.abs(strains)) > 0.0

    def test_reduces_to_shared_vertex_layout(self) -> None:
        """Reduces to shared vertex layout."""
        layout = _layout(d_itm=0.0, d_etm=0.0, tube_spacing=0.0)
        shared = shared_vertex_layout(layout.geometry, test_mass_depth=300.0)
        for k in range(3):
            for role in ("ITM1", "ITM2"):
                np.testing.assert_allclose(
                    layout.positions[mass_index(k, role)], shared.masses[k].coordinates, atol=1e-9
                )
            np.testing.assert_allclose(
                layout.positions[mass_index(k, "ETM1")], shared.masses[(k + 1) % 3].coordinates, atol=1e-9
            )
            np.testing.assert_allclose(
                layout.positions[mass_index(k, "ETM2")], shared.masses[(k + 2) % 3].coordinates, atol=1e-9
            )
        rng = np.random.default_rng(4)
        vertex_displacements = rng.normal(size=(3, 3))
        # Every mass takes the displacement of the vertex it sits at.
        per_mass = np.empty((12, 3))
        for k in range(3):
            per_mass[mass_index(k, "ITM1")] = per_mass[mass_index(k, "ITM2")] = vertex_displacements[k]
            per_mass[mass_index(k, "ETM1")] = vertex_displacements[(k + 1) % 3]
            per_mass[mass_index(k, "ETM2")] = vertex_displacements[(k + 2) % 3]
        triples = np.array([vertex_displacements[list(d)] for d in ((0, 1, 2), (1, 2, 0), (2, 0, 1))])
        expected = shared.geometry.strain_from_test_mass_displacements(triples)
        np.testing.assert_allclose(layout.strain(per_mass), expected, atol=1e-15)

    def test_batched_complex_strain(self) -> None:
        """Batched complex strain."""
        layout = _layout(tube_spacing=3.8)
        rng = np.random.default_rng(5)
        batch = rng.normal(size=(4, 12, 3)) + 1j * rng.normal(size=(4, 12, 3))
        out = layout.strain(batch)
        assert out.shape == (4, 3)
        np.testing.assert_allclose(out[2], layout.strain(batch[2]))


class TestPairDistances:
    """Corner pair distances for the public and chiral tube layouts."""

    @staticmethod
    def _named(layout: TwelveMassLayout, corner: int) -> dict[str, float]:
        """Distances keyed by role pair, with ETMs named by the tunnel they are in."""
        d = layout.pair_distances(corner)
        # Block order: ITM1, ITM2, ETM1 (IF c-1, negative-arm tunnel), ETM2 (IF c+1, positive-arm tunnel).
        return {
            "itm_itm": d[0, 1],
            "itm1_etm_same": d[0, 3],
            "itm2_etm_same": d[1, 2],
            "itm1_etm_across": d[0, 2],
            "itm2_etm_across": d[1, 3],
            "etm_etm": d[2, 3],
        }

    @pytest.mark.parametrize("corner", [0, 1, 2])
    def test_public_geometry(self, corner: int) -> None:
        """Public geometry."""
        values = self._named(_layout(), corner)
        assert values["itm_itm"] == pytest.approx(64.12, abs=1e-3)
        assert values["itm1_etm_same"] == pytest.approx(472.23, abs=1e-3)
        assert values["itm2_etm_same"] == pytest.approx(472.23, abs=1e-3)
        assert values["itm1_etm_across"] == pytest.approx(507.338, abs=1e-3)
        assert values["itm2_etm_across"] == pytest.approx(507.338, abs=1e-3)
        assert values["etm_etm"] == pytest.approx(536.35, abs=1e-3)

    def test_pair_distances_independent_of_cavity_length(self) -> None:
        """Pair distances independent of cavity length."""
        for corner in range(3):
            np.testing.assert_allclose(
                _layout(cavity_length=10_000.0).pair_distances(corner),
                _layout(cavity_length=3_000.0).pair_distances(corner),
                atol=1e-6,
            )

    @pytest.mark.parametrize("corner", [0, 1, 2])
    @pytest.mark.parametrize(
        ("inner_arm", "itm1_across", "itm2_across"),
        [("positive", 505.398, 509.293), ("negative", 509.293, 505.398)],
    )
    def test_chiral_table(self, corner: int, inner_arm: str, itm1_across: float, itm2_across: float) -> None:
        """Chiral table."""
        values = self._named(_layout(tube_spacing=3.8, inner_arm=inner_arm), corner)
        assert values["itm_itm"] == pytest.approx(64.148, abs=1e-3)
        assert values["itm1_etm_same"] == pytest.approx(472.245, abs=1e-3)
        assert values["itm2_etm_same"] == pytest.approx(472.245, abs=1e-3)
        assert values["itm1_etm_across"] == pytest.approx(itm1_across, abs=1e-3)
        assert values["itm2_etm_across"] == pytest.approx(itm2_across, abs=1e-3)
        assert values["etm_etm"] == pytest.approx(536.353, abs=1e-3)

    @pytest.mark.parametrize("tube_spacing", [0.0, 3.8, 17.0])
    @pytest.mark.parametrize("inner_arm", ["positive", "negative"])
    def test_corner_symmetry(self, tube_spacing: float, inner_arm: str) -> None:
        """Corner symmetry."""
        layout = _layout(tube_spacing=tube_spacing, inner_arm=inner_arm)
        reference = layout.pair_distances(0)
        for corner in (1, 2):
            np.testing.assert_allclose(layout.pair_distances(corner), reference, atol=1e-6)


class TestTubeConsistency:
    """Beams stay parallel to their arm lines and on opposite sides of each tunnel."""

    @pytest.mark.parametrize("inner_arm", ["positive", "negative"])
    def test_beams_parallel_to_arms_with_cavity_length(self, inner_arm: str) -> None:
        """Beams parallel to arms with cavity length."""
        layout = _layout(tube_spacing=3.8, inner_arm=inner_arm)
        positions = layout.positions
        for k in range(3):
            positive, negative = layout.geometry.outward_arm_vectors(k)
            for near, far, arm in (("ITM1", "ETM1", positive), ("ITM2", "ETM2", negative)):
                separation = positions[mass_index(k, far)] - positions[mass_index(k, near)]
                assert np.linalg.norm(separation) == pytest.approx(CAVITY, abs=1e-6)
                np.testing.assert_allclose(separation / CAVITY, arm, atol=1e-12)

    @pytest.mark.parametrize("inner_arm", ["positive", "negative"])
    def test_opposite_sides_in_every_tunnel(self, inner_arm: str) -> None:
        """Opposite sides in every tunnel."""
        spacing = 3.8
        layout = _layout(tube_spacing=spacing, inner_arm=inner_arm)
        vertices = layout.geometry.vertices
        centroid = vertices.mean(axis=0)
        positions = layout.positions
        for first in range(3):
            second = (first + 1) % 3
            direction = (vertices[second] - vertices[first]) / np.linalg.norm(vertices[second] - vertices[first])
            normal = np.array([-direction[1], direction[0], 0.0])
            if normal @ (centroid - vertices[first]) < 0.0:
                normal = -normal  # inward
            # Tunnel (first, second) holds IF first's positive arm and IF second's negative arm.
            offsets = {}
            for label, k, near, far in (("pos", first, "ITM1", "ETM1"), ("neg", second, "ITM2", "ETM2")):
                near_off = (positions[mass_index(k, near)] - vertices[first]) @ normal
                far_off = (positions[mass_index(k, far)] - vertices[first]) @ normal
                assert near_off == pytest.approx(far_off, abs=1e-9)  # same side along the whole tunnel
                offsets[label] = near_off
            assert offsets["pos"] - offsets["neg"] == pytest.approx(
                spacing if inner_arm == "positive" else -spacing, abs=1e-9
            )
            assert abs(offsets["pos"]) == pytest.approx(spacing / 2, abs=1e-9)
            assert abs(offsets["neg"]) == pytest.approx(spacing / 2, abs=1e-9)
