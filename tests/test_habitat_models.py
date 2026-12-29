"""Desktop habitat anatomy, LOD and material contracts."""

import unittest

import numpy as np

from stellar.coastal_habitats import habitat_meshes
from stellar.desktop_coast import coastal_sites
from stellar.desktop_renderer import _habitat_matrix, coastal_height, tropical_shore_x
from stellar.habitat_geometry import Surface


class TestHabitatModels(unittest.TestCase):
    def test_all_site_models_preserve_size_and_material_islands(self):
        sites = coastal_sites(tropical_shore_x, coastal_height)[-1]
        species = {kind for kind, *_ in sites} - {"tide_pool"}
        self.assertGreaterEqual(len(species), 18)
        for kind in sorted(species):
            counts, dimensions = [], []
            with self.subTest(kind=kind):
                for detail in range(3):
                    parts = habitat_meshes(kind, detail)
                    counts.append(sum(len(m.faces) for m, _, _ in parts))
                    xyz = np.concatenate([m.positions for m, _, _ in parts])
                    dimensions.append(np.ptp(xyz, axis=0))
                    self.assertTrue(np.isfinite(xyz).all())
                    for mesh, _, _ in parts:
                        self.assertGreaterEqual(mesh.faces.min(), 0)
                        self.assertLess(mesh.faces.max(), len(mesh.positions))
                        np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=1), 1, atol=1e-5)
                        a, b, c = mesh.positions[mesh.faces].transpose(1, 0, 2)
                        self.assertTrue((np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1e-10).all())
                        self.assertTrue(np.isfinite(mesh.uvs).all())
                        # Mirror eval_habitat. A triangle crossing two U islands
                        # would interpolate unrelated materials in the fragment shader.
                        ids = np.floor(mesh.uvs[:, 0] * .5 + .25).astype(int)
                        self.assertTrue(np.isin(ids, list(Surface)).all())
                        self.assertFalse(np.ptp(ids[mesh.faces], axis=1).any())
                self.assertLess(counts[0], counts[1])
                self.assertLess(counts[1], counts[2])
                np.testing.assert_allclose(dimensions[0], dimensions[2], rtol=.10)
                np.testing.assert_allclose(dimensions[1], dimensions[2], rtol=.10)

    def test_flatfish_eyes_are_on_top_and_fins_span_both_sides(self):
        parts = habitat_meshes("flatfish", 2)

        def vertices(surface):
            return np.concatenate([m.positions[(m.uvs[:, 0] // 2) == surface] for m, _, _ in parts])

        eyes = vertices(Surface.EYE)
        self.assertGreater(eyes[:, 1].min(), .09)
        self.assertGreater(eyes[:, 2].min(), .2)
        self.assertGreater(np.ptp(eyes[:, 0]), .09)
        self.assertGreater(np.ptp(vertices(Surface.FIN)[:, 0]), np.ptp(vertices(Surface.SAND)[:, 0]))

    def test_light_organs_have_distinct_positions(self):
        def lights(kind, detail):
            return np.concatenate([m.positions for m, _, glow in habitat_meshes(kind, detail) if glow > 0])

        for lod in range(3):
            self.assertGreater(lights("angler", lod)[:, 1].min(), .3)
            self.assertLess(lights("dragonfish", lod)[:, 1].min(), -.3)
            lantern = lights("lanternfish", lod)
            self.assertLess(lantern[:, 0].min(), 0)
            self.assertGreater(lantern[:, 0].max(), 0)
            self.assertGreater(np.ptp(lantern[:, 2]), .45)

    def test_bottom_dwellers_follow_the_slope_without_distortion(self):
        x, z = 132., 16.
        y = coastal_height(x, z)
        for yaw in (0, 27, 90, 173):
            m = _habitat_matrix(x, y, z, 1.15, yaw, True)
            basis = m[:3, :3]
            np.testing.assert_allclose(basis.T @ basis, np.eye(3)*1.15**2, atol=1e-6)
            for tangent in (basis[:, 0], basis[:, 2]):
                px, py, pz = m[:3, 3] + tangent * .12
                self.assertAlmostEqual(py, coastal_height(px, pz), delta=.003)
            free = _habitat_matrix(x, y, z, 1.15, yaw, False)
            np.testing.assert_allclose(free[:3, 1], [0, 1.15, 0])

    def test_squid_clear_low_tide_and_seabed_during_swim(self):
        vertices = np.concatenate([m.positions for m, _, _ in habitat_meshes("squid", 2)])
        animals = coastal_sites(tropical_shore_x, coastal_height)[-1]
        for kind, x, y, z, size, yaw in animals:
            if kind != "squid":
                continue
            matrix = _habitat_matrix(x, y, z, size, yaw, False)
            px, py, pz = (vertices @ matrix[:3, :3].T + matrix[:3, 3]).T
            # Extrema of apply_wind_sway for pelagic animals.
            self.assertLess(py.max() + .20, -.28)
            for offset in (-.32, 0, .32):
                self.assertTrue(np.all(py - .20 > coastal_height(px - .52, pz + offset)))
