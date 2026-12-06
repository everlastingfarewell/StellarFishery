"""Habitat, motion and rendering limits for the Brick's coastal wildlife."""

import unittest
from unittest.mock import patch

import numpy as np

from stellar.coast import draw_sea_life, fish_positions
from stellar.handheld import Camera, bottom_height


class SeaLifeTests(unittest.TestCase):
    def test_habitat_changes_across_shelf(self):
        # The overlapping middle cells vary gradually along the shore.
        zones = []
        for x in (-2, 15, 64):
            kinds = set()
            for z in range(-60, 61, 10):
                camera = Camera(x=x, z=z, height=-3)
                for fx, y, fz, _, _, kind in fish_positions(camera, 1.25, bottom_height):
                    bed = bottom_height(fx, fz)
                    self.assertTrue(bed < y < 0)
                    if kind == "stingray":
                        self.assertLess(y-bed, .45)
                    kinds.add(kind)
            zones.append(kinds)
        self.assertIn("silverside", zones[0])
        self.assertTrue({"butterflyfish", "stingray"}.issubset(zones[1]))
        self.assertEqual(zones[-1], {"mackerel", "moon_jelly"})
        self.assertFalse(zones[0] & zones[-1])

    def test_visible_creature_budget_keeps_nearest(self):
        school = [(1., -2., float(z), 0., 0, "mackerel") for z in np.linspace(2, 13, 30)]
        color = np.zeros((96, 128, 3), dtype=np.uint8)
        distances = np.full((96, 128), 32, dtype=np.float32)
        with patch("stellar.coast.fish_positions", return_value=school), \
             patch("stellar.coast.paint_patch") as painter:
            draw_sea_life(color, Camera(x=1, z=0, height=-2), 0., bottom_height, distances, [])
        depths = [call.args[5] for call in painter.call_args_list]
        np.testing.assert_allclose(depths, [entry[2] for entry in reversed(school[:14])])


if __name__ == "__main__":
    unittest.main()
