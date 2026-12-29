"""Checks for desktop solar time, coastal simulation budgets and water contact."""
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from stellar.desktop_app import _DesktopController, _init_app_state
from stellar.desktop_coast import (CHUNK_COUNT, DAY_SECONDS, TIDE_SECONDS, CoastClock,
                                  coastal_chunk, tide_height)
from stellar.desktop_renderer import DesktopHighPrecisionRenderer
from stellar.game import FisheryGame, Ripple


class CoastCycleTests(unittest.TestCase):
    def test_day_and_tide_have_independent_periods(self):
        clock = CoastClock()
        self.assertEqual(DAY_SECONDS, 1440)
        clock.elapsed = DAY_SECONDS
        self.assertEqual(clock.hour, clock.start_hour)
        self.assertEqual(TIDE_SECONDS, 745)
        self.assertAlmostEqual(tide_height(TIDE_SECONDS / 4), .28)
        self.assertAlmostEqual(tide_height(3 * TIDE_SECONDS / 4), -.28)
        self.assertAlmostEqual(tide_height(11), tide_height(TIDE_SECONDS + 11))
        self.assertNotAlmostEqual(tide_height(0), tide_height(DAY_SECONDS))

    def test_direction_intensity_and_color_over_both_arcs(self):
        def light_at(hour):
            clock = CoastClock(start_hour=hour)
            light = SimpleNamespace()
            clock.illuminate(light)
            self.assertAlmostEqual(math.hypot(*light.sun_direction), 1.)
            return light.sun_direction, light.sun_intensity, clock.light_rgb

        for east, west in ((7, 17), (19, 5)):
            self.assertGreater(light_at(east)[0][0], .9)
            self.assertLess(light_at(west)[0][0], -.9)
        noon, night = light_at(12), light_at(0)
        self.assertGreater(night[1], 0)
        self.assertLess(night[1], .1 * noon[1])
        self.assertGreater(night[2][2], night[2][0])
        self.assertLess(max(noon[2]) - min(noon[2]), .05)
        for hour in (6.5, 17.5):
            _, _, (r, g, b) = light_at(hour)
            self.assertGreater(r, g)
            self.assertGreater(g, b)
        for hour in (6, 18):
            for offset in (-.001, 0., .001):
                self.assertLess(light_at(hour+offset)[1], .0001)

    def test_schools_sleep_and_resume_without_catching_up(self):
        game = FisheryGame(lambda x, z: -8.)
        game.populate_coast(lambda z: 0.)
        self.assertEqual(len(game.sections), CHUNK_COUNT)
        self.assertEqual(len(game.fish), len({id(f) for f in game.fish}))
        inventory = Counter(f.species for f in game.sections[0].fish)
        for i, section in enumerate(game.sections):
            self.assertEqual(Counter(f.species for f in section.fish), inventory)
            self.assertTrue(all(coastal_chunk(f.anchor_z) == i == f.section for f in section.fish))
        player = SimpleNamespace(x=12., z=-.1)
        index = coastal_chunk(player.z)
        old = [s.fish[0].x for s in game.sections]
        game.clock.start_hour = 0
        for _ in range(3):
            game._step_schools(.05, 1., player)
        self.assertNotEqual(game.sections[index].fish[0].x, old[index])
        self.assertEqual(game.sections[index+1].fish[0].x, old[index+1])
        game._step_schools(.05, 1., player)
        for i, section in enumerate(game.sections):
            distance = abs(i-index)
            self.assertAlmostEqual(section.motion_time, .2 if not distance else .07 if distance == 1 else 0.)
            self.assertEqual(section.rise > 0., distance <= 1)
            self.assertEqual(section.fish[0].x == old[i], distance > 1)
        player.z = 359.99
        game._step_schools(.05, 400., player)
        self.assertAlmostEqual(game.sections[-1].motion_time, .05)
        self.assertAlmostEqual(game.sections[index].motion_time, .2)
        self.assertEqual(coastal_chunk(-360), 0)
        self.assertEqual(coastal_chunk(360), CHUNK_COUNT-1)

    def test_surface_impulses_only_and_one_shot_ripples(self):
        ren = object.__new__(DesktopHighPrecisionRenderer)
        ren.sea_level, ren.sim_accum = .28, 0.
        ren._prev_player, ren._pending_contacts, ren._seen_ripples = None, [], set()
        game = FisheryGame(lambda x, z: -8.)
        game.populate_coast(lambda z: 0.)
        player = SimpleNamespace(x=27., z=10., height=.84)
        swim = SimpleNamespace(locomotion="swim")
        ren._inject_gameplay_contacts(player, swim, game)
        player.z += .06
        ren._inject_gameplay_contacts(player, swim, game)
        self.assertEqual(len(ren._pending_contacts), 3)
        self.assertAlmostEqual(sum(c[4] for c in ren._pending_contacts), 0.)
        ren._pending_contacts.clear()
        player.height = -2.
        player.z += .1
        ren._inject_gameplay_contacts(player, swim, game)
        player.x, player.height = -45., 1.
        ren._inject_gameplay_contacts(player, swim, game)
        player.z += .1
        ren._inject_gameplay_contacts(player, swim, game)
        self.assertFalse(ren._pending_contacts)

        # A shallow feeding pass pushes water, a deep fish at the same x/z does not.
        fish = game.sections[coastal_chunk(player.z)].fish[0]
        fish.species, fish.depth_y = "silverside", -.15
        player.x, player.z = fish.x, fish.z
        game._step_schools(.03, 1., player)
        self.assertTrue(any(c[0] == fish.x for c in game.surface_wakes))
        game.ripples.append(Ripple(player.x, player.z, 1.))
        ren._inject_gameplay_contacts(player, swim, game)
        self.assertGreaterEqual(len(ren._pending_contacts), 3)
        ren._pending_contacts.clear()
        ren._inject_gameplay_contacts(player, swim, game)
        self.assertFalse(ren._pending_contacts)
        fish.depth_y = -4.
        game._step_schools(.03, 1.03, player)
        self.assertFalse(any(c[0] == fish.x for c in game.surface_wakes))

    def test_stats_key_and_uncapped_day_clock(self):
        app = _init_app_state(320, 180, Path("."))
        ren = SimpleNamespace(sim_time=0., ui_blur=0.)
        ctrl = _DesktopController(app, ren, Path("."))
        self.assertFalse(ctrl.show_stats)
        for k in ("1", "f1", "f10"):
            ctrl.on_key(k, True)
            ctrl.on_key(k, False)
        self.assertEqual(app.game.clock.elapsed, 0.)
        self.assertFalse(ctrl.show_stats)
        ctrl.on_key("0", True)
        ctrl.on_key("0", True)
        self.assertTrue(ctrl.show_stats)
        ctrl.on_key("0", False)
        ctrl.on_key("0", True)
        self.assertFalse(ctrl.show_stats)
        with patch.object(ctrl, "_update_hud_texture"), patch("time.perf_counter", return_value=ctrl.prev_t+60):
            self.assertAlmostEqual(ctrl.step_frame(), .05)
        self.assertAlmostEqual(app.game.clock.hour, 10.)
        self.assertNotIn("任务", app.game_hud_text())
        self.assertNotIn("太阳方向", [item.label for page in app.menu.pages for item in page.items])
