"""Checks for desktop solar time, coastal simulation budgets and water contact."""
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from stellar.desktop_app import _DesktopController, _init_app_state
from stellar.desktop_coast import (CHUNK_COUNT, DAY_SECONDS, TIDE_SECONDS, CoastClock,
                                  DEFAULT_WIND, coastal_chunk, tide_height, wave_limit)
from stellar.desktop_renderer import DesktopHighPrecisionRenderer, coastal_height, tropical_shore_x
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

    def test_panel_tide_tracks_time_independent_of_wind(self):
        app = _init_app_state(1280, 720, Path("."))
        ren = SimpleNamespace(width=1280, height=720, wind_speed=4.2, sim_time=0.)
        ren.set_wind = lambda speed: setattr(ren, "wind_speed", speed)
        ctrl = _DesktopController(app, ren, Path("."))
        app.game.clock.elapsed = 173.
        tide = app.game.sea_level
        ctrl.on_key("2", True)
        with patch.object(app.game, "primary_action") as fire:
            ctrl.on_mouse_button(1, True, 960, 144)
            ctrl.on_mouse_move(1290, 300)
            self.assertEqual(ren.wind_speed, 42.)
            self.assertEqual(app.game.sea_level, tide)
            ctrl.on_mouse_move(500, 144)
            self.assertEqual(ren.wind_speed, 0.)
            ctrl.on_mouse_button(1, False, 500, 144)
            ctrl.on_mouse_move(1100, 144)
            self.assertEqual(ren.wind_speed, 0.)
            fire.assert_not_called()
        self.assertEqual(app.game.sea_level, tide)
        ctrl.on_key("1", True)
        ctrl.on_mouse_button(1, True, 1262, 144)
        ctrl.on_mouse_button(1, False, 1262, 144)
        ctrl.on_scroll(-1.)
        self.assertEqual(app.game.clock.minute_of_day, 1438)
        self.assertAlmostEqual(app.game.sea_level, tide_height(1438 - 9*60))

    def test_desktop_pauses_gear_but_keeps_ecology_running(self):
        app = _init_app_state(320, 180, Path("."))
        game, cam = app.game, app.ocean.camera
        ctrl = _DesktopController(app, SimpleNamespace(sim_time=0.), Path("."))
        self.assertNotIn("渔场", [p.title for p in app.menu.pages])
        self.assertEqual(app.game_hud_text(), "")
        self.assertFalse(game.unlocked)
        before = game.ammo, game.coins, game.door_open
        cam.x, cam.z = game.crate_pos
        for key in "1234f":
            ctrl.on_key(key, True, ctrl_held=key.isdigit())
            ctrl.on_key(key, False)
        ctrl.on_mouse_button(1, True, 20, 20)
        ctrl.on_mouse_button(1, False, 20, 20)
        self.assertIsNone(game.weapon)
        self.assertFalse(game.fire(cam))
        self.assertFalse(game.cast_rod(cam))
        self.assertFalse(game.nearby_station(cam)[1])
        self.assertEqual((game.ammo, game.coins, game.door_open), before)
        self.assertFalse(game.projectiles)
        self.assertEqual(game.fishing.state, "idle")
        game.step(.05, 1., player_cam=cam)
        self.assertGreater(game.sections[coastal_chunk(cam.z)].motion_time, 0.)

    def test_walk_continuously_between_sand_and_pier(self):
        game = _init_app_state(320, 180, Path(".")).game
        x, z = -20., game.pier_z
        eye = coastal_height(x, z) + 1.55
        path = np.linspace(-20., -8., 121)
        for target in np.concatenate((path, path[::-1])):
            x, new_eye, z, grounded, _ = game.resolve_move_3d(x, eye, z, target, eye-.05, z)
            self.assertTrue(grounded)
            self.assertAlmostEqual(x, target)
            self.assertLess(abs(new_eye-eye), .015)
            eye = new_eye
        self.assertAlmostEqual(eye, coastal_height(x, z)+1.55)

    def test_intertidal_bursts_are_individual_smooth_and_replayable(self):
        from stellar.desktop_renderer import MOBILE_SHORE, shore_motion
        for kind in MOBILE_SHORE:
            a = np.array([shore_motion(kind, 1., 7., t) for t in np.arange(0., 30., .02)])
            self.assertLessEqual(abs(a).max(), 1.)
            self.assertGreater(a[:, 2].max(), .4)
            self.assertIn(0., a[:, 2])
            self.assertLess(abs(np.diff(a[:, :2], axis=0)).max(), .35)
            self.assertFalse(np.allclose(a[:500], a[500:1000]))
            self.assertFalse(np.allclose(a[0], shore_motion(kind, 2., 7., 0.)))
            np.testing.assert_allclose(a[250], shore_motion(kind, 1., 7., 5.))

    def test_shallow_species_clear_lowest_storm_trough(self):
        from stellar.desktop_coast import CORAL_HEIGHT, SHALLOW_HEIGHT, MAX_WIND, SUBMERGED_TOP
        from stellar.game import FISH_CLEARANCE
        game = _init_app_state(320, 180, Path(".")).game
        for x, z, variant, scale, *_ in game.corals:
            self.assertLessEqual(coastal_height(x, z) + CORAL_HEIGHT[variant]*scale, SUBMERGED_TOP+.001)
        for kind, x, y, z, scale, _ in game.habitats:
            if x - tropical_shore_x(z) < 6:
                continue  # Intertidal animals may stand on exposed sand.
            if kind in SHALLOW_HEIGHT:
                self.assertLessEqual(y + SHALLOW_HEIGHT[kind]*scale, SUBMERGED_TOP+.001)
            if kind == "squid":
                self.assertLessEqual(y + .20 + .12*scale, SUBMERGED_TOP)
        for fish in game.fish:
            above, below, _ = FISH_CLEARANCE[fish.species]
            # A sleeping fish must be safe when tide and wind change before its next tick.
            trough = -.28 - wave_limit(MAX_WIND)
            self.assertLessEqual(fish.submerged_y(trough) + above, trough+1e-6)
            fish.scare(-1., .25)
            fish.update(12., .05, coastal_height, shore=tropical_shore_x,
                        level=-.28, wave_depth=wave_limit(MAX_WIND))
            self.assertLessEqual(fish.y + above, trough+1e-6)
            self.assertGreaterEqual(fish.y - below, coastal_height(fish.x, fish.z)-1e-6)

    def test_gpu_moving_crab_only_disturbs_water_at_contact(self):
        from stellar.config import DT
        from stellar.desktop_renderer import shore_motion

        ren = DesktopHighPrecisionRenderer(320, 180)
        ren.set_wind(0.)
        game = FisheryGame(coastal_height, equipment_enabled=False)
        x, z = tropical_shore_x(12.) + 2., 12.
        game.habitats = [("crab", x, coastal_height(x, z), z, 1., 0.)]
        game.populate_coast(tropical_shore_x)
        section = game.sections[coastal_chunk(z)]
        section.motion_time = max(np.arange(0., 10., .05), key=lambda t: shore_motion("crab", x, z, t)[2])
        cam = SimpleNamespace(x=x, z=z, height=2.)
        ren._ensure_terrain_and_bathymetry(cam)

        def field(buffer):
            return np.frombuffer(ren.queue.read_buffer(buffer), np.float32).reshape(-1, 4)[:, 0]

        for tide in (-.28, .28, 0.):
            ren.sea_level = tide
            ren._inject_gameplay_contacts(cam, None, game, dt=DT)
            enc = ren.device.create_command_encoder()
            ren._advance_ocean_sim(enc, DT, x, z)
            ren.queue.submit([enc.finish()])
            waves = field(ren.wave_bufs[ren.wave_phase])
            foam = field(ren.foam_bufs[ren.foam_phase])
            if tide:
                self.assertFalse(waves.any() or foam.any())
            else:
                self.assertLess(waves.min(), -.001)
                self.assertGreater(waves.max(), .0005)
                self.assertGreater(foam.max(), .1)

    def test_gpu_breakers_reach_beach_without_dry_gaps(self):
        from wgpu.utils.compute import compute_with_buffers
        from stellar.config import SHADERS

        # Run the actual shared WGSL with worst-case FFT troughs and impulses.
        shader = (SHADERS / "desktop_surf.wgsl").read_text(encoding="utf8") + """
        @group(0) @binding(0) var<storage,read> inputs: array<vec4<f32>>;
        @group(0) @binding(1) var<storage,read_write> result: array<vec4<f32>>;
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            let a = inputs[2u * id.x];
            let b = inputs[2u * id.x + 1u];
            let q = surface_sample(a.xy, a.z, a.w, b.x, b.y, b.z, b.w, sin(a.x*7.0)*1.2);
            let crest = offshore_wave(a.xy, a.w, b.y);
            let beach = shore_height(a.y, a.w, b.x, b.y, b.z);
            result[id.x] = vec4<f32>(q.height, crest.x, beach, q.rush);
        }
        """
        count = 256
        rng = np.random.default_rng(428)
        rows = np.zeros((count, count, 8), np.float32)
        z = rng.uniform(-359, 359, (count, 1))
        x = tropical_shore_x(z) + np.linspace(-30., 40., count)
        rows[:, :, 0], rows[:, :, 1], rows[:, :, 2] = x, z, coastal_height(x, z)
        rows[:, :, 3] = rng.uniform(0., 3600., (count, 1))
        rows[:, :, 4] = rng.choice([-.28, 0., .28], (count, 1))
        rows[:, :, 5] = rng.choice([0., 1., 2., 3., 6., 10.], (count, 1))
        rows[:, :, 6] = wave_limit(rows[:, :, 5]*DEFAULT_WIND)
        rows[:, :, 7] = rng.uniform(-4., 4., (count, count))
        # Follow the same packet from 145 m offshore to the swash and sample
        # the shoreline over one full launch cycle at five wind settings.
        for i, wind in enumerate((0., 1., 2., 4., 10.)):
            rows[i, :, :] = 0.
            rows[i, :, 0] = -6.
            rows[i, :, 3] = np.arange(count) * 36. / count
            rows[i, :, 5:7] = (wind, wave_limit(wind*DEFAULT_WIND))
        rows[5] = rows[4]
        rows[5, :, 0] = 145.
        rows[5, :, 3] -= 18.
        data = compute_with_buffers({0: rows}, {1: count*count*16}, shader, n=count*count//64)
        out = np.frombuffer(data[1], np.float32).reshape(count, count, 4)
        self.assertTrue(np.isfinite(out).all())
        wet = out[6:, :, 0] > rows[6:, :, 2]
        self.assertTrue((~wet[:, 0] & wet[:, -1]).all())
        self.assertFalse((wet[:, :-1] & ~wet[:, 1:]).any())
        self.assertTrue((abs(out[:, :, 0]-rows[:, :, 4]) <= rows[:, :, 6]+1e-6).all())
        self.assertFalse(out[:3, :, 1].any())
        self.assertGreater(out[4, :, 1].max(), .45)
        np.testing.assert_allclose(out[4, :, 1], out[5, :, 1], atol=2e-5)
        self.assertFalse(out[0, :, 2].any())
        self.assertGreater(np.ptp(out[4, :, 2]), 2 * np.ptp(out[1, :, 2]))

    def test_jump_sends_one_balanced_impact_at_first_water_contact(self):
        app = _init_app_state(320, 180, Path("."))
        ren = DesktopHighPrecisionRenderer.__new__(DesktopHighPrecisionRenderer)
        ren.sim_time = ren.ui_blur = 0.
        ren._pending_contacts = []
        ctrl = _DesktopController(app, ren, Path("."))
        cam = app.ocean.camera
        cam.x, cam.height, cam.z = 15., 4., -6.
        ctrl.grounded = False
        with patch.object(ctrl, "_update_hud_texture"):
            for _ in range(14):
                ctrl.prev_t -= .05
                ctrl.step_frame()
        self.assertTrue(ctrl.in_water)
        self.assertEqual(len(ren._pending_contacts), 2)
        center, crest = ren._pending_contacts
        self.assertLess(center[2], crest[2])
        self.assertLess(center[4], -50.)
        self.assertAlmostEqual(center[4] + crest[4], 0.)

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
