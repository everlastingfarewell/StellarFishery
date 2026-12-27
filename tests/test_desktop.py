"""Unit & GPU integration tests for Desktop High-Precision Renderer, Loop Subdivision & M4 Assets."""
import math
import unittest

import numpy as np

from stellar.app import App
from stellar.assets_hq import (
    _icosahedron_mesh,
    hq_board_parts,
    hq_broadleaf_meshes,
    hq_bush_mesh,
    hq_cabin_parts,
    hq_coral_mesh,
    hq_crate_parts,
    hq_fish_mesh,
    hq_fishing_rod_parts,
    hq_grill_parts,
    hq_palm_meshes,
    hq_pier_parts,
    hq_pine_meshes,
    hq_rock_mesh,
    hq_weapon_parts,
    hq_worktable_parts,
)
from stellar.desktop_renderer import (
    FFT_SIZE,
    TIME_PRESETS,
    DesktopHighPrecisionRenderer,
    build_adaptive_coast_mesh,
    coastal_height,
    jonswap_seeds_64,
    reversed_z_view_proj,
    tropical_shore_x,
)
from stellar.handheld import Camera
from stellar.scene import cube, sphere
from stellar.subdiv import loop_subdivide


class TestLoopSubdivision(unittest.TestCase):
    def test_icosahedron_euler_and_face_growth(self):
        ico = _icosahedron_mesh(1.0)
        self.assertEqual(len(ico.positions), 12)
        self.assertEqual(len(ico.faces), 20)

        s1 = loop_subdivide(ico, levels=1, crease_angle_deg=180.0)
        # Closed icosahedron: V=12, E=30, F=20 -> V'=42, F'=80
        self.assertEqual(len(s1.positions), 42)
        self.assertEqual(len(s1.faces), 80)
        norms = np.linalg.norm(s1.normals, axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-4))

        s2 = loop_subdivide(ico, levels=2, crease_angle_deg=180.0)
        self.assertEqual(len(s2.faces), 320)
        self.assertTrue(np.isfinite(s2.positions).all())

    def test_crease_preservation_pins_cube_corners(self):
        box = cube(1.0)
        # With crease_angle=65 deg, 90-degree cube edges are sharp creases -> corners stay pinned at r = sqrt(3)/2
        sharp = loop_subdivide(box, levels=1, crease_angle_deg=65.0)
        self.assertEqual(len(sharp.faces), len(box.faces) * 4)
        sharp_r = float(np.max(np.linalg.norm(sharp.positions, axis=1)))
        self.assertAlmostEqual(sharp_r, math.sqrt(3.0) * 0.5, places=4)

        # With crease_angle=180 deg, cube corners round smoothly inward toward a sphere
        smooth = loop_subdivide(box, levels=1, crease_angle_deg=180.0)
        smooth_r = float(np.max(np.linalg.norm(smooth.positions, axis=1)))
        self.assertLess(smooth_r, 0.72)


class TestHQAssets(unittest.TestCase):
    def _assert_valid_mesh(self, mesh):
        self.assertGreater(len(mesh.positions), 0)
        self.assertGreater(len(mesh.faces), 0)
        self.assertTrue(np.isfinite(mesh.positions).all())
        self.assertTrue(np.isfinite(mesh.normals).all())
        self.assertGreaterEqual(int(mesh.faces.min()), 0)
        self.assertLess(int(mesh.faces.max()), len(mesh.positions))

    def test_trees_rocks_fish_weapons_rod(self):
        for m in hq_palm_meshes(1):
            self._assert_valid_mesh(m)
        for m in hq_broadleaf_meshes(1):
            self._assert_valid_mesh(m)
        for m in hq_pine_meshes():
            self._assert_valid_mesh(m)
        self._assert_valid_mesh(hq_bush_mesh())
        for cv in (0, 1, 2, 3):
            cm = hq_coral_mesh(cv)
            self._assert_valid_mesh(cm)
            self.assertGreaterEqual(len(cm.faces), 1000)
        for d_open in (False, True):
            cparts = hq_cabin_parts(-15.0, -10.0, 2.0, door_open=d_open)
            self.assertGreaterEqual(len(cparts), 8)
            for p in cparts:
                self._assert_valid_mesh(p.mesh)
        pparts = hq_pier_parts(-12.0)
        self.assertGreaterEqual(len(pparts), 4)
        for p in pparts:
            self._assert_valid_mesh(p.mesh)
        for builder, args in (
            (hq_grill_parts, (-8.8, -9.2, 1.0)),
            (hq_worktable_parts, (-8.8, -9.2, 1.0)),
            (hq_crate_parts, (-8.8, -12.6, 1.0)),
            (hq_board_parts, (-8.8, -6.2, 1.0)),
        ):
            parts = builder(*args)
            self.assertGreaterEqual(len(parts), 4)
            for p in parts:
                self._assert_valid_mesh(p.mesh)

        r0 = hq_rock_mesh(0, subdiv_level=0)
        r1 = hq_rock_mesh(0, subdiv_level=1)
        r2 = hq_rock_mesh(0, subdiv_level=2)
        self._assert_valid_mesh(r0)
        self._assert_valid_mesh(r1)
        self._assert_valid_mesh(r2)
        self.assertGreater(len(r1.faces), len(r0.faces))
        self.assertGreater(len(r2.faces), len(r1.faces))
        # Creased rock normals preserve hard angular basalt facets (split per face corner)
        self.assertEqual(len(r1.positions), len(r1.faces) * 3)

        for sp in ("silverside", "butterflyfish", "stingray", "mackerel", "moon_jelly"):
            fm = hq_fish_mesh(sp, subdiv_level=1)
            self._assert_valid_mesh(fm)
            self.assertGreaterEqual(len(fm.faces), 1200)

        for wid in ("harpoon", "scatter", "shock"):
            wparts = hq_weapon_parts(wid, subdiv_level=1)
            self.assertGreaterEqual(len(wparts), 6)
            for wm, _ in wparts:
                self._assert_valid_mesh(wm)

        rod_parts, tip = hq_fishing_rod_parts(
            np.array([0.0, 1.5, 0.0], np.float32),
            np.array([1.0, 0.0, 0.0], np.float32),
            np.array([0.0, 1.0, 0.0], np.float32),
            np.array([0.0, 0.0, 1.0], np.float32),
            bend=0.6,
        )
        self.assertGreaterEqual(len(rod_parts), 10)
        self.assertTrue(np.isfinite(tip).all())


class TestDesktopMathAndRenderer(unittest.TestCase):
    def test_jonswap_64_and_adaptive_coast(self):
        s = jonswap_seeds_64(speed=4.2)
        self.assertEqual(s.shape, (3, FFT_SIZE, FFT_SIZE))
        self.assertEqual(s.dtype, np.complex64)
        self.assertEqual(complex(s[0, 0, 0]), 0.0)
        self.assertTrue(np.all(s[:, FFT_SIZE // 2, :] == 0.0))
        self.assertTrue(np.all(s[:, :, FFT_SIZE // 2] == 0.0))

        mesh = build_adaptive_coast_mesh(0.0, 0.0, cells=128)
        xs = np.unique(mesh.positions[:, 0])
        min_dx = float(np.min(np.diff(xs)))
        span = float(xs.max() - xs.min())
        self.assertLess(min_dx, 0.45)
        self.assertGreater(span, 400.0)
        # Organic curved bay shoreline (non-straight!) + wide multi-tier beach profile
        zs = np.linspace(-30.0, 20.0, 64)
        sh = tropical_shore_x(zs)
        self.assertGreater(float(sh.max() - sh.min()), 4.0)
        self.assertGreater(float(coastal_height(-16.0, -12.0)), 0.55)
        self.assertLess(float(coastal_height(-16.0, -12.0)), 1.65)

    def test_reversed_z_projection(self):
        cam = Camera(x=0.0, z=0.0, yaw=0.0, pitch=0.0, height=2.0)
        vp, inv_vp, _, _, _ = reversed_z_view_proj(cam, 1280, 720, near=0.2, far=500.0)
        self.assertTrue(np.allclose(vp @ inv_vp, np.eye(4), atol=1e-4))
        p_near = vp @ np.array([0.0, 2.0, 0.2, 1.0], np.float32)
        p_far = vp @ np.array([0.0, 2.0, 500.0, 1.0], np.float32)
        self.assertAlmostEqual(float(p_near[2] / p_near[3]), 1.0, places=4)
        self.assertAlmostEqual(float(p_far[2] / p_far[3]), 0.0, places=4)
        self.assertAlmostEqual(float(p_near[3]), 0.2, places=4)

    def test_gpu_offscreen_pipeline_all_modes(self):
        app = App(width=320, height=180)
        app.game.bottom_fn = coastal_height
        ren = DesktopHighPrecisionRenderer(320, 180)
        cam = app.ocean.camera
        cam.x, cam.z, cam.height, cam.yaw, cam.pitch = -3.8, -12.0, 1.9, 1.08, -0.14

        # Step water PDE + contact splash + FFT + foam
        ren.add_contact(0.5, -12.0, 0.6, (0.0, -18.0, 0.0))
        img_noon = ren.render_to_pil(cam, app.scene, game=app.game, dt=0.03)
        arr_noon = np.asarray(img_noon)
        self.assertEqual(arr_noon.shape, (180, 320, 3))
        self.assertGreater(float(arr_noon.std()), 15.0)

        # Underwater Snell's window, caustics & zero NaN black-spot regression on dense brain coral
        cam.x, cam.z, cam.height, cam.yaw, cam.pitch = 6.5, -13.0, -1.5, 0.35, 0.18
        img_uw = ren.render_to_pil(cam, app.scene, game=app.game, dt=0.03)
        arr_uw = np.asarray(img_uw)
        self.assertGreater(float(arr_uw.std()), 10.0)
        uw_black = int(((arr_uw[:, :, 0] == 0) & (arr_uw[:, :, 1] == 0) & (arr_uw[:, :, 2] == 0)).sum())
        self.assertEqual(uw_black, 0)

        brain_corals = [c for c in app.game.corals if c[2] == 1]
        if brain_corals:
            bx, bz = brain_corals[0][0], brain_corals[0][1]
            by = float(coastal_height(bx, bz))
            cam.x, cam.z, cam.height, cam.yaw, cam.pitch = bx - 2.2, bz - 1.2, by + 0.65, 1.08, -0.22
            arr_bc = np.asarray(ren.render_to_pil(cam, app.scene, game=app.game, dt=0.03))
            bc_black = int(((arr_bc[:, :, 0] == 0) & (arr_bc[:, :, 1] == 0) & (arr_bc[:, :, 2] == 0)).sum())
            self.assertEqual(bc_black, 0)

        # Double-buffered pipelined GPU readback (multi-frame stability + valid RGBA)
        for _ in range(3):
            rgba_pipe = ren.render_rgba_pipelined(cam, app.scene, game=app.game, dt=0.02)
            self.assertEqual(rgba_pipe.shape, (180, 320, 4))
            self.assertGreater(float(rgba_pipe[:, :, :3].std()), 5.0)

        # Teleport back to beach (verifying clean ring-buffer recenter) + cycle presets & subdiv
        ren.cycle_sea_preset()
        ren.cycle_subdiv()
        cam.x, cam.z, cam.height, cam.yaw, cam.pitch = -4.5, -19.5, 2.0, -0.55, -0.06
        app.scene.light.sun_direction = TIME_PRESETS[2][1]
        img_sunset = ren.render_to_pil(cam, app.scene, game=app.game, dt=0.03)
        self.assertGreater(float(np.asarray(img_sunset).std()), 12.0)

    def test_desktop_controller_menus_qte_and_hotkeys(self):
        from pathlib import Path
        import tempfile
        from stellar.desktop_app import _DesktopController, _init_app_state

        with tempfile.TemporaryDirectory() as tmp:
            app = _init_app_state(320, 180, Path(tmp))
            ren = DesktopHighPrecisionRenderer(320, 180)
            ctrl = _DesktopController(app, ren, Path(tmp))

            # Open menu -> create cube -> place -> confirm -> edit color choice -> rename keyboard -> close
            ctrl.on_key("m", True); ctrl.on_key("m", False)
            self.assertTrue(app.menu.open)
            ctrl.on_key("enter", True); ctrl.on_key("enter", False)
            self.assertIsNotNone(app.placing)
            ctrl.step_frame()
            ctrl.on_key("enter", True); ctrl.on_key("enter", False)
            self.assertIsNone(app.placing)
            self.assertEqual(len(app.scene.objects), 1)

            app.edit_colour()
            self.assertTrue(app.choice.active)
            ctrl.step_frame()
            ctrl.on_key("enter", True); ctrl.on_key("enter", False)
            self.assertFalse(app.choice.active)

            # Cast rod -> enter QTE -> pull -> render QTE HUD without error -> cancel
            ctrl.on_key("1", True); ctrl.on_key("1", False)
            ctrl.on_mouse_button(1, True, 160, 90); ctrl.on_mouse_button(1, False, 160, 90)
            self.assertEqual(app.game.fishing.state, "casting")
            app.game.fishing.wait_duration = 0.04
            for _ in range(25):
                ctrl.prev_t -= 0.05
                ctrl.step_frame()
                if app.game.fishing.state == "qte":
                    break
            self.assertEqual(app.game.fishing.state, "qte")
            # Doing nothing for ~1.5s after bite must NOT falsely snap the line!
            for _ in range(30):
                ctrl.prev_t -= 0.05
                ctrl.step_frame()
            self.assertEqual(app.game.fishing.state, "qte")
            self.assertLess(app.game.fishing.snap_risk, 0.25)

            ctrl.on_mouse_button(1, True, 160, 90)
            ctrl.prev_t -= 0.05
            ctrl.step_frame()
            ctrl.on_mouse_button(1, False, 160, 90)
            ctrl.on_key("escape", True); ctrl.on_key("escape", False)
            self.assertEqual(app.game.fishing.state, "idle")

            # Ctrl+H frosted-glass Help modal + GPU backdrop blur + Esc close
            ctrl.on_key("h", True, ctrl_held=True); ctrl.on_key("h", False, ctrl_held=True)
            self.assertTrue(ctrl.help_open)
            for _ in range(8):
                ctrl.prev_t -= 0.05
                ctrl.step_frame()
            self.assertGreater(ren.ui_blur, 0.5)
            img_help = ren.render_to_pil(app.ocean.camera, app.scene, game=app.game, dt=1 / 60)
            self.assertEqual(img_help.size, (320, 180))
            ctrl.on_key("escape", True); ctrl.on_key("escape", False)
            self.assertFalse(ctrl.help_open)

            # Realistic physics: jumping with Space obeys gravity (never flies to sky!), Ctrl does NOT dive
            cam = app.ocean.camera
            cam.x, cam.z, cam.yaw, cam.pitch = -10.0, -16.0, 0.0, 0.0
            g0 = float(coastal_height(cam.x, cam.z))
            cam.height = g0 + 1.55
            ctrl._last_cam_h = cam.height
            ctrl.in_water = False
            ctrl.grounded = True
            ctrl.on_key(" ", True)
            max_h = cam.height
            for _ in range(30):
                ctrl.prev_t -= 0.04
                ctrl.step_frame()
                max_h = max(max_h, cam.height)
            ctrl.on_key(" ", False)
            self.assertGreater(max_h, g0 + 2.0)
            self.assertLess(max_h, g0 + 3.6)  # realistic jump arc, zero sky-flying!

            # Verify wide beach layout: forest pushed inland & fish schools placed offshore!
            self.assertTrue(all(f[0] <= -20.0 for f in app.game.forest))
            self.assertGreaterEqual(min(fi.anchor_x for fi in app.game.fish), 6.5)

            # 3D view-oriented swimming: looking DOWN + W dives underwater; looking UP + W swims back UP (capped at water!)
            cam.x, cam.z, cam.yaw, cam.pitch = 6.0, -18.0, 0.0, -0.78
            cam.height = 0.50
            ctrl._last_cam_h = cam.height
            ctrl.in_water = True
            ctrl.on_key("w", True)
            for _ in range(18):
                ctrl.prev_t -= 0.05
                ctrl.step_frame()
            self.assertEqual(app.cam_state.locomotion, "dive")
            self.assertLess(cam.height, -0.35)
            self.assertLess(app.cam_state.swim_pitch, -0.2)
            # Now look UP + hold W -> swims upward & head pitches UP, capped at surface (never flies!)
            cam.pitch = 0.80
            for _ in range(28):
                ctrl.prev_t -= 0.05
                ctrl.step_frame()
            ctrl.on_key("w", False)
            self.assertGreater(app.cam_state.swim_pitch, 0.2)
            self.assertLessEqual(cam.height, 0.70)

            # 3D collision verification: trees, cabin porch railings, extended 16.8m pier deck/underside & rock tops!
            # 1) Tree trunk collision
            tx, tz, _, _, _ = next(f for f in app.game.forest if f[2] == "broadleaf")
            ty = float(coastal_height(tx, tz)) + 1.55
            rx, _, rz, _, _ = app.game.resolve_move_3d(tx - 1.5, ty, tz, tx, ty, tz, scene=app.scene)
            self.assertLess(rx, tx - 0.2)
            # 2) Cabin porch railing collision
            cx_c, cz_c = app.game.cabin_pos
            gy_c = float(coastal_height(cx_c, cz_c))
            rx_r, _, _, _, _ = app.game.resolve_move_3d(cx_c + 2.7, gy_c + 1.77, cz_c + 1.35, cx_c + 3.7, gy_c + 1.77, cz_c + 1.35)
            self.assertLess(rx_r, cx_c + 3.2)
            # 3) Extended 16.8m Pier top floor support (both mid & seaward tip!) & underside ceiling blocking
            _, py_top, _, p_grd, p_sup = app.game.resolve_move_3d(8.2, 2.25, app.game.pier_z, 8.2, 1.95, app.game.pier_z)
            self.assertTrue(p_grd)
            self.assertAlmostEqual(p_sup, 0.58, places=2)
            _, py_ceil, _, _, _ = app.game.resolve_move_3d(2.0, -0.35, app.game.pier_z, 2.0, 0.40, app.game.pier_z, swimming=True)
            self.assertLessEqual(py_ceil, 0.22)
            # 4) Rock top collision (standing solidly on boulder instead of falling through!)
            rkx, rkz, _, _, _ = next(r for r in app.game.rocks if r[4] == 0)
            r_bed = float(coastal_height(rkx, rkz))
            _, ry_top, _, r_grd, r_sup = app.game.resolve_move_3d(rkx, r_bed + 2.6, rkz, rkx, r_bed + 1.4, rkz)
            self.assertTrue(r_grd)
            self.assertGreater(r_sup, r_bed + 0.35)

            # Character-centric scroll-wheel zoom: NEVER teleports feet; pulls 1st <-> 3rd person & optical FOV zoom!
            cam.x, cam.z = -10.0, -16.0
            app.ocean.third_person = False
            app.cam_state.target_fov = 60.0
            sx0, sz0 = cam.x, cam.z
            # Scroll DOWN from 1st-person -> enters 3rd-person character orbit without moving character!
            ctrl.on_scroll(-1.0)
            self.assertTrue(app.ocean.third_person)
            self.assertAlmostEqual(cam.x, sx0, places=4)
            self.assertAlmostEqual(cam.z, sz0, places=4)
            d_near = app.cam_state.boom_distance
            ctrl.on_scroll(-1.0)
            self.assertGreater(app.cam_state.boom_distance, d_near)
            # Scroll UP repeatedly -> zooms smoothly back into 1st-person & optical eye FOV zoom!
            for _ in range(6):
                ctrl.on_scroll(1.0)
            self.assertFalse(app.ocean.third_person)
            self.assertLess(app.cam_state.target_fov, 58.0)
            self.assertAlmostEqual(cam.x, sx0, places=4)
            self.assertAlmostEqual(cam.z, sz0, places=4)
            app.cam_state.target_fov = 60.0

            # Focus-loss clear_inputs releases any stuck keys
            ctrl.on_key("w", True)
            ctrl.clear_inputs()
            self.assertEqual(len(ctrl.keys), 0)

            # Weapons, 3rd person toggle, showcase hotkeys F1..F10
            ctrl.on_key("2", True); ctrl.on_key("2", False)
            ctrl.on_mouse_button(1, True, 160, 90); ctrl.on_mouse_button(1, False, 160, 90)
            self.assertGreaterEqual(len(app.game.projectiles), 1)
            ctrl.on_key("v", True); ctrl.on_key("v", False)
            self.assertTrue(app.ocean.third_person)
            for fk in ("f1", "f2", "f3", "f4", "f5", "f6", "f7", "f9", "f10", "f10"):
                ctrl.on_key(fk, True); ctrl.on_key(fk, False)
                ctrl.step_frame()
            rgba = ren.render_rgba_array(app.ocean.camera, app.scene, game=app.game, dt=1 / 60)
            self.assertEqual(rgba.shape, (180, 320, 4))


if __name__ == "__main__":
    unittest.main()
