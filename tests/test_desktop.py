"""Unit & GPU integration tests for Desktop High-Precision Renderer, Loop Subdivision & M4 Assets."""
import math
import unittest

import numpy as np

from stellar.app import App
from stellar.config import DT
from stellar.camera_collision import MeshVolume, constrain_eye, occluding_scenery, visible_index_ranges
from stellar.assets_hq import (
    _icosahedron_mesh,
    compute_creased_normals,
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
    DesktopHighPrecisionRenderer,
    build_adaptive_coast_mesh,
    coastal_height,
    jonswap_seeds_64,
    reversed_z_view_proj,
    tropical_shore_x,
)
from stellar.handheld import Camera
from stellar.desktop_coast import COAST_LIMIT, LAND_LIMIT, SEA_LIMIT, PIER_START, PIER_LENGTH, PIER_DECK, coastal_sites, lod_for_distance
from stellar.scene import cube, sphere
from stellar.subdiv import loop_subdivide


class TestLoopSubdivision(unittest.TestCase):
    def test_crease_normals_share_connected_smooth_fan(self):
        c, s = math.cos(math.radians(25)), math.sin(math.radians(25))
        positions = np.array(((0, 0, 0), (1, 0, 0), (0, 1, 0),
                              (-c, 0, s), (s * s, -c, s * c)), dtype=np.float32)
        faces = np.array(((0, 1, 2), (0, 2, 3), (0, 3, 4)))
        uvs = np.zeros((len(positions), 2), dtype=np.float32)
        smooth = compute_creased_normals(positions, faces, uvs, crease_deg=30)
        np.testing.assert_array_equal(smooth.normals[0], smooth.normals[3])
        np.testing.assert_array_equal(smooth.normals[3], smooth.normals[6])
        sharp = compute_creased_normals(positions, faces, uvs, crease_deg=15)
        self.assertLess(float(sharp.normals[0] @ sharp.normals[3]), 0.95)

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
    def test_extended_coast_layout_and_detail_are_independent(self):
        self.assertGreater(2 * COAST_LIMIT, 3 * (SEA_LIMIT - LAND_LIMIT))
        sites = coastal_sites(tropical_shore_x, coastal_height)
        self.assertEqual(sites, coastal_sites(tropical_shore_x, coastal_height))
        habitats = sites[-1]
        species = {site[0] for site in habitats}
        self.assertTrue({"tide_pool", "eelgrass", "lanternfish", "angler", "dragonfish"} <= species)
        self.assertGreater(max(site[3] for site in habitats) - min(site[3] for site in habitats), 680.0)
        self.assertEqual([lod_for_distance(2, dist) for dist in (10, 40, 90)], [2, 1, 0])
        for variant in range(4):
            self.assertGreater(len(hq_coral_mesh(variant, 2).faces), len(hq_coral_mesh(variant, 0).faces))
        baseline, extended = hq_pier_parts(), hq_pier_parts(extended=True)
        vertices_per_plank = len(cube().positions)
        old_span = float(np.ptp(baseline[0].mesh.positions[:56 * vertices_per_plank, 0]))
        new_span = float(np.ptp(extended[0].mesh.positions[:112 * vertices_per_plank, 0]))
        self.assertAlmostEqual(new_span, 2 * old_span, delta=.10)

    def test_third_person_occlusion_leaves_other_batch_pieces_visible(self):
        bounds = [((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)),
                  ((1.5, -0.5, -0.5), (2.5, 0.5, 0.5))]
        groups = np.array(((0, 6, 0), (6, 12, 1)))
        inverse = np.eye(4)
        inverse[0, 3] = -2
        volume = MeshVolume(cube(1.0))
        volumes = [((volume, None),), ((volume, inverse),)]
        mask = occluding_scenery((2, 0, 0), bounds, volumes)
        np.testing.assert_array_equal(mask, (False, True))
        self.assertEqual(visible_index_ranges(12, groups, mask), [(0, 6)])
        clear = occluding_scenery((1.49, 0, 0), bounds, volumes)
        self.assertEqual(visible_index_ranges(12, groups, clear), [(0, 12)])

    def test_camera_inside_closed_mesh_only(self):
        ball = MeshVolume(sphere())
        self.assertTrue(ball.contains(np.array((0.0, 0.0, 0.0))))
        self.assertFalse(ball.contains(np.array((0.45, 0.45, 0.45))))
        box = cube(1.0)
        self.assertFalse(MeshVolume(box, box.faces[2:]).contains(np.zeros(3)))
        self.assertFalse(MeshVolume(box).contains(np.array((0.5, 0, 0))))

    def test_third_person_hides_and_restores_wall_without_moving_eye(self):
        app = App(width=320, height=180)
        ren = DesktopHighPrecisionRenderer(320, 180)
        cam, state = app.ocean.camera, app.cam_state
        cam.x, cam.height, cam.z, cam.yaw = 8.0, 1.6, -12.0, 0.0
        state.initialized = True
        state.eye_x, state.eye_y, state.eye_z = 8.0, 1.6, -15.0

        def frame():
            return np.asarray(ren.render_to_pil(cam, app.scene, cam_state=state,
                                               third_person=True, dt=0.0), dtype=np.int16)

        clear = frame()
        wall = app.scene.add("cube", position=(8.0, 1.6, -13.6))
        wall.transform.scale = (0.8, 1.4, 0.04)
        wall.material.color = (0.9, 0.12, 0.06)
        visible = frame()
        wall.transform.position = (8.0, 1.6, -15.0)
        hidden = frame()
        wall.transform.position = (8.0, 1.6, -13.6)
        restored = frame()
        region = np.s_[57:115, 125:195]
        self.assertGreater(float(np.abs(visible[region] - clear[region]).mean()), 10.0)
        self.assertLess(float(np.abs(hidden[region] - clear[region]).mean()), 1.0)
        self.assertGreater(float(np.abs(restored[region] - clear[region]).mean()), 10.0)

        cam.x = 8.0
        ren.render_to_pil(cam, app.scene, cam_state=state, dt=0.0)
        self.assertGreater(float(ren._previous_eye[2]), -13.36)
        self.assertIn(wall, app.scene.objects)

    def test_camera_sweep_stops_at_thin_wall_and_terrain(self):
        wall = [((0, 0, -1), (0.04, 3, 1))]
        bottom = lambda x, z: np.zeros_like(x)
        eye = constrain_eye((-2, 1.6, 0), (2, 1.6, 0), wall, bottom, 0.25)
        self.assertAlmostEqual(float(eye[0]), -0.253)
        eye = constrain_eye((2, 1.6, 2), (2, 1.6, 0), wall, bottom, 0.25,
                            previous=(-2, 1.6, 0))
        self.assertLess(float(eye[0]), -0.25)
        eye = constrain_eye((0.02, 1.6, 0), (0.02, 1.6, 0), wall, bottom, 0.25)
        self.assertGreater(abs(float(eye[0]) - 0.02), 0.27)

        slope = lambda x, z: np.maximum(x, 0.0) * 0.2
        eye = constrain_eye((-1, 0.8, 0), (4, 0.8, 0), [], slope, 0.25)
        self.assertLess(float(eye[0]), 2.26)
        self.assertGreaterEqual(eye[1] - slope(eye[0], eye[2]), 0.35)

    def test_camera_glides_along_wall_and_resumes_smoothly_at_corner(self):
        wall = [((0, 0, -1), (0.04, 3, 1))]
        bottom = lambda x, z: np.zeros_like(x)
        previous = np.array((-0.253, 1.6, -0.65))
        for z in np.linspace(-0.60, 1.65, 46):
            desired = (-0.06, 1.6, z)
            eye = constrain_eye(desired, desired, wall, bottom, 0.25, previous, max_step=0.10)
            self.assertLessEqual(float(np.linalg.norm(eye - previous)), 0.10001)
            self.assertGreater(float(eye[2]), float(previous[2]))
            if eye[2] <= 1.25:
                self.assertLess(float(eye[0]), -0.25)
            previous = eye
        for _ in range(4):
            previous = constrain_eye((-0.06, 1.6, 1.65), (-0.06, 1.6, 1.65),
                                     wall, bottom, 0.25, previous, max_step=0.10)
        np.testing.assert_allclose(previous, (-0.06, 1.6, 1.65), atol=0.002)

    def test_camera_slides_along_sloping_terrain(self):
        slope = lambda x, z: 0.25 * np.maximum(0.0, np.minimum(x, 1.0 - x))
        previous = np.array((0.0, 0.351, 0.0))
        eye = constrain_eye((0.7, 0.43, 0.0), (0.7, 0.43, 0.0), [], slope, 0.25,
                            previous, max_step=0.15)
        self.assertGreater(float(eye[0]), 0.1)
        self.assertGreaterEqual(eye[1] - slope(eye[0], eye[2]), 0.35)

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

    def test_coastal_profiles_drain_toward_open_water(self):
        zs = np.linspace(-160.0, 160.0, 321, dtype=np.float32)
        shore = tropical_shore_x(zs)
        # Start offshore and walk inland at fixed alongshore coordinates.
        offsets = np.linspace(35.0, -40.0, 3001, dtype=np.float32)
        heights = coastal_height(shore[:, None] + offsets, zs[:, None])
        np.testing.assert_array_equal(coastal_height(shore, zs), 0.0)
        self.assertTrue(np.all(np.diff(heights, axis=1) >= 0.0))

        # At a range of water levels, flooded samples are connected to the sea.
        for level in np.linspace(-1.0, 1.0, 21):
            flooded = heights < level
            self.assertTrue(np.all(flooded[:, 0] & ~flooded[:, -1]))
            self.assertFalse(np.any(~flooded[:, :-1] & flooded[:, 1:]))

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
        img_noon = ren.render_to_pil(cam, app.scene, game=app.game, dt=0.04)
        # Two substeps must consume the pending impulse exactly once.
        wave = np.frombuffer(ren.queue.read_buffer(ren.wave_bufs[ren.wave_phase]), np.float32).reshape(-1, 4)
        self.assertLess(float(wave[:, 0].min()), -.005)
        self.assertAlmostEqual(float(wave[:, 0].sum() / wave[:, 1].sum()),
                               1.0 + math.exp(-.72 * DT), places=2)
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
        app.scene.light.sun_direction = (-.94, .29, .16)
        img_sunset = ren.render_to_pil(cam, app.scene, game=app.game, dt=0.03)
        self.assertGreater(float(np.asarray(img_sunset).std()), 12.0)

    def test_solar_handover_and_long_cast_waves(self):
        from pathlib import Path
        from stellar.desktop_app import _init_app_state
        from stellar.game import Ripple

        app = _init_app_state(320, 180, Path("."), equipment_enabled=True)
        cam, game = app.ocean.camera, app.game
        ren = DesktopHighPrecisionRenderer(320, 180)

        def render_at(hour):
            game.clock.elapsed = (hour-game.clock.start_hour) % 24 * 60
            return np.asarray(ren.render_to_pil(cam, app.scene, game=game, dt=0.), dtype=float)

        for hour in (6, 18):
            before, after = render_at(hour-.0003), render_at(hour+.0003)
            self.assertLess(np.abs(after-before).mean(), 1.5)
        self.assertGreater(render_at(12).mean(), render_at(0).mean()*2.)

        cam.x = 16.
        f = game.fishing
        f.state = "waiting"
        f.bob_x, f.bob_z = cam.x+11.5, cam.z
        f.cast_target = (f.bob_x, game.sea_level, f.bob_z)
        game.ripples.append(Ripple(f.bob_x, f.bob_z, ren.sim_time))
        ren.render_to_pil(cam, app.scene, game=game, dt=2*DT)
        wave = np.frombuffer(ren.queue.read_buffer(ren.wave_bufs[ren.wave_phase]), np.float32)
        self.assertLess(float(wave.reshape(-1, 4)[:, 0].min()), -.005)

    def test_underwater_window_refracts_scene_color(self):
        width, height = 320, 180
        app = App(width=width, height=height)
        renderer = DesktopHighPrecisionRenderer(width, height)
        cam = app.ocean.camera
        cam.x, cam.z, cam.height, cam.yaw, cam.pitch = 8.0, -12.0, -0.6, 0.0, 0.68
        before = np.asarray(renderer.render_to_pil(cam, app.scene, dt=0.0), dtype=np.int16)

        marker = app.scene.add("cube", position=(8.0, 0.8, -9.0), scale=0.85)
        marker.material.color = (1.0, 0.01, 0.75)
        after = np.asarray(renderer.render_to_pil(cam, app.scene, dt=0.0), dtype=np.int16)

        # Restrict the check to pixels above the cube's direct projection.
        vp, *_ = reversed_z_view_proj(cam, width, height)
        positions, _ = marker.world_positions()
        clip = np.column_stack((positions, np.ones(len(positions)))) @ vp.T
        top = int(np.min((0.5 - 0.5 * clip[:, 1] / clip[:, 3]) * height))

        def marker_pixels(image):
            red, green, blue = image[:top - 4, 100:220].transpose(2, 0, 1)
            return np.count_nonzero((red > green + 25) & (blue > green + 15))

        self.assertGreater(marker_pixels(after) - marker_pixels(before), 25)

    def test_desktop_controller_menus_qte_and_hotkeys(self):
        from pathlib import Path
        import tempfile
        from stellar.desktop_app import _DesktopController, _init_app_state

        with tempfile.TemporaryDirectory() as tmp:
            app = _init_app_state(320, 180, Path(tmp), equipment_enabled=True)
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
            ctrl.on_key("1", True, ctrl_held=True); ctrl.on_key("1", False)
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

            # Esc cancels the fishing action first, then opens the control guide.
            self.assertFalse(ctrl.help_open)
            ctrl.on_key("escape", True)
            ctrl.on_key("escape", True)
            self.assertTrue(ctrl.help_open)
            ctrl.on_key("escape", False)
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
            cam.x, cam.z, cam.yaw, cam.pitch = 17.0, -24.0, math.pi / 2, -0.78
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
            sx, _, sz = app.game.cabin_scale
            rail_z = cz_c + 1.35 * sz
            rx_r, _, _, _, _ = app.game.resolve_move_3d(cx_c + 2.7 * sx, gy_c + 1.77, rail_z,
                                                       cx_c + 3.5 * sx, gy_c + 1.77, rail_z)
            self.assertLess(rx_r, cx_c + 3.2 * sx)
            # The original span and the extension both support walking.
            for x in (8.2, PIER_START + PIER_LENGTH - 0.8):
                _, _, _, p_grd, p_sup = app.game.resolve_move_3d(x, PIER_DECK + 1.70, app.game.pier_z,
                                                                 x, PIER_DECK + 1.35, app.game.pier_z)
                self.assertTrue(p_grd)
                self.assertAlmostEqual(p_sup, PIER_DECK, places=2)
            _, py_ceil, _, _, _ = app.game.resolve_move_3d(17.0, 1.05, app.game.pier_z, 17.0, 1.65,
                                                           app.game.pier_z, swimming=True)
            self.assertLessEqual(py_ceil, PIER_DECK - .24)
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

            # Weapons, 3rd person toggle, numeric showcase hotkeys
            ctrl.on_key("2", True, ctrl_held=True); ctrl.on_key("2", False)
            ctrl.on_mouse_button(1, True, 160, 90); ctrl.on_mouse_button(1, False, 160, 90)
            self.assertGreaterEqual(len(app.game.projectiles), 1)
            ctrl.on_key("v", True); ctrl.on_key("v", False)
            self.assertTrue(app.ocean.third_person)
            for fk in ("1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "0"):
                ctrl.on_key(fk, True); ctrl.on_key(fk, False)
                ctrl.step_frame()
            rgba = ren.render_rgba_array(app.ocean.camera, app.scene, game=app.game, dt=1 / 60)
            self.assertEqual(rgba.shape, (180, 320, 4))


if __name__ == "__main__":
    unittest.main()
