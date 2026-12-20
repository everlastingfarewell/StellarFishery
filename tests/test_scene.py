"""CPU-only checks for the scene, OBJ round trip, menu and the rasterizer."""
import math
import os
import tempfile
import unittest

import numpy as np

from stellar.app import App
from stellar.handheld import Camera
from stellar.menu import Menu, Page, Item
from stellar import coast, objio, overlay, raster
from stellar.scene import PRIMITIVES, Material, Scene


class SceneTests(unittest.TestCase):
    def test_primitives_have_closed_faces(self):
        for name, maker in PRIMITIVES.items():
            mesh = maker()
            self.assertGreater(len(mesh.faces), 0, name)
            self.assertEqual(mesh.positions.shape[1], 3, name)
            self.assertEqual(mesh.faces.shape[1], 3, name)
            self.assertEqual(mesh.uvs.shape, (len(mesh.positions), 2), name)
            self.assertTrue(np.isfinite(mesh.positions).all(), name)
            # Every triangle must be non-degenerate and wound outward CCW.
            v0 = mesh.positions[mesh.faces[:, 0]]
            v1 = mesh.positions[mesh.faces[:, 1]]
            v2 = mesh.positions[mesh.faces[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
            self.assertTrue((fn_len[:, 0] > 1e-8).all(), f"{name} degenerate triangle")
            avg_n = mesh.normals[mesh.faces].mean(axis=1)
            self.assertTrue(((fn / fn_len) * avg_n).sum(axis=1).min() > 0, f"{name} inverted winding")

    def test_custom_polygon_sides(self):
        for sides in (3, 5, 8, 12):
            p = PRIMITIVES["prism"](sides=sides)
            f = PRIMITIVES["frustum"](sides=sides)
            self.assertEqual(len(p.faces), sides * 4)
            self.assertEqual(len(f.faces), sides * 4)

    def test_default_scene_has_six_objects(self):
        scene = Scene().default_scene()
        self.assertEqual(len(scene.objects), 6)
        self.assertEqual({obj.primitive for obj in scene.objects},
                         {"cube", "sphere", "cylinder", "cone", "prism", "frustum"})
        low, high = scene.bounds()
        self.assertTrue((high > low).all())

    def test_transform_matrix(self):
        obj = Scene().default_scene().objects[0]
        before, _ = obj.world_positions()
        start = np.array(obj.transform.position, np.float32)
        obj.transform.position = start + np.array([1.0, 2.0, 3.0], np.float32)
        after, _ = obj.world_positions()
        np.testing.assert_allclose(after - before,
                                   np.tile([1.0, 2.0, 3.0], (len(before), 1)), atol=1e-6)
        obj.transform.scale = (2.0, 2.0, 2.0)
        scaled, _ = obj.world_positions()
        self.assertGreater(np.ptp(scaled[:, 0]), np.ptp(after[:, 0]))

    def test_material_textures_differ(self):
        uv = np.array([[0.1, 0.2], [0.6, 0.7], [0.9, 0.1]], np.float32)
        plain = Material(texture="plain").albedo(uv)
        checker = Material(texture="checker").albedo(uv)
        self.assertEqual(plain.shape, (3, 3))
        self.assertFalse(np.allclose(plain, checker))


class ObjTests(unittest.TestCase):
    def test_round_trip(self):
        scene = Scene().default_scene()
        scene.objects[0].material.metallic = 0.85
        scene.objects[0].material.roughness = 0.20
        scene.objects[0].material.texture = "checker"
        directory = tempfile.mkdtemp()
        path = os.path.join(directory, "scene.obj")
        obj, mtl = objio.export_scene(scene, path)
        self.assertTrue(os.path.isfile(obj) and os.path.isfile(mtl))
        loaded = objio.import_obj(obj)
        self.assertEqual(len(loaded), 6)
        self.assertEqual([len(mesh.faces) for _, mesh, _ in loaded],
                         [len(o.mesh.faces) for o in scene.objects])
        self.assertAlmostEqual(loaded[0][2].metallic, 0.85, places=2)
        self.assertAlmostEqual(loaded[0][2].roughness, 0.20, places=2)
        self.assertEqual(loaded[0][2].texture, "checker")

    def test_negative_indices_and_usemtl_before_group(self):
        directory = tempfile.mkdtemp()
        mtl_path = os.path.join(directory, "m.mtl")
        obj_path = os.path.join(directory, "neg.obj")
        with open(mtl_path, "w") as handle:
            handle.write("newmtl red\nKd 0.9 0.1 0.1\n")
        with open(obj_path, "w") as handle:
            handle.write("mtllib m.mtl\nusemtl red\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n")
        loaded = objio.import_obj(obj_path)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(len(loaded[0][1].faces), 1)
        self.assertAlmostEqual(loaded[0][2].color[0], 0.9, places=2)

    def test_load_into_scene(self):
        scene = Scene().default_scene()
        path = os.path.join(tempfile.mkdtemp(), "one.obj")
        small = Scene()
        small.add("cube", (0, 0.5, 0))
        objio.export_scene(small, path)
        before = len(scene.objects)
        count = objio.load_into(scene, path)
        self.assertEqual(count, 1)
        self.assertEqual(len(scene.objects), before + 1)


class MenuTests(unittest.TestCase):
    def make(self):
        calls = []
        pages = [Page("A", [Item("one", run=lambda: calls.append(1)),
                            Item("two", kind="param", step=1.0,
                                 run=lambda d: calls.append(d))]),
                 Page("B", [Item("three", run=lambda: calls.append(3))])]
        return Menu(pages), calls

    def test_open_move_and_confirm(self):
        menu, calls = self.make()
        self.assertTrue(menu.handle("a"))
        self.assertTrue(menu.open)
        menu.handle("down")
        self.assertEqual(menu.index, 1)
        menu.handle("a")
        self.assertTrue(menu.adjusting)
        menu.handle("up")
        self.assertEqual(calls, [1.0])
        menu.handle("x")
        self.assertFalse(menu.adjusting)
        menu.handle("x")
        self.assertFalse(menu.open)

    def test_page_switch_wraps(self):
        menu, _ = self.make()
        menu.handle("a")
        menu.handle("right")
        self.assertEqual(menu.page, 1)
        menu.handle("right")
        self.assertEqual(menu.page, 0)
        menu.handle("left")
        self.assertEqual(menu.page, 1)

    def test_visible_window_is_four_rows(self):
        menu = Menu([Page("A", [Item(str(i)) for i in range(7)])])
        menu.handle("a")
        self.assertEqual(len(menu.visible()), 4)
        for _ in range(6):
            menu.handle("down")
        self.assertEqual(menu.index, 6)
        self.assertEqual(len(menu.visible()), 4)
        self.assertEqual(menu.visible()[0][0], 3)
        menu.handle("down")
        self.assertEqual(menu.index, 0)

    def test_empty_scene_keypad_and_negative_numbers(self):
        app = App(256, 192, 0.8)
        app.menu.open = True
        app.menu.page = 2   # 编辑
        for idx in (2, 3, 5):
            app.menu.index = idx
            app.menu.handle("a")
            app.menu.handle("a")
            self.assertFalse(app.keypad.active)
        app.keypad.open("4.5", "光源 X", mode="number")
        app.keypad.pointer = [3, 2]  # '-' toggle
        app.keypad.confirm()
        self.assertEqual(app.keypad.text, "-4.5")
        app.keypad.confirm()
        self.assertEqual(app.keypad.text, "4.5")


class RasterTests(unittest.TestCase):
    def test_projection_matches_coast_at_all_pitches(self):
        for pitch in (0.0, -0.10, -0.25, 0.30, -0.8, 0.8):
            cam = Camera(x=0.0, z=-12.0, yaw=0.4, pitch=pitch, height=2.15)
            pt = np.array([[1.3, 0.45, -8.5]], np.float32)
            cx, cy, cd, _ = coast.project(cam, (192, 144))(1.3, 0.45, -8.5)
            er, ey, ef = raster.view_offsets(pt, cam, cam.yaw)
            rx, ry, rt = raster.project(er, ey, ef, cam.yaw, pitch, 192, 144)
            self.assertAlmostEqual(float(rx[0]), cx, places=3)
            self.assertAlmostEqual(float(ry[0]), cy, places=3)
            self.assertAlmostEqual(float(rt[0]), cd, places=3)

    def test_scene_draws_over_water(self):
        app = App(256, 192, 1.6)
        app.scene.default_scene()
        frame = np.asarray(app.frame(0.4))
        self.assertEqual(frame.shape, (192, 256, 3))
        self.assertGreater(frame.std(), 5)

    def test_metallic_roughness_and_per_pixel_checker(self):
        app = App(192, 144, 0.8)
        s1 = Scene()
        o1 = s1.add("sphere", (0, 0.5, -8.5))
        o1.material.metallic, o1.material.roughness = 0.0, 0.95
        s2 = Scene()
        o2 = s2.add("sphere", (0, 0.5, -8.5))
        o2.material.metallic, o2.material.roughness = 1.0, 0.08
        app.ocean.scene = s1
        f1 = np.asarray(app.ocean.frame(0.0)).astype(int)
        app.ocean.scene = s2
        f2 = np.asarray(app.ocean.frame(0.0)).astype(int)
        self.assertGreater(np.abs(f1 - f2).max(), 40)

        sc1 = Scene(); c1 = sc1.add("cube", (0, 0.6, -8.5), 1.4); c1.material.texture = "plain"
        sc2 = Scene(); c2 = sc2.add("cube", (0, 0.6, -8.5), 1.4); c2.material.texture = "checker"
        app.ocean.scene = sc1; fc1 = np.asarray(app.ocean.frame(0.0)).astype(int)
        app.ocean.scene = sc2; fc2 = np.asarray(app.ocean.frame(0.0)).astype(int)
        diff = fc2 - fc1
        self.assertLess(diff.min(), -15)
        self.assertGreater(diff.max(), 10)

    def test_underwater_sky_and_terrain_occlusion(self):
        # Underwater object renders
        app = App(192, 144, 0.8)
        app.scene.add("cube", (15.0, -1.5, -8.5), 1.5)
        app.ocean.camera = Camera(x=15.0, z=-12.0, height=-1.5)
        app.ocean.scene = app.scene
        uw_with = np.asarray(app.ocean.frame(0.0))
        app.ocean.scene = None
        uw_without = np.asarray(app.ocean.frame(0.0))
        self.assertGreater(np.abs(uw_with.astype(int) - uw_without.astype(int)).max(), 20)

        # Sky-only view renders elevated object
        app2 = App(192, 144, 0.8)
        app2.scene.add("cube", (0.0, 4.0, -8.5), 2.0)
        app2.ocean.camera = Camera(x=0.0, z=-12.0, pitch=0.8, height=0.8)
        app2.ocean.scene = app2.scene
        sky_with = np.asarray(app2.ocean.frame(0.0))
        app2.ocean.scene = None
        sky_without = np.asarray(app2.ocean.frame(0.0))
        self.assertGreater(np.abs(sky_with.astype(int) - sky_without.astype(int)).max(), 20)

        # Object buried behind inland beach is occluded by terrain depth
        app3 = App(192, 144, 0.8)
        app3.ocean.camera = Camera(x=0.0, z=0.0, yaw=-math.pi / 2, pitch=0.0, height=0.8)
        app3.scene.add("cube", (-30.0, 0.5, 0.0), 1.5)
        app3.ocean.scene = app3.scene
        occ_with = np.asarray(app3.ocean.frame(0.0))
        app3.ocean.scene = None
        occ_without = np.asarray(app3.ocean.frame(0.0))
        np.testing.assert_array_equal(occ_with, occ_without)

    def test_orbit_and_zoom_to_fit(self):
        app = App(192, 144, 0.8)
        app.scene.default_scene()
        app.zoom_to_fit(fit_all=True)
        h = app.ocean.camera.height
        app.ocean.update_view()
        self.assertAlmostEqual(app.ocean.camera.height, h, places=4)
        self.assertGreater(h, 1.0)
        target = app.selected().world_positions()[0].mean(axis=0)
        app.zoom_to_fit(fit_all=False)
        app.orbit(25)
        u, v, *_ = coast.project(app.ocean.camera, (192, 144))(*target)
        self.assertAlmostEqual(u, 96.0, delta=3.0)
        self.assertAlmostEqual(v, 72.0, delta=3.0)

    def test_menu_changes_the_frame(self):
        app = App(256, 192, 1.6)
        plain = np.asarray(app.frame(0.4))
        app.menu.open = True
        with_menu = np.asarray(app.frame(0.4))
        self.assertFalse(np.array_equal(plain, with_menu))

    def test_placement_toast_visible_when_menu_closed(self):
        app = App(512, 384, 0.8)
        app.add_primitive("cube")
        with_msg = np.asarray(overlay.draw(app.menu, 512, 384, app.hud_text(), force=True))
        app.menu.message = ""
        no_msg = np.asarray(overlay.draw(app.menu, 512, 384, app.hud_text(), force=True))
        self.assertGreater(np.abs(with_msg.astype(int) - no_msg.astype(int)).max(), 40)

    def test_screenshot_and_animation(self):
        app = App(256, 192, 1.6, app_dir=tempfile.mkdtemp())
        app.recorder.start()
        for i in range(3):
            app.recorder.capture(app.ocean.frame(i / 30), timestamp=i / 10.0)
        app.recorder.stop()
        image = app.frame(0.2)
        path = app.screenshot(image)
        self.assertTrue(path.exists() and path.stat().st_size > 0)
        app.recorder.save(app.app_dir / "record.webp")
        self.assertTrue((app.app_dir / "record.webp").exists())
        self.assertEqual(app.recorder.frame_duration_ms(), 100)


if __name__ == "__main__":
    unittest.main()
