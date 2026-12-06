"""CPU-only checks for the scene, OBJ round trip, menu and the rasterizer."""
import os
import tempfile
import unittest

import numpy as np

from stellar.app import App
from stellar.menu import Menu, Page, Item
from stellar import objio
from stellar.scene import PRIMITIVES, Scene


class SceneTests(unittest.TestCase):
    def test_primitives_have_closed_faces(self):
        for name, maker in PRIMITIVES.items():
            mesh = maker()
            self.assertGreater(len(mesh.faces), 0, name)
            self.assertEqual(mesh.positions.shape[1], 3, name)
            self.assertEqual(mesh.faces.shape[1], 3, name)
            self.assertEqual(mesh.uvs.shape, (len(mesh.positions), 2), name)
            self.assertTrue(np.isfinite(mesh.positions).all(), name)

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
        from stellar.scene import Material
        uv = np.array([[0.1, 0.2], [0.6, 0.7], [0.9, 0.1]], np.float32)
        plain = Material(texture="plain").albedo(uv)
        checker = Material(texture="checker").albedo(uv)
        self.assertEqual(plain.shape, (3, 3))
        self.assertFalse(np.allclose(plain, checker))


class ObjTests(unittest.TestCase):
    def test_round_trip(self):
        scene = Scene().default_scene()
        directory = tempfile.mkdtemp()
        path = os.path.join(directory, "scene.obj")
        obj, mtl = objio.export_scene(scene, path)
        self.assertTrue(os.path.isfile(obj) and os.path.isfile(mtl))
        loaded = objio.import_obj(obj)
        self.assertEqual(len(loaded), 6)
        self.assertEqual([len(mesh.faces) for _, mesh, _ in loaded],
                         [len(o.mesh.faces) for o in scene.objects])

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


class RasterTests(unittest.TestCase):
    def test_scene_draws_over_water(self):
        app = App(256, 192, 1.6)
        frame = np.asarray(app.frame(0.4))
        self.assertEqual(frame.shape, (192, 256, 3))
        self.assertGreater(frame.std(), 5)

    def test_menu_changes_the_frame(self):
        app = App(256, 192, 1.6)
        plain = np.asarray(app.frame(0.4))
        app.menu.open = True
        with_menu = np.asarray(app.frame(0.4))
        self.assertFalse(np.array_equal(plain, with_menu))

    def test_screenshot_and_animation(self):
        app = App(256, 192, 1.6, app_dir=tempfile.mkdtemp())
        app.recorder.start()
        for i in range(3):
            app.recorder.capture(app.ocean.frame(i / 30))
        app.recorder.stop()
        image = app.frame(0.2)
        path = app.screenshot(image)
        self.assertTrue(path.exists() and path.stat().st_size > 0)
        app.recorder.save(app.app_dir / "record.webp")
        self.assertTrue((app.app_dir / "record.webp").exists())


if __name__ == "__main__":
    unittest.main()
