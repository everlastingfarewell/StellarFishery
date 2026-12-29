"""Unit tests for NURBS surfaces, 3D collision, How to Fish gameplay & WebRTC pad."""
import math
import unittest

import numpy as np

from stellar.app import App
from stellar.game import FisheryGame
from stellar.handheld import Camera, bottom_height
from stellar.nurbs import NurbsSurface, nurbs_mesh
from stellar.scene import Scene
from stellar.stream_host import RemotePad


class NurbsTests(unittest.TestCase):
    def test_all_nurbs_presets_tessellate_cleanly(self):
        for preset in ("sail", "shell", "hull", "reef"):
            mesh, surf = nurbs_mesh(preset)
            self.assertGreater(len(mesh.faces), 100)
            self.assertTrue(np.isfinite(mesh.positions).all())
            self.assertTrue(np.isfinite(mesh.normals).all())
            v0 = mesh.positions[mesh.faces[:, 0]]
            v1 = mesh.positions[mesh.faces[:, 1]]
            v2 = mesh.positions[mesh.faces[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
            avg_n = mesh.normals[mesh.faces].mean(axis=1)
            self.assertTrue(((fn / np.maximum(fn_len, 1e-8)) * avg_n).sum(axis=1).min() >= -1e-4)

    def test_nurbs_control_point_height_and_weight_change_mesh(self):
        surf = NurbsSurface.from_preset("sail")
        m0 = surf.tessellate()
        surf.adjust_cp_height(0.8)
        m1 = surf.tessellate()
        self.assertFalse(np.allclose(m0.positions, m1.positions))
        surf.adjust_cp_weight(2.0)
        m2 = surf.tessellate()
        self.assertFalse(np.allclose(m1.positions, m2.positions))


class GameAndCollisionTests(unittest.TestCase):
    def test_3d_object_and_cabin_door_collision(self):
        game = FisheryGame(bottom_height)
        scene = Scene()
        scene.add("cube", (0.0, 0.5, -9.0), 1.6)
        # Moving straight into the cube must be blocked
        nx, nz = game.resolve_collision(0.0, -11.0, 0.0, -9.0, 0.8, scene=scene)
        self.assertEqual((nx, nz), (0.0, -11.0))
        # Disabling collision allows passing through
        game.collision_enabled = False
        nx2, nz2 = game.resolve_collision(0.0, -11.0, 0.0, -9.0, 0.8, scene=scene)
        self.assertEqual((nx2, nz2), (0.0, -9.0))
        # Cabin door blocks when closed, allows passing when open
        game.collision_enabled = True
        cx, cz = game.cabin_pos
        cy = float(bottom_height(cx, cz)) + 1.2
        game.door_open = False
        bx, _ = game.resolve_collision(cx + 3.0, cz, cx + 2.0, cz, cy)
        self.assertAlmostEqual(bx, cx + 3.0)
        game.door_open = True
        ox, _ = game.resolve_collision(cx + 3.0, cz, cx + 2.0, cz, cy)
        self.assertAlmostEqual(ox, cx + 2.0)

    def test_how_to_fish_hunt_cook_deliver_and_upgrade_loop(self):
        game = FisheryGame(bottom_height)
        # Position a fish right in front of the camera aim ray
        cam = Camera(x=5.0, z=-12.0, yaw=0.0, pitch=0.0, height=-1.2)
        target = game.fish[0]
        target.species = "silverside"
        target.alive = True
        # Aim ray center is rd = +0.1968 -> dy = -0.1968 * dist
        dist = 3.0
        target.anchor_x, target.anchor_z = cam.x, cam.z + dist
        target.radius_x, target.radius_z = 0.0, 0.0
        target.depth_y = cam.height - 0.1968 * dist
        target.x, target.y, target.z = cam.x, cam.height - 0.1968 * dist, cam.z + dist

        before_ammo = game.ammo
        self.assertTrue(game.fire(cam, 1.0))
        self.assertEqual(game.ammo, before_ammo - 1)
        # Step projectiles to hit the fish
        for i in range(15):
            target.x, target.y, target.z = cam.x, cam.height - 0.1968 * dist, cam.z + dist
            game.step(0.03, 1.0 + i * 0.03, 1.0 + i * 0.03)
        self.assertGreaterEqual(game.raw_fish["silverside"], 1)

        # Give 2 silversides -> cook grilled_silver -> sell at the recipe price.
        game.raw_fish["silverside"] = 2
        cooked = game.cook_recipe("grilled_silver", 2.0)
        self.assertEqual(cooked, "烤银汉鱼")
        self.assertEqual(game.cooked["grilled_silver"], 1)
        coins_before = game.coins
        self.assertTrue(game.deliver_or_sell(2.5))
        self.assertEqual(game.coins, coins_before + 45)
        self.assertEqual(game.cooked["grilled_silver"], 0)

        # Unlock Scattergun once we have >= 80 coins
        self.assertTrue(game.unlock_weapon("scatter", 3.0))
        self.assertIn("scatter", game.unlocked)
        self.assertEqual(game.weapon, "scatter")

    def test_auto_swim_scares_fish_and_character_animates(self):
        from stellar.character import SmoothCameraState, build_character_parts
        game = FisheryGame(bottom_height)
        cs = SmoothCameraState()
        # Walk onshore -> locomotion == "walk"
        cam_land = Camera(x=-10.0, z=-10.0, height=3.0, max_height=4.0)
        cs.update(cam_land, third_person=True, dt=0.2, bottom_fn=bottom_height, move_dx=0.0, move_dz=0.8)
        self.assertEqual(cs.locomotion, "walk")
        self.assertGreater(cs.boom_blend, 0.5)
        self.assertGreater(len(build_character_parts(cam_land, cs, 1.0)), 10)

        # Enter deep water -> automatic swim & swimmer turns smoothly toward swim direction!
        cam_sea = Camera(x=6.0, z=-10.0, yaw=0.0, height=0.8)
        for _ in range(10):
            cs.update(cam_sea, third_person=True, dt=0.05, bottom_fn=bottom_height, move_dx=0.4, move_dz=0.0)
        self.assertEqual(cs.locomotion, "swim")
        self.assertGreater(cs.facing_yaw, 1.2)  # turned right toward +X (~pi/2)

        # Place a fish within 3m of swimmer -> swimming scares it!
        f = game.fish[0]
        f.anchor_x, f.anchor_z = 8.0, -10.0
        f.radius_x, f.radius_z = 0.0, 0.0
        f.x, f.z = 8.0, -10.0
        f.flee_timer = 0.0
        game.step(0.05, 1.0, 1.0, player_cam=cam_sea, cam_state=cs)
        self.assertGreater(f.flee_timer, 1.5)

    def test_fishing_rod_cast_dual_stick_qte_and_leaping_catch(self):
        game = FisheryGame(bottom_height)
        cam = Camera(x=-1.0, z=-12.0, yaw=math.pi / 2, pitch=0.0, height=1.2, max_height=2.0)
        self.assertTrue(game.cast_rod(cam, sim_time=0.0, now=0.0))
        self.assertEqual(game.fishing.state, "casting")
        # Advance through casting + waiting until fish bites -> qte
        t = 0.0
        for _ in range(120):
            t += 0.04
            game.step(0.04, t, t)
            if game.fishing.state == "qte":
                break
        self.assertEqual(game.fishing.state, "qte")
        # Push both sticks forward -> tension decreases; pull back -> tension increases
        game.fishing.fish_thrashing = False
        t_start = game.fishing.tension
        game.update_fishing_qte([0, -32767, 0, -32767], 0.1, t, cam, t)
        self.assertLess(game.fishing.tension, t_start)
        t_low = game.fishing.tension
        game.update_fishing_qte([0, 32767, 0, 32767], 0.1, t, cam, t)
        self.assertGreater(game.fishing.tension, t_low)

        # Keep tension inside green zone until progress hits 100% -> leaping fish!
        for i in range(120):
            if game.fishing.state != "qte":
                break
            stick_y = -28000 if game.fishing.tension > 0.60 else 28000
            game.update_fishing_qte([0, stick_y, 0, stick_y], 0.05, t + i * 0.05, cam, t + i * 0.05)
        self.assertEqual(game.fishing.state, "leaping")
        self.assertEqual(game.weapon, "harpoon")

    def test_forest_rocks_and_corals_populated(self):
        game = FisheryGame(bottom_height)
        self.assertGreater(len(game.forest), 20)
        self.assertGreater(len(game.rocks), 5)
        self.assertGreater(len(game.corals), 15)

    def test_app_has_eight_pages_and_nurbs_menu_flow(self):
        app = App(256, 192, 0.8)
        self.assertEqual(len(app.menu.pages), 8)
        self.assertEqual(app.menu.pages[-1].title, "渔场")
        app.add_nurbs("shell")
        self.assertIsNotNone(app.placing)
        self.assertEqual(app.placing.primitive, "nurbs")
        app.placement_confirm()
        before = app.selected().mesh.positions.copy()
        app.adjust_nurbs_height(0.6)
        self.assertFalse(np.allclose(before, app.selected().mesh.positions))


class RemotePadTests(unittest.TestCase):
    def test_remote_pad_decodes_brick_and_browser_packets(self):
        pad = RemotePad()
        pad.feed({"t": "map", "ax": [0, 1, 2, 5, 16, 17], "bt": [304, 305, 307, 308, 310, 311]})
        evs = pad.feed({"t": "ev", "k": 1, "n": 1, "v": 1})
        self.assertEqual(evs, [("press", "a", 1)])
        pad.feed({"t": "ev", "k": 2, "n": 0, "v": 20000})
        self.assertEqual(pad.camera_axes()[0], 20000)
        # Browser key press maps cleanly
        kevs = pad.feed({"t": "key", "down": True, "code": "KeyF"})
        self.assertEqual(kevs, [("press", "b", 1)])


if __name__ == "__main__":
    unittest.main()
