"""Handheld application: water + scene + menu + recording.

The assignment asks for seven things (modelling, storage, editing, transforms,
lighting, roaming, recording). Each one is a menu page; the menu only shows
four rows at a time and is driven by the D-pad and A/X, exactly like the rest of
the handheld UI.
"""
import math
import os
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import objio, overlay
from .character import SmoothCameraState
from .game import RECIPES, SPECIES_INFO, WEAPONS, FisheryGame
from .handheld import Ocean, bottom_height
from .keyboard import Browser, Choice, Keyboard
from .menu import Item, Menu, Page
from .nurbs import NURBS_PRESETS, nurbs_mesh
from .scene import Scene, SceneObject, Transform

APP_DIR = Path(os.environ.get("STELLAR_APP_DIR", "/mnt/UDISK/Apps/StellarFishery"))
OBJECT_DIR = APP_DIR / "shots"

CENTER_PITCH_OFFSET = math.atan(0.24 * 0.82)   # puts target at screen y = 0.50 * H

COLOUR_PRESETS = [
    ("象牙白", (0.80, 0.78, 0.72)),
    ("珊瑚红", (0.85, 0.32, 0.26)),
    ("海蓝", (0.28, 0.55, 0.82)),
    ("翠绿", (0.32, 0.72, 0.45)),
    ("琥珀金", (0.88, 0.72, 0.24)),
    ("紫罗兰", (0.62, 0.44, 0.78)),
    ("银灰", (0.76, 0.79, 0.82)),
    ("炭黑", (0.20, 0.22, 0.25)),
]

LIGHT_COLOUR_PRESETS = [
    ("暖白光", (1.0, 0.92, 0.80)),
    ("夕阳橙", (1.0, 0.68, 0.42)),
    ("月光蓝", (0.65, 0.82, 1.0)),
    ("纯白光", (1.0, 1.0, 1.0)),
    ("翡翠绿", (0.55, 0.95, 0.75)),
]

SUN_PRESETS = [
    ("上午", (0.38, 0.82, -0.42)),
    ("夕阳", (0.90, 0.35, -0.25)),
    ("逆光", (-0.50, 0.55, 0.65)),
    ("正午", (0.10, 0.95, -0.20)),
]

SIDES_OPTIONS = [
    ("三棱 (3)", 3),
    ("四棱 (4)", 4),
    ("五棱 (5)", 5),
    ("六棱 (6)", 6),
    ("八棱 (8)", 8),
    ("十二棱 (12)", 12),
]


class Recorder:
    """Bounded frame recorder with playback and animated-WebP export."""

    def __init__(self, limit=240):
        self.limit = limit
        self.frames = []
        self.timestamps = []
        self.recording = False
        self.playing = False
        self.position = 0

    def start(self):
        self.frames = []
        self.timestamps = []
        self.recording = True
        self.playing = False

    def stop(self):
        self.recording = False

    def capture(self, image, timestamp=None):
        if self.recording and len(self.frames) < self.limit:
            self.frames.append(image.copy())
            self.timestamps.append(time.monotonic() if timestamp is None else float(timestamp))

    def play(self):
        if self.frames:
            self.playing = True
            self.position = 0
            return True
        return False

    def next_frame(self, fallback):
        if not (self.playing and self.frames):
            return fallback
        frame = self.frames[self.position % len(self.frames)]
        self.position += 1
        return frame

    def frame_duration_ms(self):
        if len(self.timestamps) >= 2:
            span = self.timestamps[-1] - self.timestamps[0]
            if span > 1e-3:
                avg_ms = int(round(span / (len(self.timestamps) - 1) * 1000))
                return max(33, min(500, avg_ms))
        return 100

    def save(self, path):
        if not self.frames:
            raise ValueError("nothing recorded")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        duration = self.frame_duration_ms()
        self.frames[0].save(path, save_all=True, append_images=self.frames[1:],
                            duration=duration, loop=0, lossless=True)
        return path


def _next_shot_index(directory):
    """Resume shot numbering past any existing shot-NNN.png files."""
    highest = -1
    if directory.is_dir():
        for entry in directory.iterdir():
            match = re.fullmatch(r"shot-(\d+)\.png", entry.name)
            if match:
                highest = max(highest, int(match.group(1)))
    return highest + 1


class App:
    def __init__(self, width=1024, height=768, initial_height=1.6, app_dir=None, *, game=None):
        self.display_size = (width, height)
        self.app_dir = Path(app_dir) if app_dir else APP_DIR
        self.ocean = Ocean.for_display(width, height)
        self.ocean.camera.height = initial_height
        # Lower-resolution moving renderer shares camera, trail and scene.
        self.moving_ocean = Ocean(128, round(128 * height / width))
        self.moving_ocean.camera = self.ocean.camera
        self.moving_ocean.trail = self.ocean.trail
        # Start empty: the six sample primitives are one menu action away.
        self.scene = Scene()
        self.ocean.scene = self.scene
        self.moving_ocean.scene = self.scene
        self.game = game if game is not None else FisheryGame(bottom_height)
        self.cam_state = SmoothCameraState()
        self.gpu_renderer = None        # optional GpuWorldRenderer for WebRTC Route B
        self._prev_cam_xz = (self.ocean.camera.x, self.ocean.camera.z)
        self.recorder = Recorder()
        self.keyboard = Keyboard()
        self.keypad = Keyboard()
        self.choice = Choice()
        self.browser = Browser(self.app_dir)
        self.export_dir = Path(self.app_dir)
        self.menu = build_menu(self)
        self.fps = 0.0
        self.shot_index = _next_shot_index(self.app_dir)
        self.obj_index = 0
        self.placing = None
        self.clean_frame = None
        self.last_message = ""
        self._now = 0.0

    def has_overlay(self):
        return (self.menu.open or self.keyboard.active or self.keypad.active
                or self.choice.active or self.browser.active)

    def note(self, message, pinned=False):
        self.menu.note(message, 0.0 if pinned else (self._now or time.monotonic()))

    # -- selection helpers -----------------------------------------------
    def selected(self):
        return self.scene.current()

    def selected_label(self):
        obj = self.selected()
        if obj is None:
            return "无"
        return f"{obj.name} ({self.scene.selected + 1}/{len(self.scene.objects)})"

    def select_next(self, delta=1):
        obj = self.scene.select_next(delta)
        if obj is None:
            self.note("场景为空，请先建模")
        else:
            self.note(f"已选中 {self.selected_label()}")

    def delete_selected(self):
        obj = self.scene.remove_current()
        if obj is None:
            self.note("场景为空")
        else:
            self.note(f"已删除 {obj.name}")

    # -- material & lighting helpers -------------------------------------
    def palette_next(self):
        obj = self.selected()
        if obj is None:
            return
        palette = [c for _, c in COLOUR_PRESETS]
        current = tuple(round(v, 2) for v in obj.material.color)
        index = palette.index(current) if current in palette else -1
        obj.material.color = palette[(index + 1) % len(palette)]

    def texture_next(self):
        obj = self.selected()
        if obj is None:
            self.note("场景为空，请先建模")
            return
        styles = ["plain", "checker", "stripes", "grain"]
        cur = obj.material.texture
        obj.material.texture = styles[(styles.index(cur) + 1) % len(styles)] if cur in styles else "plain"

    def edit_light_colour(self):
        def apply(value):
            self.scene.light.color = value
        self.choice.open("光源颜色", LIGHT_COLOUR_PRESETS, apply)

    def light_color_next(self):
        colors = [c for _, c in LIGHT_COLOUR_PRESETS]
        light = self.scene.light
        current = tuple(round(v, 2) for v in light.color)
        index = colors.index(current) if current in colors else -1
        light.color = colors[(index + 1) % len(colors)]

    def sun_label(self):
        current = tuple(round(v, 2) for v in self.scene.light.sun_direction)
        for name, direction in SUN_PRESETS:
            if tuple(round(v, 2) for v in direction) == current:
                return name
        d = self.scene.light.sun_direction
        return f"{d[0]:.1f},{d[1]:.1f},{d[2]:.1f}"

    def sun_next(self):
        directions = [d for _, d in SUN_PRESETS]
        light = self.scene.light
        current = tuple(round(v, 2) for v in light.sun_direction)
        index = directions.index(current) if current in directions else -1
        light.sun_direction = directions[(index + 1) % len(directions)]

    def toggle_shadows(self):
        self.scene.light.shadows = not self.scene.light.shadows
        self.note("实时阴影: 开" if self.scene.light.shadows else "实时阴影: 关")

    # -- modelling & placement -------------------------------------------
    PRIMITIVE_LABELS = {
        "立方体": "cube",
        "球体": "sphere",
        "圆柱": "cylinder",
        "圆锥": "cone",
        "棱柱": "prism",
        "多面棱柱": "prism",
        "棱台": "frustum",
        "多面棱台": "frustum",
    }

    def add_primitive(self, name, **kwargs):
        prim = self.PRIMITIVE_LABELS.get(name, name)
        camera = self.ocean.camera
        fx, fz = math.sin(camera.yaw), math.cos(camera.yaw)
        sx = float(camera.x + fx * 3.5)
        sz = float(camera.z + fz * 3.5)
        ground = float(bottom_height(sx, sz))
        if camera.height < 0:
            sy = max(ground + 0.5, camera.height - 0.3)
        else:
            sy = max(0.5, ground + 0.5)
        obj = self.scene.add(prim, (sx, sy, sz), 1.0, **kwargs)
        self.placing = obj
        # Place in first person: in third person the avatar can hide the object.
        self._placing_third = self.ocean.third_person
        self.ocean.third_person = False
        self.moving_ocean.third_person = False
        self.menu.open = False
        self.note("左摇杆：左右/上下   右摇杆：旋转/前后   A 确认   X 取消", pinned=True)

    def choose_polygon_primitive(self, prim_key, title):
        def pick(sides):
            self.add_primitive(prim_key, sides=sides)
        self.choice.open(title, SIDES_OPTIONS, pick)

    # -- NURBS surface modelling (高级项 1) ------------------------------
    def add_nurbs(self, preset="sail"):
        camera = self.ocean.camera
        fx, fz = math.sin(camera.yaw), math.cos(camera.yaw)
        sx = float(camera.x + fx * 3.8)
        sz = float(camera.z + fz * 3.8)
        ground = float(bottom_height(sx, sz))
        sy = max(ground + 0.5, camera.height - 0.3) if camera.height < 0 else max(0.7, ground + 0.7)
        mesh, surf = nurbs_mesh(preset)
        obj = SceneObject(
            name=f"nurbs_{preset}{self.scene._next_name}",
            mesh=mesh,
            transform=Transform((sx, sy, sz), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
            primitive="nurbs",
            nurbs=surf,
        )
        obj.material.color = (0.90, 0.64, 0.52)
        obj.material.roughness = 0.28
        obj.material.metallic = 0.20
        self.scene._next_name += 1
        self.scene.objects.append(obj)
        self.scene.selected = len(self.scene.objects) - 1
        self.placing = obj
        self._placing_third = self.ocean.third_person
        self.ocean.third_person = False
        self.moving_ocean.third_person = False
        self.menu.open = False
        self.note("左摇杆：左右/上下   右摇杆：旋转/前后   A 确认   X 取消", pinned=True)

    def choose_nurbs_preset(self):
        self.choice.open("选择 NURBS 曲面", NURBS_PRESETS, lambda p: self.add_nurbs(p))

    def _selected_nurbs(self):
        obj = self.selected()
        if obj is None or obj.nurbs is None:
            return None, None
        return obj, obj.nurbs

    def cycle_nurbs_cp(self):
        obj, surf = self._selected_nurbs()
        if surf is None:
            self.note("请先选中一个 NURBS 曲面")
            return
        cp = surf.cycle_cp(1)
        self.note(f"控制点 CP{cp}")

    def adjust_nurbs_height(self, delta):
        obj, surf = self._selected_nurbs()
        if surf is None:
            self.note("请先选中一个 NURBS 曲面")
            return
        surf.adjust_cp_height(delta)
        obj.mesh = surf.tessellate()

    def adjust_nurbs_weight(self, delta):
        obj, surf = self._selected_nurbs()
        if surf is None:
            self.note("请先选中一个 NURBS 曲面")
            return
        surf.adjust_cp_weight(delta)
        obj.mesh = surf.tessellate()

    # -- Collision & How to Fish gameplay helpers ------------------------
    def move_camera_with_collision(self, axes, dt, vertical=0):
        cam = self.ocean.camera
        old_x, old_z = cam.x, cam.z
        cam.move(axes, dt, vertical, self.ocean.third_person)
        if self.game.collision_enabled and (cam.x != old_x or cam.z != old_z):
            nx, nz = self.game.resolve_collision(
                old_x, old_z, cam.x, cam.z, cam.height, scene=self.scene
            )
            cam.x, cam.z = nx, nz
            cam.constrain()

    def toggle_collision(self):
        self.game.collision_enabled = not self.game.collision_enabled
        self.note("3D 碰撞检测: 开" if self.game.collision_enabled else "3D 碰撞检测: 关")

    def goto_camp(self):
        cam = self.ocean.camera
        cam.x, cam.z = -1.8, -15.5
        cam.yaw, cam.pitch, cam.look_offset = -0.50, -0.02, 0.0
        cam.max_height = 2.0
        cam.height = 1.8
        cam.constrain()
        self.note("已传送至海岸渔场营地")

    def goto_reef(self):
        cam = self.ocean.camera
        cam.x, cam.z = 7.5, -13.0
        cam.yaw, cam.pitch, cam.look_offset = 0.25, -0.04, 0.0
        cam.max_height = 0.8
        cam.height = -1.6
        cam.constrain()
        self.note("已潜入水下鱼群区")

    def primary_action(self, sim_time=0.0):
        if self.game.enabled:
            self.game.primary_action(self.ocean.camera, sim_time, self._now or time.monotonic())

    def fire_weapon(self):
        if self.game.enabled:
            self.game.fire(self.ocean.camera, self._now or time.monotonic())

    def interact_or_switch(self):
        now = self._now or time.monotonic()
        if self.game.fishing.state == "qte":
            self.game.cancel_fishing(now)
            return
        if self.game.equipment_enabled and not self.game.interact_nearby(self.ocean.camera, now):
            self.game.toggle_rod_gun(now)

    def cycle_equipment(self, delta=1):
        self.game.cycle_weapon(self._now or time.monotonic(), delta=delta)

    def adjust_zoom(self, delta):
        """Character-centric smooth zoom: 3rd-person orbit (8.5m..1.5m) <-> 1st-person (60..28 deg FOV).

        Never teleports the character's feet; scrolling down pulls back into 3rd-person around the
        character, and scrolling up zooms smoothly into 1st-person and then optical eye-zoom.
        """
        cs = self.cam_state
        if delta > 0:
            # Zoom IN (scroll up)
            if self.ocean.third_person:
                new_d = cs.boom_distance - delta * 0.75
                if new_d < 1.45:
                    self.ocean.third_person = False
                    self.moving_ocean.third_person = False
                    cs.boom_distance = 1.9
                    cs.target_fov = 60.0
                    self.note("第一人称视角 (继续前滚可拉近焦距)")
                else:
                    cs.boom_distance = float(np.clip(new_d, 1.45, 8.5))
                    self.note(f"人物视距: {cs.boom_distance:.1f}m")
            else:
                cs.target_fov = float(np.clip(cs.target_fov - delta * 6.5, 28.0, 60.0))
                self.note(f"第一人称变焦: {60.0 / cs.target_fov:.1f}x")
        elif delta < 0:
            # Zoom OUT (scroll down)
            if not self.ocean.third_person:
                if cs.target_fov < 59.5:
                    cs.target_fov = float(np.clip(cs.target_fov - delta * 6.5, 28.0, 60.0))
                    if cs.target_fov >= 59.5:
                        cs.target_fov = 60.0
                        self.note("第一人称标准视角 (继续后滚切第三人称)")
                    else:
                        self.note(f"第一人称变焦: {60.0 / cs.target_fov:.1f}x")
                else:
                    self.ocean.third_person = True
                    self.moving_ocean.third_person = True
                    cs.boom_distance = 2.2
                    cs._cur_boom_dist = 1.8
                    self.note("第三人称人物视角 (2.2m)")
            else:
                cs.boom_distance = float(np.clip(cs.boom_distance - delta * 0.75, 1.45, 8.5))
                self.note(f"人物视距: {cs.boom_distance:.1f}m")

    def choose_recipe_cook(self):
        options = [
            (f"{r['name']} ({r['value']}金)", r["id"])
            for r in RECIPES
        ]
        self.choice.open("选择加工料理", options, lambda rid: self.game.cook_recipe(rid, self._now or time.monotonic()))

    def game_hud_text(self):
        if not self.game.enabled or not self.game.equipment_enabled:
            return ""
        wname = WEAPONS[self.game.weapon]["name"]
        loc_map = {"walk": "步行", "swim": "游泳", "dive": "潜水"}
        loc = loc_map.get(self.cam_state.locomotion, "步行")
        raw_cnt = sum(self.game.raw_fish.values())
        cook_cnt = sum(self.game.cooked.values())
        line1 = f"[{loc}] {wname} 弹:{self.game.ammo}  金:{self.game.coins}  鱼:{raw_cnt}  菜:{cook_cnt}"
        return line1

    def placement_step(self, axes, seconds):
        """Move and turn the object being placed in camera-relative directions."""
        obj = self.placing
        if obj is None:
            return
        seconds = min(max(seconds, 0.0), 0.1)
        values = np.clip(np.asarray(axes, dtype=float) / 32767.0, -1, 1)
        values = np.sign(values) * np.maximum(np.abs(values) - 0.12, 0) / 0.88
        left_x, left_y, right_x, right_y = values
        yaw = self.ocean.camera.yaw
        cy, sy = math.cos(yaw), math.sin(yaw)
        move_r = left_x * 4.0 * seconds
        move_f = -right_y * 4.0 * seconds
        move_y = -left_y * 3.0 * seconds
        x, y, z = obj.transform.position
        nx = float(np.clip(x + move_r * cy + move_f * sy, -80.0, 80.0))
        nz = float(np.clip(z - move_r * sy + move_f * cy, -80.0, 80.0))
        ny = float(np.clip(y + move_y, -15.0, 12.0))
        obj.transform.position = (nx, ny, nz)
        rotation = list(obj.transform.rotation)
        rotation[1] = (rotation[1] + right_x * 90.0 * seconds) % 360
        obj.transform.rotation = tuple(rotation)

    def placement_confirm(self):
        if self.placing is not None:
            self.note(f"已放置 {self.placing.name}")
        third = getattr(self, "_placing_third", False)
        self.ocean.third_person = third
        self.moving_ocean.third_person = third
        self.placing = None

    def placement_cancel(self):
        if self.placing is not None:
            if self.placing in self.scene.objects:
                self.scene.objects.remove(self.placing)
            self.scene.selected = max(0, len(self.scene.objects) - 1)
            self.note("已取消放置")
        third = getattr(self, "_placing_third", False)
        self.ocean.third_person = third
        self.moving_ocean.third_person = third
        self.placing = None

    # -- transforms ------------------------------------------------------
    def move_selected(self, axis, delta):
        obj = self.selected()
        if obj is None:
            return
        position = list(obj.transform.position)
        position[axis] += delta
        obj.transform.position = tuple(position)

    def set_position_axis(self, axis, value):
        obj = self.selected()
        if obj is None:
            return
        position = list(obj.transform.position)
        position[axis] = float(np.clip(value, -200.0, 200.0))
        obj.transform.position = tuple(position)

    def rotate_selected(self, delta, axis=1):
        obj = self.selected()
        if obj is None:
            return
        rotation = list(obj.transform.rotation)
        rotation[axis] = (rotation[axis] + delta) % 360
        obj.transform.rotation = tuple(rotation)

    def set_rotation_axis(self, axis, value):
        obj = self.selected()
        if obj is None:
            return
        rotation = list(obj.transform.rotation)
        rotation[axis] = float(value) % 360
        obj.transform.rotation = tuple(rotation)

    def scale_selected(self, delta):
        obj = self.selected()
        if obj is None:
            return
        scale = float(np.clip(obj.transform.scale[0] + delta, 0.2, 5.0))
        obj.transform.scale = (scale, scale, scale)

    def set_scale_uniform(self, value):
        obj = self.selected()
        if obj is None:
            return
        s = float(np.clip(value, 0.2, 5.0))
        obj.transform.scale = (s, s, s)

    def scale_axis(self, axis, delta):
        obj = self.selected()
        if obj is None:
            return
        scales = list(obj.transform.scale)
        scales[axis] = float(np.clip(scales[axis] + delta, 0.2, 5.0))
        obj.transform.scale = tuple(scales)

    def set_scale_axis(self, axis, value):
        obj = self.selected()
        if obj is None:
            return
        scales = list(obj.transform.scale)
        scales[axis] = float(np.clip(value, 0.2, 5.0))
        obj.transform.scale = tuple(scales)

    def reset_transform(self):
        obj = self.selected()
        if obj is None:
            self.note("场景为空")
            return
        obj.transform = type(obj.transform)()
        self.note("已重置变换")

    # -- overlays --------------------------------------------------------
    def rename_selected(self):
        obj = self.selected()
        if obj is None:
            self.note("场景为空，无可重命名对象")
            return
        def done(text):
            if text.strip():
                obj.name = text.strip()
                self.note(f"已改名为 {obj.name}")
        self.keyboard.open(obj.name, "对象名字", done)

    def edit_colour(self):
        obj = self.selected()
        if obj is None:
            self.note("场景为空，请先建模")
            return
        def apply(value):
            obj.material.color = value
        self.choice.open("材质颜色", COLOUR_PRESETS, apply)

    def edit_number(self, title, getter, setter, digits=3):
        try:
            current = getter()
        except Exception:
            self.note("当前无可编辑对象")
            return
        if current is None:
            self.note("当前无可编辑对象")
            return
        self.keypad.open(f"{current:.{digits}f}", title,
                         lambda text: setter(float(text)), mode="number")

    def edit_selected_number(self, title, getter, setter, digits=2):
        obj = self.selected()
        if obj is None:
            self.note("场景为空，请先建模")
            return
        self.edit_number(title, lambda: getter(obj), lambda v: setter(obj, v), digits=digits)

    def browse_import(self):
        self.browser.open(self.export_dir, self._import_from_path,
                          pick_dirs=False, suffixes=(".obj",))

    def _import_from_path(self, path):
        try:
            count = objio.load_into(self.scene, str(path),
                                    camera=self.ocean.camera,
                                    ground_fn=bottom_height)
            self.note(f"导入 {path.name}: {count} 个对象")
        except Exception as error:      # noqa: BLE001
            self.note(f"导入失败 {error}")

    def choose_directory(self):
        self.browser.open(self.export_dir, self._set_directory, pick_dirs=True)

    def _set_directory(self, path):
        self.export_dir = Path(path)
        self.note(f"目录 {path.name or path}")

    def handle_action(self, action, now=0.0):
        """Route one logical input: keypad/choice/keyboard, then browser, then menu."""
        if now:
            self._now = now
        for widget in (self.keypad, self.choice, self.keyboard):
            if widget.active:
                if action in ("x", "b"):
                    widget.close(commit=True) if hasattr(widget, "text") else widget.close()
                elif action == "a":
                    widget.confirm()
                elif action in ("up", "down", "left", "right"):
                    widget.move(action)
                return True
        if self.browser.active:
            if action in ("x", "b"):
                self.browser.active = False
            elif action == "up":
                self.browser.move(-1)
            elif action == "down":
                self.browser.move(1)
            elif action == "left":
                self.browser.up()
            elif action == "right":
                self.browser.descend()
            elif action == "a":
                self.browser.confirm()
            return True
        if action == "y" and self.menu.open:
            self.rename_selected()
            return True
        return self.menu.handle(action, now)

    # -- storage ---------------------------------------------------------
    def obj_files(self):
        if not self.app_dir.is_dir():
            return []
        return sorted(self.app_dir.glob("*.obj"))

    def import_obj(self):
        files = self.obj_files()
        if not files:
            self.note("目录里没有 .obj 文件")
            return
        path = files[self.obj_index % len(files)]
        try:
            count = objio.load_into(self.scene, str(path),
                                    camera=self.ocean.camera,
                                    ground_fn=bottom_height)
            self.note(f"导入 {path.name}: {count} 个对象")
        except Exception as error:      # noqa: BLE001 - surfaced in the HUD
            self.note(f"导入失败 {error}")

    def export_obj(self, filename="scene.obj"):
        if not self.scene.objects:
            self.note("场景为空，无可导出对象")
            return
        if not filename.lower().endswith(".obj"):
            filename = filename + ".obj"
        path = Path(self.export_dir) / filename
        try:
            objio.export_scene(self.scene, str(path))
            self.note(f"已导出 {path.name}")
        except Exception as error:      # noqa: BLE001
            self.note(f"导出失败 {error}")

    def export_obj_named(self):
        if not self.scene.objects:
            self.note("场景为空，无可导出对象")
            return
        self.keyboard.open("scene", "导出文件名 (.obj)",
                           lambda name: self.export_obj(name.strip() or "scene.obj"))

    # -- roaming ---------------------------------------------------------
    def _pivot(self):
        obj = self.selected()
        if obj is not None:
            positions, _ = obj.world_positions()
            return positions.mean(axis=0)
        if self.scene.objects:
            low, high = self.scene.bounds()
            return (low + high) * 0.5
        cam = self.ocean.camera
        return np.array([cam.x + math.sin(cam.yaw) * 4.0,
                         max(0.5, cam.height - 0.3),
                         cam.z + math.cos(cam.yaw) * 4.0], np.float32)

    def _aim_at(self, target):
        cam = self.ocean.camera
        dx = float(target[0]) - cam.x
        dy = float(target[1]) - cam.height
        dz = float(target[2]) - cam.z
        horiz = max(1e-4, math.hypot(dx, dz))
        cam.yaw = math.atan2(dx, dz)
        elev = math.atan2(dy, horiz)
        cam.pitch = float(np.clip(elev + CENTER_PITCH_OFFSET, -1.2, 1.2))

    def dolly(self, metres):
        camera = self.ocean.camera
        camera.x += math.sin(camera.yaw) * metres
        camera.z += math.cos(camera.yaw) * metres
        camera.constrain()

    def orbit(self, degrees):
        """Orbit camera around the selected object (or scene center) while aiming at it."""
        pivot = self._pivot()
        cam = self.ocean.camera
        vx = cam.x - float(pivot[0])
        vz = cam.z - float(pivot[2])
        radius = math.hypot(vx, vz)
        if radius < 1.5:
            vx = -math.sin(cam.yaw) * 3.5
            vz = -math.cos(cam.yaw) * 3.5
        rad = math.radians(degrees)
        c, s = math.cos(rad), math.sin(rad)
        nvx = vx * c + vz * s
        nvz = -vx * s + vz * c
        cam.x = float(pivot[0]) + nvx
        cam.z = float(pivot[2]) + nvz
        cam.constrain()
        self._aim_at(pivot)

    def zoom_to_fit(self, fit_all=False):
        if not self.scene.objects:
            self.note("场景为空")
            return
        obj = self.selected()
        if fit_all or obj is None:
            low, high = self.scene.bounds()
            label = "适配全场景"
        else:
            positions, _ = obj.world_positions()
            low, high = positions.min(axis=0), positions.max(axis=0)
            label = f"适配 {obj.name}"
        center = (low + high) * 0.5
        size = max(0.8, float(np.max(high - low)))
        cam = self.ocean.camera
        distance = max(3.2, size * 2.0)
        # Keep approach azimuth from current camera if meaningful, else view from -Z.
        vx, vz = cam.x - float(center[0]), cam.z - float(center[2])
        horiz = math.hypot(vx, vz)
        if horiz > 0.2:
            ax, az = vx / horiz, vz / horiz
        else:
            ax, az = 0.0, -1.0
        cam.x = float(center[0]) + ax * distance
        cam.z = float(center[2]) + az * distance
        desired_h = max(0.8, float(center[1]) + size * 0.65)
        cam.max_height = max(0.8, desired_h)
        cam.height = desired_h
        cam.constrain()
        self._aim_at(center)
        self.note(label)

    def reset_view(self):
        cam = self.ocean.camera
        cam.x, cam.z = 0.0, -12.0
        cam.yaw, cam.pitch, cam.look_offset = 0.0, 0.0, 0.0
        cam.max_height = 0.8
        cam.height = 0.8
        cam.constrain()
        self.note("已重置视角")

    # -- recording -------------------------------------------------------
    def quick_record(self):
        if self.recorder.recording:
            self.recorder.stop()
            self.note(f"停止录制 {len(self.recorder.frames)} 帧")
        else:
            self.recorder.start()
            self.note("开始录制")

    def screenshot(self, image=None):
        target = image if image is not None else self.clean_frame
        if target is None:
            return None
        self.app_dir.mkdir(parents=True, exist_ok=True)
        path = self.app_dir / f"shot-{self.shot_index:03d}.png"
        self.shot_index += 1
        target.save(path)
        self.note(f"已截图 {path.name}")
        return path

    def save_animation(self):
        path = self.app_dir / "record.webp"
        try:
            self.recorder.save(path)
            self.note(f"保存 {path.name} ({len(self.recorder.frames)} 帧)")
        except ValueError:
            self.note("还没有录制")

    # -- frame -----------------------------------------------------------
    def hud_text(self):
        obj = self.selected()
        name = f"{obj.name}({self.scene.selected + 1}/{len(self.scene.objects)})" if obj else "空场景"
        light = self.scene.light
        if self.placing is not None:
            mode = "放置"
        elif self.recorder.playing:
            mode = "回放"
        elif self.menu.open:
            mode = "菜单"
        else:
            mode = "漫游"
        record = " REC" if self.recorder.recording else ""
        return f"{mode}{record}  {name}  光:{light.intensity:.1f}  {self.fps:.0f}fps"

    def frame(self, seconds, moving=False, dt=0.0):
        """Compose one display frame: water + objects + game + overlay."""
        self._now = time.monotonic()
        self.menu.tick(self._now)

        # Update smooth camera & walk/swim/dive locomotion state
        cam = self.ocean.camera
        move_dx = cam.x - self._prev_cam_xz[0]
        move_dz = cam.z - self._prev_cam_xz[1]
        self._prev_cam_xz = (cam.x, cam.z)
        aim_lock = self.game.fishing.state in ("casting", "waiting", "qte")
        self.cam_state.update(cam, self.ocean.third_person, dt if dt > 0 else 0.033,
                              bottom_height, move_dx, move_dz, aim_lock=aim_lock)

        if dt > 0.0 and self.game.enabled:
            self.game.step(dt, seconds, self._now, player_cam=cam, cam_state=self.cam_state)

        # Surface contextual game message or station prompt when no menu toast is pinned
        if not self.menu.open and self.placing is None:
            if self.game.banner_text and self._now <= self.game.banner_until:
                self.menu.note(self.game.banner_text, self._now)
            elif not self.menu.message and self.game.enabled:
                _, prompt = self.game.nearby_station(self.ocean.camera)
                if prompt:
                    self.menu.note(prompt, self._now)

        if self.recorder.playing and self.recorder.frames:
            internal = self.recorder.next_frame(None)
            image = internal.resize(self.display_size, Image.Resampling.NEAREST)
        elif self.gpu_renderer is not None:
            image = self.gpu_renderer.render_image(
                self.ocean.camera, self.scene, seconds,
                game=self.game if self.game.enabled else None,
                third_person=self.ocean.third_person,
                highlight_selected=(self.menu.open or self.placing is not None),
                show_light=(self.menu.open and self.menu.current_page.title == "光照"),
                cam_state=self.cam_state,
            )
            self.recorder.capture(image.resize((320, 240), Image.Resampling.BILINEAR), self._now)
        else:
            renderer = self.moving_ocean if moving else self.ocean
            renderer.third_person = self.ocean.third_person
            renderer.walking = self.ocean.walking
            renderer.highlight_selected = self.menu.open or self.placing is not None
            renderer.show_light = self.menu.open and self.menu.current_page.title == "光照"
            internal = renderer.frame(seconds)
            self.recorder.capture(internal, self._now)
            image = internal.resize(self.display_size, Image.Resampling.NEAREST)

        self.clean_frame = image.copy()
        show_game_hud = self.game.enabled and (self.gpu_renderer is not None or self.menu.open)
        if (self.has_overlay() or self.menu.message or self.recorder.recording
                or self.recorder.playing or show_game_hud):
            image = overlay.apply(image, overlay.draw(
                self.menu, *self.display_size, self.hud_text(),
                game_hud=self.game_hud_text() if show_game_hud else "",
                crosshair=(self.game.enabled and self.game.equipment_enabled and self.game.weapon != "rod"
                           and self.game.fishing.state != "qte"
                           and not self.ocean.third_person
                           and self.placing is None and not self.has_overlay()
                           and self.gpu_renderer is not None),
            ))
        if self.game.enabled and self.game.fishing.state == "qte" and not self.has_overlay():
            sp_name = SPECIES_INFO[self.game.fishing.hooked_species]["name"]
            image = overlay.apply(image, overlay.draw_fishing_qte(
                self.game.fishing, sp_name, *self.display_size
            ))
        if self.keyboard.active:
            image = overlay.apply(image, overlay.draw_keyboard(self.keyboard, *self.display_size))
        if self.keypad.active:
            image = overlay.apply(image, overlay.draw_keyboard(self.keypad, *self.display_size))
        if self.choice.active:
            image = overlay.apply(image, overlay.draw_choice(self.choice, *self.display_size))
        if self.browser.active:
            image = overlay.apply(image, overlay.draw_browser(self.browser, *self.display_size))
        return image


# --------------------------------------------------------------------------
# Menu pages, one per assignment requirement
# --------------------------------------------------------------------------
def build_menu(app: App):
    def item(label, kind="action", run=None, text=None, step=1.0, edit=None):
        return Item(label=label, kind=kind, run=run, text=text, step=step, edit=edit)

    def show_obj():
        return app.selected_label()

    modelling = Page("建模", [
        item("立方体", run=lambda: app.add_primitive("cube")),
        item("球体", run=lambda: app.add_primitive("sphere")),
        item("圆柱", run=lambda: app.add_primitive("cylinder")),
        item("圆锥", run=lambda: app.add_primitive("cone")),
        item("多面棱柱", run=lambda: app.choose_polygon_primitive("prism", "选择棱柱边数")),
        item("多面棱台", run=lambda: app.choose_polygon_primitive("frustum", "选择棱台边数")),
        item("NURBS 曲面", run=app.choose_nurbs_preset, text=lambda: "4种曲面"),
        item("NURBS 控制点", run=app.cycle_nurbs_cp,
             text=lambda: str(app.selected().nurbs.selected_cp) if (app.selected() and app.selected().nurbs) else "-"),
        item("控制点高度 Y", kind="param", step=0.2, run=app.adjust_nurbs_height,
             text=lambda: f"{app.selected().nurbs.control_points[app.selected().nurbs.selected_cp][1]:.2f}"
             if (app.selected() and app.selected().nurbs) else "-"),
        item("控制点权重 W", kind="param", step=0.2, run=app.adjust_nurbs_weight,
             text=lambda: f"{app.selected().nurbs.weights[app.selected().nurbs.selected_cp]:.2f}"
             if (app.selected() and app.selected().nurbs) else "-"),
        item("切换对象", run=app.select_next, text=show_obj),
        item("重命名对象", run=app.rename_selected, text=lambda: app.selected().name if app.selected() else "-"),
        item("删除对象", run=app.delete_selected, text=lambda: str(len(app.scene.objects))),
    ])

    storage = Page("存储", [
        item("浏览导入 OBJ", run=app.browse_import,
             text=lambda: str(app.export_dir.name or app.export_dir)),
        item("选择目录", run=app.choose_directory,
             text=lambda: str(app.export_dir.name or app.export_dir)),
        item("导出 OBJ", run=app.export_obj, text=lambda: "scene.obj"),
        item("另存为 OBJ", run=app.export_obj_named, text=lambda: "自定义名"),
        item("恢复示例", run=lambda: (app.scene.default_scene(bottom_height), app.note("已载入 6 个示例基本体"))),
        item("清空场景", run=lambda: (app.scene.clear(), app.note("已清空场景"))),
    ])

    editing = Page("编辑", [
        item("切换对象", run=app.select_next, text=show_obj),
        item("材质颜色", run=app.edit_colour,
             text=lambda: "%02x%02x%02x" % tuple(int(v * 255) for v in app.selected().material.color)
             if app.selected() else "-"),
        item("金属度", kind="param", step=0.1,
             run=lambda d: setattr(app.selected().material, "metallic",
                                   float(np.clip(app.selected().material.metallic + d, 0, 1)))
             if app.selected() else app.note("场景为空，请先建模"),
             text=lambda: f"{app.selected().material.metallic:.2f}" if app.selected() else "-",
             edit=lambda: app.edit_selected_number(
                 "金属度 (0~1)", lambda o: o.material.metallic,
                 lambda o, v: setattr(o.material, "metallic", float(np.clip(v, 0, 1))))),
        item("粗糙度", kind="param", step=0.1,
             run=lambda d: setattr(app.selected().material, "roughness",
                                   float(np.clip(app.selected().material.roughness + d, 0.05, 1)))
             if app.selected() else app.note("场景为空，请先建模"),
             text=lambda: f"{app.selected().material.roughness:.2f}" if app.selected() else "-",
             edit=lambda: app.edit_selected_number(
                 "粗糙度 (0.05~1)", lambda o: o.material.roughness,
                 lambda o, v: setattr(o.material, "roughness", float(np.clip(v, 0.05, 1))))),
        item("纹理样式", run=app.texture_next,
             text=lambda: app.selected().material.texture if app.selected() else "-"),
        item("纹理密度", kind="param", step=1.0,
             run=lambda d: setattr(app.selected().material, "texture_scale",
                                   float(np.clip(app.selected().material.texture_scale + d, 1.0, 12.0)))
             if app.selected() else app.note("场景为空，请先建模"),
             text=lambda: f"{app.selected().material.texture_scale:.1f}" if app.selected() else "-",
             edit=lambda: app.edit_selected_number(
                 "纹理密度 (1~12)", lambda o: o.material.texture_scale,
                 lambda o, v: setattr(o.material, "texture_scale", float(np.clip(v, 1.0, 12.0))),
                 digits=1)),
    ])

    transform = Page("变换", [
        item("切换对象", run=app.select_next, text=show_obj),
        item("移动 X", kind="param", step=0.2, run=lambda d: app.move_selected(0, d),
             text=lambda: f"{app.selected().transform.position[0]:.2f}" if app.selected() else "-",
             edit=lambda: app.edit_selected_number(
                 "位置 X", lambda o: o.transform.position[0],
                 lambda o, v: app.set_position_axis(0, v))),
        item("移动 Y", kind="param", step=0.2, run=lambda d: app.move_selected(1, d),
             text=lambda: f"{app.selected().transform.position[1]:.2f}" if app.selected() else "-",
             edit=lambda: app.edit_selected_number(
                 "位置 Y", lambda o: o.transform.position[1],
                 lambda o, v: app.set_position_axis(1, v))),
        item("移动 Z", kind="param", step=0.2, run=lambda d: app.move_selected(2, d),
             text=lambda: f"{app.selected().transform.position[2]:.2f}" if app.selected() else "-",
             edit=lambda: app.edit_selected_number(
                 "位置 Z", lambda o: o.transform.position[2],
                 lambda o, v: app.set_position_axis(2, v))),
        item("旋转 X", kind="param", step=15.0, run=lambda d: app.rotate_selected(d, 0),
             text=lambda: f"{app.selected().transform.rotation[0]:.0f}°" if app.selected() else "-",
             edit=lambda: app.edit_selected_number(
                 "旋转 X (°)", lambda o: o.transform.rotation[0],
                 lambda o, v: app.set_rotation_axis(0, v), digits=1)),
        item("旋转 Y", kind="param", step=15.0, run=lambda d: app.rotate_selected(d, 1),
             text=lambda: f"{app.selected().transform.rotation[1]:.0f}°" if app.selected() else "-",
             edit=lambda: app.edit_selected_number(
                 "旋转 Y (°)", lambda o: o.transform.rotation[1],
                 lambda o, v: app.set_rotation_axis(1, v), digits=1)),
        item("旋转 Z", kind="param", step=15.0, run=lambda d: app.rotate_selected(d, 2),
             text=lambda: f"{app.selected().transform.rotation[2]:.0f}°" if app.selected() else "-",
             edit=lambda: app.edit_selected_number(
                 "旋转 Z (°)", lambda o: o.transform.rotation[2],
                 lambda o, v: app.set_rotation_axis(2, v), digits=1)),
        item("均匀缩放", kind="param", step=0.1, run=app.scale_selected,
             text=lambda: f"{app.selected().transform.scale[0]:.2f}" if app.selected() else "-",
             edit=lambda: app.edit_selected_number(
                 "均匀缩放", lambda o: o.transform.scale[0],
                 lambda o, v: app.set_scale_uniform(v))),
        item("缩放 X", kind="param", step=0.1, run=lambda d: app.scale_axis(0, d),
             text=lambda: f"{app.selected().transform.scale[0]:.2f}" if app.selected() else "-",
             edit=lambda: app.edit_selected_number(
                 "缩放 X", lambda o: o.transform.scale[0],
                 lambda o, v: app.set_scale_axis(0, v))),
        item("缩放 Y", kind="param", step=0.1, run=lambda d: app.scale_axis(1, d),
             text=lambda: f"{app.selected().transform.scale[1]:.2f}" if app.selected() else "-",
             edit=lambda: app.edit_selected_number(
                 "缩放 Y", lambda o: o.transform.scale[1],
                 lambda o, v: app.set_scale_axis(1, v))),
        item("缩放 Z", kind="param", step=0.1, run=lambda d: app.scale_axis(2, d),
             text=lambda: f"{app.selected().transform.scale[2]:.2f}" if app.selected() else "-",
             edit=lambda: app.edit_selected_number(
                 "缩放 Z", lambda o: o.transform.scale[2],
                 lambda o, v: app.set_scale_axis(2, v))),
        item("重置变换", run=app.reset_transform),
    ])

    def light_axis(axis):
        def run(delta):
            position = list(app.scene.light.position)
            position[axis] += delta
            app.scene.light.position = tuple(position)
        return run

    lighting = Page("光照", [
        item("光源 X", kind="param", step=0.5, run=light_axis(0),
             text=lambda: f"{app.scene.light.position[0]:.1f}",
             edit=lambda: app.edit_number(
                 "光源 X", lambda: app.scene.light.position[0],
                 lambda v: setattr(app.scene.light, "position",
                                   (v, *app.scene.light.position[1:])), digits=1)),
        item("光源 Y", kind="param", step=0.5, run=light_axis(1),
             text=lambda: f"{app.scene.light.position[1]:.1f}",
             edit=lambda: app.edit_number(
                 "光源 Y", lambda: app.scene.light.position[1],
                 lambda v: setattr(app.scene.light, "position",
                                   (app.scene.light.position[0], v,
                                    app.scene.light.position[2])), digits=1)),
        item("光源 Z", kind="param", step=0.5, run=light_axis(2),
             text=lambda: f"{app.scene.light.position[2]:.1f}",
             edit=lambda: app.edit_number(
                 "光源 Z", lambda: app.scene.light.position[2],
                 lambda v: setattr(app.scene.light, "position",
                                   (*app.scene.light.position[:2], v)), digits=1)),
        item("光强", kind="param", step=0.1,
             run=lambda d: setattr(app.scene.light, "intensity",
                                   float(np.clip(app.scene.light.intensity + d, 0, 3))),
             text=lambda: f"{app.scene.light.intensity:.2f}",
             edit=lambda: app.edit_number(
                 "光强 (0~3)", lambda: app.scene.light.intensity,
                 lambda v: setattr(app.scene.light, "intensity", float(np.clip(v, 0, 3))),
                 digits=2)),
        item("光源颜色", run=app.edit_light_colour, text=lambda: "%02x%02x%02x" % tuple(
            int(v * 255) for v in app.scene.light.color)),
        (item("自动昼夜", text=app.game.clock.label, run=lambda: app.note("24 分钟一昼夜，日月自动东升西落"))
         if app.game.clock else item("太阳方向", run=app.sun_next, text=app.sun_label)),
        item("环境光", kind="param", step=0.05,
             run=lambda d: setattr(app.scene.light, "ambient",
                                   float(np.clip(app.scene.light.ambient + d, 0.05, 1.0))),
             text=lambda: f"{app.scene.light.ambient:.2f}",
             edit=lambda: app.edit_number(
                 "环境光 (0.05~1)", lambda: app.scene.light.ambient,
                 lambda v: setattr(app.scene.light, "ambient", float(np.clip(v, 0.05, 1.0))),
                 digits=2)),
        item("实时阴影", run=app.toggle_shadows,
             text=lambda: "开" if app.scene.light.shadows else "关"),
    ])

    roaming = Page("漫游", [
        item("放大 (Zoom In)", run=lambda: app.dolly(1.5)),
        item("缩小 (Zoom Out)", run=lambda: app.dolly(-1.5)),
        item("左移 (Pan L)", run=lambda: _strafe(app, -1.2)),
        item("右移 (Pan R)", run=lambda: _strafe(app, 1.2)),
        item("环绕左 (Orbit L)", run=lambda: app.orbit(20)),
        item("环绕右 (Orbit R)", run=lambda: app.orbit(-20)),
        item("适配选中 (Fit)", run=lambda: app.zoom_to_fit(fit_all=False)),
        item("适配全场景", run=lambda: app.zoom_to_fit(fit_all=True)),
        item("3D 碰撞检测", run=app.toggle_collision,
             text=lambda: "开" if app.game.collision_enabled else "关"),
        item("去海岸营地", run=app.goto_camp),
        item("潜入鱼群区", run=app.goto_reef),
        item("重置视角", run=app.reset_view),
    ])

    def toggle_record():
        if app.recorder.recording:
            app.recorder.stop()
            app.note(f"停止录制 {len(app.recorder.frames)} 帧")
        else:
            app.recorder.start()
            app.note("开始录制")

    def toggle_play():
        if app.recorder.playing:
            app.recorder.playing = False
            app.note("停止播放")
        elif app.recorder.play():
            app.note(f"播放中 ({len(app.recorder.frames)} 帧)")
        else:
            app.note("还没有录制帧")

    recording = Page("记录", [
        item("录制 开/停", run=toggle_record,
             text=lambda: "录制中" if app.recorder.recording else f"{len(app.recorder.frames)} 帧"),
        item("播放 开/停", run=toggle_play,
             text=lambda: "播放中" if app.recorder.playing else "停止"),
        item("保存动画", run=app.save_animation, text=lambda: "record.webp"),
        item("截屏 (无菜单)", run=lambda: app.pending_shot.append(True),
             text=lambda: f"shot-{app.shot_index:03d}.png"),
    ])

    app.pending_shot = []
    pages = [modelling, storage, editing, transform, lighting, roaming, recording]
    if not app.game.equipment_enabled:
        return Menu(pages)
    fishery = Page("渔场", [
        item("抛竿/收竿钓鱼", run=lambda: (setattr(app.menu, "open", False), app.game.cast_rod(app.ocean.camera, 0.0, app._now or time.monotonic())),
             text=lambda: app.game.fishing.state),
        item("出售料理或渔获", run=lambda: app.game.deliver_or_sell(app._now or time.monotonic()),
             text=lambda: f"{app.game.coins}金"),
        item("营地加工烹饪", run=app.choose_recipe_cook,
             text=lambda: f"生鱼{sum(app.game.raw_fish.values())}"),
        item("补充弹药 (+12)", run=lambda: app.game.buy_ammo(app._now or time.monotonic()),
             text=lambda: f"弹:{app.game.ammo}"),
        item("切换装备(竿/枪)", run=lambda: app.game.cycle_weapon(app._now or time.monotonic()),
             text=lambda: WEAPONS[app.game.weapon]["name"]),
        item("解锁 散弹鱼枪", run=lambda: app.game.unlock_weapon("scatter", app._now or time.monotonic()),
             text=lambda: "已拥有" if "scatter" in app.game.unlocked else "80金"),
        item("解锁 震荡鱼雷", run=lambda: app.game.unlock_weapon("shock", app._now or time.monotonic()),
             text=lambda: "已拥有" if "shock" in app.game.unlocked else "160金"),
        item("渔夫小屋门", run=lambda: (setattr(app.game, "door_open", not app.game.door_open),
                                     app.note("小屋门已开" if app.game.door_open else "小屋门已关")),
             text=lambda: "开" if app.game.door_open else "关"),
        item("当前背包", run=lambda: app.note(f"生鱼:{app.game.raw_summary()} | 料理:{app.game.cooked_summary()}"),
             text=lambda: f"已捕{app.game.total_caught}"),
    ])
    return Menu([*pages, fishery])


def _strafe(app, metres):
    camera = app.ocean.camera
    camera.x += math.cos(camera.yaw) * metres
    camera.z -= math.sin(camera.yaw) * metres
    camera.constrain()


def _orbit(app, degrees):
    app.orbit(degrees)
