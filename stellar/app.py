"""Handheld application: water + scene + menu + recording.

The assignment asks for seven things (modelling, storage, editing, transforms,
lighting, roaming, recording). Each one is a menu page; the menu only shows
four rows at a time and is driven by the D-pad and A/X, exactly like the rest of
the handheld UI.
"""
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

from . import objio, overlay
from .handheld import Ocean
from .keyboard import Browser, Choice, Keyboard
from .menu import Item, Menu, Page
from .scene import Scene

APP_DIR = Path(os.environ.get("STELLAR_APP_DIR", "/mnt/UDISK/Apps/StellarFishery"))
OBJECT_DIR = APP_DIR / "shots"


class Recorder:
    """Bounded frame recorder with playback and animated-WebP export."""

    def __init__(self, limit=240):
        self.limit = limit
        self.frames = []
        self.recording = False
        self.playing = False
        self.position = 0

    def start(self):
        self.frames = []
        self.recording = True
        self.playing = False

    def stop(self):
        self.recording = False

    def capture(self, image):
        if self.recording and len(self.frames) < self.limit:
            self.frames.append(image.copy())

    def play(self):
        if self.frames:
            self.playing = True
            self.position = 0

    def next_frame(self, fallback):
        if not (self.playing and self.frames):
            return fallback
        frame = self.frames[self.position % len(self.frames)]
        self.position += 1
        return frame

    def save(self, path):
        if not self.frames:
            raise ValueError("nothing recorded")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.frames[0].save(path, save_all=True, append_images=self.frames[1:],
                            duration=33, loop=0, lossless=True)
        return path


class App:
    def __init__(self, width=1024, height=768, initial_height=1.6, app_dir=None):
        self.display_size = (width, height)
        self.app_dir = Path(app_dir) if app_dir else APP_DIR
        self.ocean = Ocean.for_display(width, height)
        self.ocean.camera.height = initial_height
        # Start empty: the six sample primitives are one menu action away.
        self.scene = Scene()
        self.ocean.scene = self.scene
        self.recorder = Recorder()
        self.keyboard = Keyboard()
        self.keypad = Keyboard()
        self.choice = Choice()
        self.browser = Browser(APP_DIR)
        self.export_dir = Path(self.app_dir)
        self.menu = build_menu(self)
        self.fps = 0.0
        self.shot_index = 0
        self.obj_index = 0
        self.placing = None
        self.last_message = ""

    # -- helpers used by the menu pages ----------------------------------
    def selected(self):
        return self.scene.current()

    def palette_next(self):
        obj = self.selected()
        if obj is None:
            return
        palette = [(0.80, 0.78, 0.72), (0.85, 0.32, 0.26), (0.28, 0.55, 0.82),
                   (0.32, 0.72, 0.45), (0.86, 0.72, 0.28), (0.62, 0.44, 0.78)]
        current = tuple(round(v, 2) for v in obj.material.color)
        index = palette.index(current) if current in palette else -1
        obj.material.color = palette[(index + 1) % len(palette)]

    def texture_next(self):
        obj = self.selected()
        if obj is None:
            return
        styles = ["plain", "checker", "stripes", "grain"]
        obj.material.texture = styles[(styles.index(obj.material.texture) + 1) % len(styles)]

    def light_color_next(self):
        colors = [(1.0, 0.92, 0.80), (1.0, 0.70, 0.45), (0.65, 0.80, 1.0), (1.0, 1.0, 1.0)]
        light = self.scene.light
        index = colors.index(tuple(round(v, 2) for v in light.color)) if \
            tuple(round(v, 2) for v in light.color) in colors else -1
        light.color = colors[(index + 1) % len(colors)]

    def sun_next(self):
        directions = [(0.35, 0.85, 0.40), (0.9, 0.35, 0.2), (-0.7, 0.5, 0.5), (0.1, 0.2, 0.95)]
        light = self.scene.light
        index = directions.index(tuple(round(v, 2) for v in light.sun_direction)) if \
            tuple(round(v, 2) for v in light.sun_direction) in directions else -1
        light.sun_direction = directions[(index + 1) % len(directions)]

    PRIMITIVE_LABELS = {"立方体": "cube", "球体": "sphere", "圆柱": "cylinder",
                        "圆锥": "cone", "棱柱": "prism", "棱台": "frustum"}

    def add_primitive(self, name):
        name = self.PRIMITIVE_LABELS.get(name, name)
        camera = self.ocean.camera
        forward = np.array([math.sin(camera.yaw), 0, math.cos(camera.yaw)], np.float32)
        spot = np.array([camera.x, 0, camera.z], np.float32) + forward * 3.5
        obj = self.scene.add(name, (float(spot[0]), 0.45, float(spot[2])), 1.0)
        self.placing = obj
        # Place in first person: in third person the avatar hides the object.
        self._placing_third = self.ocean.third_person
        self.ocean.third_person = False
        self.menu.open = False
        self.menu.note("左摇杆：左右/上下   右摇杆：旋转/前后   A 确认   X 取消", 0)

    def placement_step(self, axes, seconds):
        """Move and turn the object being placed; sticks drive it directly."""
        obj = self.placing
        if obj is None:
            return
        seconds = min(max(seconds, 0.0), 0.1)
        values = np.clip(np.asarray(axes, dtype=float) / 32767.0, -1, 1)
        values = np.sign(values) * np.maximum(np.abs(values) - 0.12, 0) / 0.88
        left_x, left_y, right_x, right_y = values
        x, y, z = obj.transform.position
        obj.transform.position = (float(np.clip(x + left_x * 4.0 * seconds, -60, 60)),
                                  float(np.clip(y - left_y * 3.0 * seconds, 0.0, 8.0)),
                                  float(np.clip(z + right_y * 4.0 * seconds, -60, 60)))
        rotation = list(obj.transform.rotation)
        rotation[1] = (rotation[1] + right_x * 90.0 * seconds) % 360
        obj.transform.rotation = tuple(rotation)

    def placement_confirm(self):
        if self.placing is not None:
            self.menu.note(f"放置 {self.placing.name}", 0)
        self.ocean.third_person = getattr(self, "_placing_third", False)
        self.placing = None

    def placement_cancel(self):
        if self.placing is not None:
            self.scene.objects.remove(self.placing)
            self.scene.selected = max(0, len(self.scene.objects) - 1)
            self.menu.note("取消放置", 0)
        self.ocean.third_person = getattr(self, "_placing_third", False)
        self.placing = None

    def move_selected(self, axis, delta):
        obj = self.selected()
        if obj is None:
            return
        position = list(obj.transform.position)
        position[axis] += delta
        obj.transform.position = tuple(position)

    def rotate_selected(self, delta):
        obj = self.selected()
        if obj is None:
            return
        rotation = list(obj.transform.rotation)
        rotation[1] = (rotation[1] + delta) % 360
        obj.transform.rotation = tuple(rotation)

    def scale_selected(self, delta):
        obj = self.selected()
        if obj is None:
            return
        scale = float(np.clip(obj.transform.scale[0] + delta, 0.2, 4.0))
        obj.transform.scale = (scale, scale, scale)

    def reset_transform(self):
        obj = self.selected()
        if obj is None:
            return
        obj.transform = type(obj.transform)()
        self.menu.note("已重置变换", 0)

    # -- overlays --------------------------------------------------------
    def rename_selected(self):
        obj = self.selected()
        if obj is None:
            return
        def done(text):
            if text.strip():
                obj.name = text.strip()
        self.keyboard.open(obj.name, "对象名字", done)

    def edit_colour(self):
        obj = self.selected()
        if obj is None:
            return
        colours = [(0.80, 0.78, 0.72), (0.85, 0.32, 0.26), (0.28, 0.55, 0.82),
                   (0.32, 0.72, 0.45), (0.86, 0.72, 0.28), (0.62, 0.44, 0.78),
                   (0.20, 0.22, 0.25)]
        options = [("%02x%02x%02x" % tuple(int(v * 255) for v in c), c) for c in colours]
        def apply(value):
            obj.material.color = value
        self.choice.open("材质颜色", options, apply)

    def edit_number(self, title, getter, setter, digits=3):
        self.keypad.open(f"{getter():.{digits}f}", title,
                         lambda text: setter(float(text)), mode="number")

    def browse_import(self):
        self.browser.open(self.export_dir, self._import_from_path, pick_dirs=False)

    def _import_from_path(self, path):
        try:
            count = objio.load_into(self.scene, str(path))
            self.menu.note(f"导入 {path.name}: {count} 个对象", 0)
        except Exception as error:      # noqa: BLE001
            self.menu.note(f"导入失败 {error}", 0)

    def choose_directory(self):
        self.browser.open(self.export_dir, self._set_directory, pick_dirs=True)

    def _set_directory(self, path):
        self.export_dir = Path(path)
        self.menu.note(f"目录 {path.name}", 0)

    def handle_action(self, action, now):
        """Route one logical input: overlay, then browser, then menu."""
        for overlay in (self.keypad, self.choice, self.keyboard):
            if overlay.active:
                if action in ("x", "b"):
                    overlay.close(commit=True) if hasattr(overlay, "text") else overlay.close()
                elif action == "a":
                    overlay.confirm()
                elif action in ("up", "down", "left", "right"):
                    overlay.move(action)
                return True
        if self.keyboard.active:
            if action in ("x", "b"):
                self.keyboard.close()
            elif action == "a":
                self.keyboard.confirm()
            elif action in ("up", "down", "left", "right"):
                self.keyboard.move(action)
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
            self.menu.note("目录里没有 .obj 文件", 0)
            return
        path = files[self.obj_index % len(files)]
        try:
            count = objio.load_into(self.scene, str(path))
            self.menu.note(f"导入 {path.name}: {count} 个对象", 0)
        except Exception as error:      # noqa: BLE001 - surfaced in the HUD
            self.menu.note(f"导入失败 {error}", 0)

    def export_obj(self):
        path = Path(self.export_dir) / "scene.obj"
        try:
            objio.export_scene(self.scene, str(path))
            self.menu.note(f"导出 {path.name}", 0)
        except Exception as error:      # noqa: BLE001
            self.menu.note(f"导出失败 {error}", 0)

    # -- roaming ---------------------------------------------------------
    def dolly(self, metres):
        camera = self.ocean.camera
        camera.x += math.sin(camera.yaw) * metres
        camera.z += math.cos(camera.yaw) * metres

    def zoom_to_fit(self):
        obj = self.selected()
        if obj is None:
            return
        low, high = self.scene.bounds()
        center = (low + high) / 2 if len(self.scene.objects) > 1 else None
        positions, _ = obj.world_positions()
        center = positions.mean(axis=0) if center is None else center
        size = float(np.max(high - low)) if len(self.scene.objects) > 1 else 2.0
        camera = self.ocean.camera
        distance = max(3.0, size * 1.6)
        camera.x = float(center[0])
        camera.z = float(center[2] - distance)
        camera.height = float(center[1] + size * 0.4)
        camera.yaw = 0.0
        camera.pitch = -0.25
        self.menu.note("适配选中对象", 0)

    # -- recording -------------------------------------------------------
    def quick_record(self):
        if self.recorder.recording:
            self.recorder.stop()
        else:
            self.recorder.start()

    def screenshot(self, image):
        self.app_dir.mkdir(parents=True, exist_ok=True)
        path = self.app_dir / f"shot-{self.shot_index:03d}.png"
        self.shot_index += 1
        image.save(path)
        self.menu.note(f"截图 {path.name}", 0)
        return path

    def save_animation(self):
        path = self.app_dir / "record.webp"
        try:
            self.recorder.save(path)
            self.menu.note(f"保存 {path.name} ({len(self.recorder.frames)} 帧)", 0)
        except ValueError:
            self.menu.note("还没有录制", 0)

    # -- frame -----------------------------------------------------------
    def hud_text(self):
        obj = self.selected()
        name = obj.name if obj else "-"
        light = self.scene.light
        mode = "菜单" if self.menu.open else "漫游"
        record = " REC" if self.recorder.recording else ""
        return f"{mode}{record}  {name}  {light.intensity:.2f}  {self.fps:.0f} fps"

    def frame(self, seconds):
        """Compose one display frame: water + objects + overlay."""
        internal = self.ocean.frame(seconds)
        self.recorder.capture(internal)
        if self.recorder.playing:
            internal = self.recorder.next_frame(internal)
        image = internal.resize(self.display_size, Image.Resampling.NEAREST)
        if self.menu.open or self.menu.message:
            image = overlay.apply(image, overlay.draw(self.menu, *self.display_size,
                                                      self.hud_text()))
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
        obj = app.selected()
        return obj.name if obj else "-"

    def value(fn):
        return lambda: fn(app)

    modelling = Page("建模", [
        item(name, run=lambda n=name: app.add_primitive(n))
        for name in ("立方体", "球体", "圆柱", "圆锥", "棱柱", "棱台")
    ])

    storage = Page("存储", [
        item("浏览导入 OBJ", run=app.browse_import,
             text=lambda: str(app.export_dir.name)),
        item("选择目录", run=app.choose_directory,
             text=lambda: str(app.export_dir.name)),
        item("导出 OBJ", run=app.export_obj, text=lambda: "scene.obj"),
        item("清空场景", run=app.scene.clear),
        item("恢复示例", run=app.scene.default_scene),
    ])

    editing = Page("编辑", [
        item("材质颜色", run=app.edit_colour, text=lambda: show_obj()),
        item("金属度", kind="param", step=0.1,
             run=lambda d: setattr(app.selected().material, "metallic",
                                   float(np.clip(app.selected().material.metallic + d, 0, 1)))
             if app.selected() else None,
             text=lambda: f"{app.selected().material.metallic:.2f}" if app.selected() else "-",
             edit=lambda: app.edit_number(
                 "金属度", lambda: app.selected().material.metallic,
                 lambda v: setattr(app.selected().material, "metallic", float(np.clip(v, 0, 1))))),
        item("粗糙度", kind="param", step=0.1,
             run=lambda d: setattr(app.selected().material, "roughness",
                                   float(np.clip(app.selected().material.roughness + d, 0.05, 1)))
             if app.selected() else None,
             text=lambda: f"{app.selected().material.roughness:.2f}" if app.selected() else "-",
             edit=lambda: app.edit_number(
                 "粗糙度", lambda: app.selected().material.roughness,
                 lambda v: setattr(app.selected().material, "roughness",
                                   float(np.clip(v, 0.05, 1))))),
        item("纹理样式", run=app.texture_next,
             text=lambda: app.selected().material.texture if app.selected() else "-"),
    ])

    transform = Page("变换", [
        item("移动 X", kind="param", step=0.1, run=lambda d: app.move_selected(0, d),
             text=lambda: f"{app.selected().transform.position[0]:.2f}" if app.selected() else "-"),
        item("移动 Y", kind="param", step=0.1, run=lambda d: app.move_selected(1, d),
             text=lambda: f"{app.selected().transform.position[1]:.2f}" if app.selected() else "-"),
        item("移动 Z", kind="param", step=0.1, run=lambda d: app.move_selected(2, d),
             text=lambda: f"{app.selected().transform.position[2]:.2f}" if app.selected() else "-"),
        item("旋转 Y", kind="param", step=10.0, run=app.rotate_selected,
             text=lambda: f"{app.selected().transform.rotation[1]:.0f}°" if app.selected() else "-"),
        item("缩放", kind="param", step=0.1, run=app.scale_selected,
             text=lambda: f"{app.selected().transform.scale[0]:.2f}" if app.selected() else "-"),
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
                                   (v, *app.scene.light.position[1:])))),
        item("光源 Y", kind="param", step=0.5, run=light_axis(1),
             text=lambda: f"{app.scene.light.position[1]:.1f}",
             edit=lambda: app.edit_number(
                 "光源 Y", lambda: app.scene.light.position[1],
                 lambda v: setattr(app.scene.light, "position",
                                   (app.scene.light.position[0], v,
                                    app.scene.light.position[2])))),
        item("光源 Z", kind="param", step=0.5, run=light_axis(2),
             text=lambda: f"{app.scene.light.position[2]:.1f}",
             edit=lambda: app.edit_number(
                 "光源 Z", lambda: app.scene.light.position[2],
                 lambda v: setattr(app.scene.light, "position",
                                   (*app.scene.light.position[:2], v)))),
        item("光强", kind="param", step=0.1,
             run=lambda d: setattr(app.scene.light, "intensity",
                                   float(np.clip(app.scene.light.intensity + d, 0, 3))),
             text=lambda: f"{app.scene.light.intensity:.2f}",
             edit=lambda: app.edit_number(
                 "光强", lambda: app.scene.light.intensity,
                 lambda v: setattr(app.scene.light, "intensity", float(np.clip(v, 0, 3))))),
        item("颜色", run=app.light_color_next, text=lambda: "%02x%02x%02x" % tuple(
            int(v * 255) for v in app.scene.light.color)),
        item("太阳方向", run=app.sun_next, text=lambda: "%02x%02x%02x" % tuple(
            int(v * 255) for v in app.scene.light.sun_direction)),
    ])

    roaming = Page("漫游", [
        item("放大", run=lambda: app.dolly(1.5)),
        item("缩小", run=lambda: app.dolly(-1.5)),
        item("左移", run=lambda: _strafe(app, -1.2)),
        item("右移", run=lambda: _strafe(app, 1.2)),
        item("环绕左", run=lambda: _orbit(app, 20)),
        item("环绕右", run=lambda: _orbit(app, -20)),
        item("适配选中", run=app.zoom_to_fit),
    ])

    def toggle_record():
        if app.recorder.recording:
            app.recorder.stop()
            app.menu.note(f"停止录制 {len(app.recorder.frames)} 帧", 0)
        else:
            app.recorder.start()
            app.menu.note("开始录制", 0)

    def toggle_play():
        if app.recorder.playing:
            app.recorder.playing = False
        else:
            app.recorder.play()

    recording = Page("记录", [
        item("录制 开/停", run=toggle_record,
             text=lambda: "录制中" if app.recorder.recording else f"{len(app.recorder.frames)} 帧"),
        item("播放 开/停", run=toggle_play,
             text=lambda: "播放中" if app.recorder.playing else "停止"),
        item("保存动画", run=app.save_animation, text=lambda: "record.webp"),
        item("截屏", run=lambda: app.pending_shot.append(True), text=lambda: "shot-xxx.png"),
    ])
    app.pending_shot = []
    return Menu([modelling, storage, editing, transform, lighting, roaming, recording])


def _strafe(app, metres):
    camera = app.ocean.camera
    camera.x += math.cos(camera.yaw) * metres
    camera.z -= math.sin(camera.yaw) * metres


def _orbit(app, degrees):
    app.ocean.camera.yaw = math.radians(degrees) + app.ocean.camera.yaw
