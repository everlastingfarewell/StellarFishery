"""Native Desktop Interactive Application for StellarFishery.

Launches a resizable 1280x720 desktop window powered by
`DesktopHighPrecisionRenderer` (M1 Optical Ocean + M2 High-Precision Sand +
M3 CSM/SSAO/ACES/Loop-Subdiv + M4 Cohesive Mid-Poly Assets) and wired to all
8 Computer Graphics assignment menu pages plus How to Fish gameplay.

Presentation Strategy:
- Automatically checks `wgpu.gpu.enumerate_adapters_sync()`.
- When a native swapchain backend (Vulkan / Metal / D3D12) is available,
  presents zero-copy directly through `rendercanvas.glfw` `wgpu` swapchain.
- When `wgpu` runs on headless OpenGL/EGL (e.g. Linux Wayland without an
  up-to-date Vulkan ICD), seamlessly presents through a native GLFW OpenGL 3.3
  Core fullscreen texture blit — zero `wgpuSurfaceConfigure` panics!
"""
import argparse
import ctypes
from ctypes import POINTER, byref, c_char_p, c_int, c_uint, c_void_p
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import wgpu

from . import overlay
from .desktop_hud import Instruments
from .app import App
from .desktop_renderer import (
    DesktopHighPrecisionRenderer,
    coastal_height,
    tropical_shore_x,
)
from .desktop_coast import CABIN_POSITION, CABIN_SCALE, PIER_DECK, PIER_START, coastal_sites
from .game import FisheryGame, SPECIES_INFO, WEAPONS


def _draw_desktop_corner_hint(img: Image.Image, text: str):
    """Draw the shortcut hint at the bottom-right of the desktop HUD."""
    w, h = img.size
    painter = ImageDraw.Draw(img)
    f = overlay.font(max(12, h // 56))
    box = painter.textbbox((0, 0), text, font=f)
    tw, th = box[2] - box[0], box[3] - box[1]
    pad_x, pad_y = 12, 6
    x1 = w - max(16, int(w * 0.025))
    x0 = max(12, x1 - tw - pad_x * 2)
    y1 = h - max(14, int(h * 0.022))
    y0 = y1 - th - pad_y * 2
    painter.rectangle((x0, y0, x1, y1), fill=(19, 36, 66, 216))
    painter.text((x0 + pad_x, y0 + pad_y - box[1]), text, font=f, fill=(210, 238, 242, 238))


def _has_native_wgpu_swapchain() -> bool:
    """Return True only when a native surface-presenting backend (Vulkan/Metal/D3D12) is loaded."""
    try:
        adapters = wgpu.gpu.enumerate_adapters_sync()
    except Exception:
        return False
    return any(a.info.get("backend_type") in ("Vulkan", "Metal", "D3D12") for a in adapters)


class _DesktopController:
    """Shared input, gameplay, 8-page CG menu, HUD & screenshot state machine."""

    def __init__(self, app: App, ren: DesktopHighPrecisionRenderer, shots_dir: Path):
        self.app = app
        self.ren = ren
        self.shots_dir = shots_dir
        self.keys = set()
        self.mouse_buttons = set()
        self.last_mouse = None
        self.show_stats = False
        self.panel = Instruments(self)
        self.help_open = False
        self.vel_y = 0.0
        self.grounded = True
        self.in_water = False
        self._jump_queued = False
        self.teleport_idx = 0
        self.water_debug_idx = 0
        self.shot_counter = 1
        self.fps_ema = 60.0
        self.prev_t = time.perf_counter()
        self.prev_cam_xz = (app.ocean.camera.x, app.ocean.camera.z)
        self._prev_cam_y = app.ocean.camera.height
        self._last_cam_h = app.ocean.camera.height
        self._last_foot_xz = (app.ocean.camera.x, app.ocean.camera.z)
        self._foot_side = 1.0
        self._last_hud_img = None

    def clear_inputs(self):
        """Release all tracked keys/mouse buttons (e.g. on Hyprland focus loss)."""
        self.panel.drag = None
        self.keys.clear()
        self.mouse_buttons.clear()
        self.last_mouse = None

    def toggle_help(self):
        self.panel.open(0)
        self.help_open = not self.help_open
        if self.help_open:
            self.keys.clear()
            self.mouse_buttons.clear()

    def notify(self, msg: str):
        self.app._now = time.monotonic()
        self.app.note(msg)

    def cycle_water_debug(self):
        self.water_debug_idx = (self.water_debug_idx + 1) % 4
        r = self.ren
        if self.water_debug_idx == 0:
            r.ssr_enabled = r.caustics_enabled = r.foam_enabled = True
            self.notify("水面光学: 全特效 (SSR+焦散+泡沫)")
        elif self.water_debug_idx == 1:
            r.ssr_enabled = False
            r.caustics_enabled = r.foam_enabled = True
            self.notify("水面对比: 关闭 SSR 屏幕空间反射")
        elif self.water_debug_idx == 2:
            r.ssr_enabled = True
            r.caustics_enabled = False
            r.foam_enabled = True
            self.notify("水面对比: 关闭 FFT 水底焦散")
        else:
            r.ssr_enabled = r.caustics_enabled = True
            r.foam_enabled = False
            self.notify("水面对比: 关闭雅可比/岸线泡沫")

    def teleport_next(self):
        self.teleport_to((self.teleport_idx + 1) % (5 if self.app.game.expanded_coast else 3))

    def teleport_to(self, destination):
        cam = self.app.ocean.camera
        self.teleport_idx = destination
        self.vel_y = 0.0
        if self.teleport_idx == 0:
            cam.x, cam.z, cam.yaw, cam.pitch = PIER_START + 4.6, -12.0, 1.30, -0.10
            cam.height = PIER_DECK + 1.55
            cam.max_height = max(cam.height, 2.0)
            self.in_water = False
            self.grounded = True
            self.notify("传送: 海岸沙滩与长栈桥 (观察拍浪与湿沙)")
        elif self.teleport_idx == 1:
            cabin_x, cabin_z = self.app.game.cabin_pos
            cam.x, cam.z, cam.yaw, cam.pitch = cabin_x + 8.2, cabin_z + 4.8, -2.05, -0.03
            cam.height = float(coastal_height(cam.x, cam.z)) + 1.55
            cam.max_height = max(cam.height, 2.5)
            self.in_water = False
            self.grounded = True
            self.notify("传送: 渔场营地与热带椰林")
        elif self.teleport_idx == 2:
            cam.x, cam.z, cam.yaw, cam.pitch = 13.5, -13.0, 0.35, 0.12
            cam.height = max(float(coastal_height(cam.x, cam.z)) + 0.55, -2.0)
            cam.max_height = 2.0
            self.in_water = True
            self.grounded = False
            self.notify("传送: 远海珊瑚礁与热带鱼群")
        else:
            middle = self.teleport_idx == 3
            cam.x, cam.z = (64.0, 12.0) if middle else (128.0, 12.0)
            cam.yaw, cam.pitch = 1.05, -0.16
            ground = float(coastal_height(cam.x, cam.z))
            cam.height = ground + (5.5 if middle else 3.4)
            cam.max_height = 2.0
            self.in_water = True
            self.grounded = False
            self.notify("传送: 大陆坡中层带" if middle else "传送: 深层带与海底边界")
        self.app.cam_state.initialized = False
        self.prev_cam_xz = (cam.x, cam.z)
        self._prev_cam_y = cam.height
        self._last_cam_h = cam.height

    def save_screenshot(self, clean: bool = True):
        self.shots_dir.mkdir(parents=True, exist_ok=True)
        path = self.shots_dir / f"desktop-{self.shot_counter:03d}.png"
        while path.exists():
            self.shot_counter += 1
            path = self.shots_dir / f"desktop-{self.shot_counter:03d}.png"
        prev_blur = self.ren.ui_blur
        if clean:
            self.ren.ui_blur = 0.0
            self.ren.upload_hud(
                Image.new("RGBA", (self.ren.width, self.ren.height), (0, 0, 0, 0)),
                key=("__clean_shot__", self.ren.width, self.ren.height),
            )
        img = self.ren.render_to_pil(
            self.app.ocean.camera, self.app.scene, game=self.app.game, dt=1.0 / 60.0,
            third_person=self.app.ocean.third_person, cam_state=self.app.cam_state,
            highlight_selected=(not clean) and (self.app.menu.open or self.app.placing is not None),
            show_light=(not clean) and (self.app.menu.open and self.app.menu.current_page.title == "光照"),
        )
        img.save(path)
        self.shot_counter += 1
        self.ren.ui_blur = prev_blur
        self.ren._hud_key = None
        self.notify(f"已保存高清截图: {path.name}")
        return path

    def drop_splash_ahead(self):
        cam = self.app.ocean.camera
        fx, fz = math.sin(cam.yaw), math.cos(cam.yaw)
        tx, tz = cam.x + fx * 4.5, cam.z + fz * 4.5
        self.ren.add_contact(tx, tz, 0.65, (0.0, -24.0, 0.0))
        self.notify("水面物理波纹冲击 (2D Wave PDE)")

    def toggle_third_person(self):
        self.app.ocean.third_person = not self.app.ocean.third_person
        self.app.moving_ocean.third_person = self.app.ocean.third_person
        self.app.cam_state.target_fov = 60.0
        if self.app.ocean.third_person and self.app.cam_state.boom_distance < 2.2:
            self.app.cam_state.boom_distance = 3.6
        self.notify("第三人称人物视角" if self.app.ocean.third_person else "第一人称人物视角")

    def select_weapon(self, wid: str):
        if not self.app.game.equipment_enabled:
            return
        now = time.monotonic()
        self.app._now = now
        if wid in self.app.game.unlocked:
            self.app.game.weapon = wid
            if wid != "rod":
                self.app.game.last_gun = wid
            self.notify(f"切换装备: {WEAPONS[wid]['name']}")
        else:
            cost = WEAPONS[wid]["cost"]
            self.notify(f"{WEAPONS[wid]['name']} 尚未解锁 (需 {cost} 金币，在菜单[渔场]页解锁)")

    # -- Unified Input Handlers (called by BOTH GLFW-GL and rendercanvas) --
    def on_key(self, key_name: str, pressed: bool, ctrl_held: bool = False):
        k = key_name.lower()
        self.app._now = time.monotonic()
        if not pressed:
            self.keys.discard(k)
            return

        is_repeat = k in self.keys
        self.keys.add(k)
        is_ctrl = ctrl_held or ("control" in self.keys)

        # Keep the existing help shortcut as an alias.
        if not is_repeat and k == "h" and is_ctrl:
            self.toggle_help()
            return

        # While Help modal is open, Esc/Backspace closes it and other movement keys are swallowed
        if self.help_open:
            if not is_repeat and k in ("escape", "backspace"):
                self.help_open = False
            return

        if not is_ctrl and not self.app.has_overlay() and len(k) == 1 and k in "123456789":
            if not is_repeat:
                self.panel.open(0 if self.panel.page == int(k) else int(k))
            return
        if self.panel.page and k in ("escape", "backspace", "m", "enter"):
            self.panel.open(0)
            if k in ("escape", "backspace"):
                return
        showcase_key = k
        if not is_repeat:
            if showcase_key == "f2":
                name = self.ren.cycle_sea_preset()
                self.notify(f"海况频谱 (64x64 FFT): {name}"); return
            if showcase_key == "f3":
                lvl = self.ren.cycle_subdiv()
                self.notify(f"Loop 细分曲面等级: L{lvl}"); return
            if showcase_key == "f4":
                self.ren.ssao_enabled = not self.ren.ssao_enabled
                self.notify("SSAO 环境光遮蔽: 开" if self.ren.ssao_enabled else "SSAO 环境光遮蔽: 关"); return
            if showcase_key == "f5":
                self.ren.csm_enabled = not self.ren.csm_enabled
                self.notify("双级联 CSM 软阴影: 开" if self.ren.csm_enabled else "CSM 实时阴影: 关"); return
            if showcase_key == "f6":
                self.cycle_water_debug(); return
            if showcase_key == "f7":
                self.teleport_next(); return
            if showcase_key == "f8":
                self.save_screenshot(clean=True); return
            if showcase_key == "f9":
                if self.ren.supports_wireframe:
                    self.ren.wireframe = not self.ren.wireframe
                    self.notify("线框调试视图: 开" if self.ren.wireframe else "线框调试视图: 关")
                else:
                    self.notify("当前驱动不支持线框填充")
                return
            if k == "0" and not is_ctrl:
                self.show_stats = not self.show_stats
                return

        # Active menu / modal widget navigation (allows key repeat for arrow scrolling!)
        if self.app.has_overlay():
            nav_map = {
                "arrowup": "up", "arrowdown": "down",
                "arrowleft": "left", "arrowright": "right",
                "w": "up", "s": "down", "a": "left", "d": "right",
                "enter": "a", " ": "a",
                "escape": "x", "backspace": "x",
                "m": "x",
                "q": "l1", "e": "r1",
                "y": "y",
            }
            btn = nav_map.get(k)
            if btn:
                self.app.handle_action(btn, self.app._now)
            return

        # Object placement mode
        if self.app.placing is not None:
            if not is_repeat:
                if k in ("enter", " "):
                    self.app.placement_confirm()
                elif k in ("escape", "backspace", "x"):
                    self.app.placement_cancel()
            return

        if is_repeat:
            return

        # Roaming & gameplay hotkeys
        if k == " ":
            self._jump_queued = True
        elif k in ("m", "enter"):
            self.app.handle_action("a", self.app._now)
        elif k in ("v", "tab"):
            self.toggle_third_person()
        elif k == "f" and self.app.game.equipment_enabled:
            self.app.interact_or_switch()
        elif is_ctrl and k in ("1", "2", "3", "4") and self.app.game.equipment_enabled:
            self.select_weapon(("rod", "harpoon", "scatter", "shock")[int(k)-1])
        elif k == "k":
            self.drop_splash_ahead()
        elif k == "escape":
            if self.app.game.fishing.state == "qte":
                self.app.game.cancel_fishing(self.app._now)
            else:
                self.toggle_help()
                self.keys.add(k)

    def on_mouse_button(self, button: int, pressed: bool, x: float, y: float):
        """button: 1=left, 2=right, 3=middle."""
        self.app._now = time.monotonic()
        self.last_mouse = (x, y)
        if not pressed and button == 1:
            self.panel.drag = None
        if pressed and self.panel.page and not self.app.has_overlay():
            if button == 1 and self.panel.press(x, y):
                return
        if self.help_open:
            if not pressed:
                self.mouse_buttons.discard(button)
            return
        if pressed:
            self.mouse_buttons.add(button)
            if not self.app.has_overlay() and self.app.placing is None:
                if button == 1:
                    if self.app.game.equipment_enabled and self.app.game.enabled and self.app.game.fishing.state != "qte":
                        self.app.game.primary_action(
                            self.app.ocean.camera, self.ren.sim_time, self.app._now, aim_offset=0.0
                        )
                elif button == 3:
                    self.drop_splash_ahead()
        else:
            self.mouse_buttons.discard(button)

    def on_mouse_move(self, x: float, y: float):
        if self.panel.drag is not None:
            self.panel.move(x)
            self.last_mouse = (x, y)
            return
        if self.last_mouse is not None and (2 in self.mouse_buttons) and not self.app.has_overlay() and not self.help_open:
            dx = x - self.last_mouse[0]
            dy = y - self.last_mouse[1]
            cam = self.app.ocean.camera
            cam.yaw = (cam.yaw + dx * 0.0045 + math.pi) % math.tau - math.pi
            cam.pitch = float(np.clip(cam.pitch - dy * 0.0042, -1.18, 1.18))
        self.last_mouse = (x, y)

    def on_scroll(self, dy: float):
        if not self.app.has_overlay() and not self.help_open and abs(dy) > 1e-4:
            step = 1.0 if dy > 0 else -1.0
            if self.panel.page and self.last_mouse and self.panel.scroll(*self.last_mouse, int(step)):
                return
            self.app.adjust_zoom(step)

    # -- Per-Frame Simulation & HUD Preparation --
    def step_frame(self):
        now = time.perf_counter()
        elapsed = max(0.0, now - self.prev_t)
        dt = min(max(elapsed, 1e-4), .05)
        # The day keeps real time even when the physics step has to be capped.
        self.app.game.clock.elapsed += elapsed * self.panel.rate
        self.app.game.clock.illuminate(self.app.scene.light)
        level = self.app.game.sea_level
        self.prev_t = now
        self.fps_ema = self.fps_ema * 0.92 + (1.0 / max(elapsed, 1e-4)) * 0.08
        mono = time.monotonic()
        self.app._now = mono
        self.app.fps = self.fps_ema
        self.app.menu.tick(mono)

        # Smoothly animate frosted-glass backdrop blur when Help modal opens/closes
        target_blur = 1.0 if self.help_open else 0.0
        self.ren.ui_blur += (target_blur - self.ren.ui_blur) * min(1.0, dt * 11.0)
        if abs(self.ren.ui_blur - target_blur) < 0.004:
            self.ren.ui_blur = target_blur

        cam = self.app.ocean.camera
        keys = self.keys
        lx = (int("d" in keys) - int("a" in keys)) * 32760
        ly = (int("s" in keys) - int("w" in keys)) * 32760
        rx = (int("arrowright" in keys) - int("arrowleft" in keys)) * 28000
        ry = (int("arrowdown" in keys) - int("arrowup" in keys)) * 24000
        axes = [lx, ly, rx, ry]

        # Detect external teleports (e.g., menu goto_camp / goto_reef / zoom_to_fit / reset_view)
        if abs(cam.height - self._last_cam_h) > 0.12:
            self._last_cam_h = cam.height
            self._prev_cam_y = cam.height
            self.vel_y = 0.0
            g_ext = float(coastal_height(cam.x, cam.z))
            self.in_water = (level-g_ext >= 0.65) and (cam.height <= level + 0.85)
            self.grounded = not self.in_water

        swim_input_pitch = None
        if self.help_open:
            self._jump_queued = False
        elif self.app.placing is not None:
            self._jump_queued = False
            self.app.placement_step(axes, dt)
        elif not self.app.has_overlay():
            if self.app.game.fishing.state == "qte":
                self._jump_queued = False
                # Ergonomic PC QTE: Hold Left Mouse or S/Down to pull; W/Up to release tension
                pull_val = 0
                if (1 in self.mouse_buttons) or ("s" in keys) or ("arrowdown" in keys):
                    pull_val = 29000
                elif ("w" in keys) or ("arrowup" in keys):
                    pull_val = -26000
                qte_axes = [0, pull_val, 0, pull_val]
                self.app.game.update_fishing_qte(qte_axes, dt, self.ren.sim_time, cam, mono)
            else:
                if rx != 0 or ry != 0:
                    cam.yaw = (cam.yaw + (rx / 32767.0) * 1.9 * dt + math.pi) % math.tau - math.pi
                    cam.pitch = float(np.clip(cam.pitch - (ry / 32767.0) * 1.4 * dt, -1.18, 1.18))

                old_x, old_y, old_z = cam.x, cam.height, cam.z
                fwd_in = int("w" in keys) - int("s" in keys)
                str_in = int("d" in keys) - int("a" in keys)
                sy, cy = math.sin(cam.yaw), math.cos(cam.yaw)
                ground_now = float(coastal_height(old_x, old_z))
                water_depth_now = level - ground_now

                # Check transitions between walking/standing and swimming in water
                if self.in_water:
                    if water_depth_now < 0.48:
                        self.in_water = False
                        self.vel_y = 0.0
                else:
                    if water_depth_now >= 0.65 and old_y <= level + 0.82:
                        self.in_water = True
                        self.grounded = False
                        self.ren.plunge(old_x, old_z, -self.vel_y)
                        self.vel_y = max(-2.2, self.vel_y * 0.25)
                        self.app.game._spawn_splash(old_x, level + 0.08, old_z, count=14, color=(0.88, 0.96, 1.0))

                if self.in_water:
                    # TRUE 3D VIEW-ORIENTED SWIMMING:
                    # WASD moves along the 3D camera basis (looking up + W swims UP; looking down + W dives DOWN!)
                    sp, cp = math.sin(cam.pitch), math.cos(cam.pitch)
                    vx = fwd_in * (sy * cp) + str_in * cy
                    vy = fwd_in * sp
                    vz = fwd_in * (cy * cp) - str_in * sy
                    vlen = math.sqrt(vx * vx + vy * vy + vz * vz)
                    if vlen > 1e-4:
                        vx, vy, vz = vx / vlen, vy / vlen, vz / vlen
                        swim_input_pitch = math.atan2(vy, max(math.hypot(vx, vz), 1e-4))
                    swim_spd = 5.4 if "shift" in keys else 3.8
                    dx = vx * swim_spd * dt
                    dz = vz * swim_spd * dt
                    dy = vy * swim_spd * dt

                    # Space in water: natural upward water-treading stroke toward the surface (never flies!)
                    if " " in keys:
                        if old_y < level + 0.48:
                            dy += 2.6 * dt
                            if swim_input_pitch is None:
                                swim_input_pitch = 0.65
                        elif self._jump_queued:
                            # Small realistic push-up at surface (helps climb onto low shore/pier edge)
                            self.vel_y = 4.6
                    self._jump_queued = False

                    # Fluid drag on residual plunge velocity + realistic waterline surface ceiling
                    self.vel_y *= math.exp(-5.5 * dt)
                    prop_y = old_y + dy + self.vel_y * dt
                    surface_cap = level + (0.56 if self.vel_y <= 0.4 else 1.25)
                    if prop_y > surface_cap:
                        prop_y = surface_cap
                        if self.vel_y > 0.0:
                            self.vel_y = 0.0

                    nx, ny, nz, _, sup_y = self.app.game.resolve_move_3d(
                        old_x, old_y, old_z, old_x + dx, prop_y, old_z + dz,
                        scene=self.app.scene, radius=0.38, eye_height=1.55,
                        head_clearance=0.22, max_step=0.0, swimming=True,
                    )
                    cam.x, cam.height, cam.z = nx, ny, nz
                    self.grounded = False
                    # Walking smoothly onto dry beach exits swim into upright walk
                    if level - float(coastal_height(nx, nz)) < 0.48:
                        self.in_water = False
                        cam.height = max(cam.height, float(coastal_height(nx, nz)) + 1.55)
                        self.grounded = True
                        self.vel_y = 0.0
                    # If player hopped onto a pier/rock deck above water
                    elif sup_y >= 0.15 and ny >= sup_y + 1.05:
                        self.in_water = False
                        cam.height = sup_y + 1.55
                        self.grounded = True
                        self.vel_y = 0.0
                else:
                    # REALISTIC LAND / PIER / ROCK WALKING PHYSICS: Gravity + Jump (zero flying!)
                    vx = fwd_in * sy + str_in * cy
                    vz = fwd_in * cy - str_in * sy
                    hlen = math.hypot(vx, vz)
                    if hlen > 1e-4:
                        vx, vz = vx / hlen, vz / hlen
                    walk_spd = 7.2 if "shift" in keys else 4.8
                    prop_x = old_x + vx * walk_spd * dt
                    prop_z = old_z + vz * walk_spd * dt

                    if self._jump_queued and self.grounded:
                        self.vel_y = 6.4
                        self.grounded = False
                    self._jump_queued = False

                    was_grounded = self.grounded
                    self.vel_y = max(-22.0, self.vel_y - 17.5 * dt)
                    prop_y = old_y + self.vel_y * dt

                    nx, ny, nz, grounded, sup_y = self.app.game.resolve_move_3d(
                        old_x, old_y, old_z, prop_x, prop_y, prop_z,
                        scene=self.app.scene, radius=0.38, eye_height=1.55,
                        head_clearance=0.24, max_step=0.48, swimming=False,
                    )

                    # Keep walking smoothly glued down gentle beach slopes & stairs without micro-bouncing
                    if was_grounded and self.vel_y <= 0.0 and not grounded:
                        drop = ny - (sup_y + 1.55)
                        if 0.0 < drop <= 0.36:
                            ny = sup_y + 1.55
                            grounded = True

                    # Ceiling bump check while jumping
                    if ny < prop_y - 1e-3 and self.vel_y > 0.0:
                        self.vel_y = 0.0
                    # Detect first foot contact, including a landing in ankle-deep water.
                    entered = old_y > level + 1.55 >= ny and sup_y < level and self.vel_y < -1.
                    if entered:
                        self.ren.plunge(nx, nz, -self.vel_y)
                        self.app.game._spawn_splash(nx, level + .08, nz, count=18, color=(.88, .96, 1.))
                    if grounded:
                        self.vel_y = 0.0

                    cam.x, cam.height, cam.z = nx, ny, nz
                    self.grounded = grounded

                    # Seamless plunge into sea when walking down the wet shore or jumping off the pier!
                    g_new = float(coastal_height(nx, nz))
                    if level - g_new >= 0.65 and sup_y < level - .55 and cam.height <= level + 1.05:
                        self.in_water = True
                        self.grounded = False
                        cam.height = min(cam.height, level + 0.56)
                        self.vel_y = max(-2.5, self.vel_y * 0.25)

                    # Stamp physical footprints into soft beach sand while walking on sand!
                    if grounded and not self.in_water and level - 0.10 <= g_new <= 2.40 and abs(sup_y - g_new) < 0.14:
                        step_d = math.hypot(nx - self._last_foot_xz[0], nz - self._last_foot_xz[1])
                        if step_d >= 0.58:
                            self._last_foot_xz = (nx, nz)
                            self._foot_side = -self._foot_side
                            fx = nx + cy * 0.16 * self._foot_side
                            fz = nz - sy * 0.16 * self._foot_side
                            if hasattr(self.ren, "add_footprint"):
                                self.ren.add_footprint(fx, fz)

                cam.max_height = max(cam.height, 2.0)
                self._last_cam_h = cam.height

        # Update smooth 1st/3rd person camera & locomotion state (with full 3D swim pitch!)
        move_dx = cam.x - self.prev_cam_xz[0]
        move_dz = cam.z - self.prev_cam_xz[1]
        move_dy = cam.height - self._prev_cam_y
        self.prev_cam_xz = (cam.x, cam.z)
        self._prev_cam_y = cam.height
        aim_lock = (self.app.game.fishing.state != "idle") or (2 in self.mouse_buttons)
        self.app.cam_state.update(
            cam, self.app.ocean.third_person, dt, coastal_height, move_dx, move_dz,
            aim_lock=aim_lock, move_dy=move_dy, swim_input_pitch=swim_input_pitch, sea_level=level,
        )

        # Advance 3D fish, projectiles, ripples, splashes & fishing state machine!
        if self.app.game.enabled:
            self.app.game.wave_depth = getattr(self.ren, "wave_depth", self.app.game.wave_depth)
            self.app.game.step(dt, self.ren.sim_time, mono, player_cam=cam, cam_state=self.app.cam_state)

        # Surface contextual banner or station interact prompt (rewriting handheld labels for desktop)
        if not self.help_open and not self.app.has_overlay():
            if self.app.placing is not None:
                self.app.menu.note("WASD 左右/上下  |  方向键 旋转/前后  |  Enter 确认  |  Esc 取消", 0.0)
            elif self.app.game.banner_text and mono <= self.app.game.banner_until:
                msg = self.app.game.banner_text.replace("按 B", "左键").replace("按 X", "按 F")
                self.app.menu.note(msg, mono)
            elif not self.app.menu.message and self.app.game.equipment_enabled:
                _, prompt = self.app.game.nearby_station(cam)
                if prompt:
                    self.app.menu.note(prompt.replace("按 X", "按 F"), mono)

        # Handle deferred clean screenshot requested from menu page [记录]
        if self.app.pending_shot:
            self.app.pending_shot.clear()
            self.save_screenshot(clean=True)

        self._update_hud_texture()
        return dt

    def _update_hud_texture(self):
        w, h = self.ren.width, self.ren.height
        sea_name = f"{self.ren.weather} {self.ren.wind_speed:.1f} m/s"
        time_name = self.app.game.clock.label()
        rec_tag = " [REC]" if self.app.recorder.recording else (" [PLAY]" if self.app.recorder.playing else "")

        # Desktop control guide over the blurred game view.
        if self.help_open:
            status_line = (
                f"当前状态: {self.ren.backend_name} | {time_name} | {sea_name} | "
                f"Loop细分:L{self.ren.subdiv_level} | CSM:{'开' if self.ren.csm_enabled else '关'} "
                f"SSAO:{'开' if self.ren.ssao_enabled else '关'} | "
                f"SSR:{'开' if self.ren.ssr_enabled else '关'} 焦散:{'开' if self.ren.caustics_enabled else '关'} "
                f"泡沫:{'开' if self.ren.foam_enabled else '关'}"
            )
            hud_key = ("help_modal", w, h, status_line)
            if hud_key == self.ren._hud_key:
                return
            layer = overlay.draw_help_modal(w, h, status_text=status_line)
            self._last_hud_img = layer
            self.ren.upload_hud(layer, key=hud_key)
            return

        # Keep detailed graphics flags in the control guide.
        hud_top = f"{self.fps_ema:4.0f} fps{rec_tag} · {time_name} · {sea_name}" if self.show_stats else ""
        game_hud = self.app.game_hud_text()
        show_xhair = (
            self.app.game.equipment_enabled
            and not self.app.has_overlay()
            and (self.app.placing is None)
            and (not self.app.ocean.third_person)
            and (self.app.game.fishing.state != "qte")
        )
        modal_key = (
            self.app.keyboard.active, getattr(self.app.keyboard, "text", ""), tuple(getattr(self.app.keyboard, "pointer", ())),
            self.app.keypad.active, getattr(self.app.keypad, "text", ""), tuple(getattr(self.app.keypad, "pointer", ())),
            self.app.choice.active, getattr(self.app.choice, "index", 0),
            self.app.browser.active, getattr(self.app.browser, "index", 0), str(getattr(self.app.browser, "path", "")),
        )
        hud_key = (
            overlay.state_key(self.app.menu, hud_top, w, h, game_hud, show_xhair),
            self.app.game.fishing.state,
            round(self.app.game.fishing.tension, 2),
            round(self.app.game.fishing.progress, 2),
            round(self.app.game.fishing.hand_pull, 1),
            self.app.game.fishing.fish_thrashing,
            modal_key, self.panel.page, self.panel.drag, self.panel.controls(),
            (time_name, sea_name) if self.panel.page else None,
            round(self.app.game.sea_level, 2) if self.panel.page == 1 else None,
        )
        if hud_key == self.ren._hud_key:
            return

        layer = overlay.draw(
            self.app.menu, w, h, "", crosshair=show_xhair
        ).copy()
        if not self.app.has_overlay():
            self.panel.draw(layer, game_hud, hud_top)

        # Composite fishing QTE tension bar (with PC key prompts!)
        if self.app.game.enabled and self.app.game.fishing.state == "qte" and not self.app.has_overlay():
            sp_name = SPECIES_INFO[self.app.game.fishing.hooked_species]["name"]
            qte_img = overlay.draw_fishing_qte(self.app.game.fishing, sp_name, w, h, desktop=True)
            layer = Image.alpha_composite(layer, qte_img)
        elif not self.panel.page and not self.app.has_overlay() and not self.app.menu.message:
            _draw_desktop_corner_hint(layer, "1–9 面板  ·  M 菜单  ·  Esc 操作说明")

        # Composite active modal dialogs (rename keyboard, numeric keypad, color/NURBS choice, OBJ browser)
        if self.app.keyboard.active:
            layer = Image.alpha_composite(layer, overlay.draw_keyboard(self.app.keyboard, w, h))
        if self.app.keypad.active:
            layer = Image.alpha_composite(layer, overlay.draw_keyboard(self.app.keypad, w, h))
        if self.app.choice.active:
            layer = Image.alpha_composite(layer, overlay.draw_choice(self.app.choice, w, h))
        if self.app.browser.active:
            layer = Image.alpha_composite(layer, overlay.draw_browser(self.app.browser, w, h))

        self._last_hud_img = layer
        self.ren.upload_hud(layer, key=hud_key)


# --------------------------------------------------------------------------
# Native GLFW + OpenGL 3.3 Core Blit Presenter (Wayland + X11 + Win + Mac)
# --------------------------------------------------------------------------
class _GlfwGlBlitter:
    """Zero-dependency OpenGL 3.3 Core fullscreen quad presenter on a native GLFW window."""

    def __init__(self, width: int, height: int, title: str):
        import glfw
        self.glfw = glfw
        if not glfw.init():
            raise RuntimeError("glfw.init() failed")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
        self.win = glfw.create_window(width, height, title, None, None)
        if not self.win:
            glfw.terminate()
            raise RuntimeError("glfw.create_window() failed")
        glfw.make_context_current(self.win)
        # Swap interval 0 avoids Wayland/Hyprland eglSwapBuffers blocking on wl_surface.frame
        # when the window is hidden on another workspace or covered by another app!
        glfw.swap_interval(0)

        def _fn(name, restype, *argtypes):
            addr = glfw.get_proc_address(name)
            if not addr:
                raise RuntimeError(f"Missing OpenGL function {name}")
            return ctypes.CFUNCTYPE(restype, *argtypes)(addr)

        self.glViewport = _fn("glViewport", None, c_int, c_int, c_int, c_int)
        glCreateShader = _fn("glCreateShader", c_uint, c_uint)
        glShaderSource = _fn("glShaderSource", None, c_uint, c_int, POINTER(c_char_p), POINTER(c_int))
        glCompileShader = _fn("glCompileShader", None, c_uint)
        glCreateProgram = _fn("glCreateProgram", c_uint)
        glAttachShader = _fn("glAttachShader", None, c_uint, c_uint)
        glLinkProgram = _fn("glLinkProgram", None, c_uint)
        self.glUseProgram = _fn("glUseProgram", None, c_uint)
        glGenVertexArrays = _fn("glGenVertexArrays", None, c_int, POINTER(c_uint))
        self.glBindVertexArray = _fn("glBindVertexArray", None, c_uint)
        glGenTextures = _fn("glGenTextures", None, c_int, POINTER(c_uint))
        self.glBindTexture = _fn("glBindTexture", None, c_uint, c_uint)
        glTexParameteri = _fn("glTexParameteri", None, c_uint, c_uint, c_int)
        self.glTexImage2D = _fn("glTexImage2D", None, c_uint, c_int, c_int, c_int, c_int, c_int, c_uint, c_uint, c_void_p)
        self.glTexSubImage2D = _fn("glTexSubImage2D", None, c_uint, c_int, c_int, c_int, c_int, c_int, c_uint, c_uint, c_void_p)
        self.glPixelStorei = _fn("glPixelStorei", None, c_uint, c_int)
        self.glDrawArrays = _fn("glDrawArrays", None, c_uint, c_int, c_int)

        vs = b"""#version 330 core
out vec2 uv;
void main() {
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    gl_Position = vec4(p, 0.0, 1.0);
}"""
        fs = b"""#version 330 core
in vec2 uv;
out vec4 col;
uniform sampler2D tex;
void main() { col = texture(tex, uv); }"""

        def _compile(kind, src):
            sh = glCreateShader(kind)
            ptr = c_char_p(src)
            glShaderSource(sh, 1, byref(ptr), None)
            glCompileShader(sh)
            return sh

        self.prog = glCreateProgram()
        glAttachShader(self.prog, _compile(0x8B31, vs))
        glAttachShader(self.prog, _compile(0x8B30, fs))
        glLinkProgram(self.prog)

        vao = c_uint(0)
        glGenVertexArrays(1, byref(vao))
        self.vao = vao.value
        tex = c_uint(0)
        glGenTextures(1, byref(tex))
        self.tex = tex.value
        self.glBindTexture(0x0DE1, self.tex)
        glTexParameteri(0x0DE1, 0x2801, 0x2601)  # GL_LINEAR
        glTexParameteri(0x0DE1, 0x2800, 0x2601)
        glTexParameteri(0x0DE1, 0x2802, 0x812F)  # GL_CLAMP_TO_EDGE
        glTexParameteri(0x0DE1, 0x2803, 0x812F)
        self.tex_size = (0, 0)

    def present(self, rgba: np.ndarray):
        self.glfw.make_context_current(self.win)
        h, w, _ = rgba.shape
        fbw, fbh = self.glfw.get_framebuffer_size(self.win)
        if fbw <= 0 or fbh <= 0:
            return
        self.glViewport(0, 0, fbw, fbh)
        self.glBindVertexArray(self.vao)
        self.glBindTexture(0x0DE1, self.tex)
        self.glPixelStorei(0x0CF5, 1)  # GL_UNPACK_ALIGNMENT = 1
        if self.tex_size != (w, h):
            self.glTexImage2D(0x0DE1, 0, 0x8058, w, h, 0, 0x1908, 0x1401, rgba.ctypes.data)
            self.tex_size = (w, h)
        else:
            self.glTexSubImage2D(0x0DE1, 0, 0, 0, w, h, 0x1908, 0x1401, rgba.ctypes.data)
        self.glUseProgram(self.prog)
        self.glDrawArrays(0x0004, 0, 3)
        self.glfw.swap_buffers(self.win)

    def close(self):
        self.glfw.destroy_window(self.win)
        self.glfw.terminate()


def _glfw_key_to_name(glfw_mod, key: int) -> str:
    """Translate GLFW key constants to canonical lowercase key names."""
    if glfw_mod.KEY_A <= key <= glfw_mod.KEY_Z:
        return chr(ord("a") + (key - glfw_mod.KEY_A))
    if glfw_mod.KEY_0 <= key <= glfw_mod.KEY_9:
        return chr(ord("0") + (key - glfw_mod.KEY_0))
    if glfw_mod.KEY_F1 <= key <= glfw_mod.KEY_F12:
        return f"f{key - glfw_mod.KEY_F1 + 1}"
    table = {
        glfw_mod.KEY_SPACE: " ",
        glfw_mod.KEY_ENTER: "enter",
        glfw_mod.KEY_KP_ENTER: "enter",
        glfw_mod.KEY_ESCAPE: "escape",
        glfw_mod.KEY_BACKSPACE: "backspace",
        glfw_mod.KEY_TAB: "tab",
        glfw_mod.KEY_UP: "arrowup",
        glfw_mod.KEY_DOWN: "arrowdown",
        glfw_mod.KEY_LEFT: "arrowleft",
        glfw_mod.KEY_RIGHT: "arrowright",
        glfw_mod.KEY_LEFT_SHIFT: "shift",
        glfw_mod.KEY_RIGHT_SHIFT: "shift",
        glfw_mod.KEY_LEFT_CONTROL: "control",
        glfw_mod.KEY_RIGHT_CONTROL: "control",
    }
    return table.get(key, "")


def _init_app_state(width: int, height: int, shots_dir: Path, *, equipment_enabled=False) -> App:
    # Temporarily park all gear and trading on desktop, keeping ecology and contact physics live.
    game = FisheryGame(coastal_height, equipment_enabled=equipment_enabled)
    game.rocks, game.forest, game.corals, game.habitats = coastal_sites(tropical_shore_x, coastal_height)
    game.populate_coast(tropical_shore_x)
    app = App(width=width, height=height, app_dir=shots_dir, game=game)
    app.game.clock.illuminate(app.scene.light)
    app.game.cabin_pos = CABIN_POSITION
    app.game.cabin_scale = CABIN_SCALE
    app.game.grill_pos = (-23.5, -7.8)
    app.game.crate_pos = (-24.5, -13.0)
    app.game.board_pos = (-24.0, -5.2)
    cam = app.ocean.camera
    cam.x, cam.z = PIER_START + 4.6, -12.0
    cam.height = PIER_DECK + 1.55
    cam.yaw, cam.pitch = 1.30, -0.10
    cam.look_offset = 0.0
    cam.max_height = max(cam.height, 2.0)
    cam.constrain()
    return app


def _run_glfw_gl_loop(args, shots_dir: Path):
    import glfw
    title = "StellarFishery | Desktop High-Precision Ocean & Coastal CG"
    blitter = _GlfwGlBlitter(args.width, args.height, title)
    app = _init_app_state(args.width, args.height, shots_dir)
    ren = DesktopHighPrecisionRenderer(args.width, args.height, canvas=None)
    ctrl = _DesktopController(app, ren, shots_dir)
    print(f"[StellarFishery Desktop] Backend: {ren.backend_name} ({ren.device_name}) "
          f"| Present: GLFW OpenGL 3.3 Blit @ {args.width}x{args.height}")

    win = blitter.win
    win_focused = [bool(glfw.get_window_attrib(win, glfw.FOCUSED))]
    win_iconified = [bool(glfw.get_window_attrib(win, glfw.ICONIFIED))]
    needs_redraw = [True]

    def _on_key(_w, key, _sc, action, mods):
        name = _glfw_key_to_name(glfw, key)
        if not name:
            return
        ctrl_held = bool(mods & glfw.MOD_CONTROL)
        if action == glfw.PRESS:
            ctrl.on_key(name, True, ctrl_held=ctrl_held)
        elif action == glfw.REPEAT:
            if app.has_overlay():
                ctrl.on_key(name, True, ctrl_held=ctrl_held)
        elif action == glfw.RELEASE:
            ctrl.on_key(name, False, ctrl_held=ctrl_held)

    def _on_mouse_btn(_w, btn, action, _mods):
        bmap = {glfw.MOUSE_BUTTON_LEFT: 1, glfw.MOUSE_BUTTON_RIGHT: 2, glfw.MOUSE_BUTTON_MIDDLE: 3}
        mb = bmap.get(btn)
        if mb is not None:
            cx, cy = glfw.get_cursor_pos(win)
            width, height = glfw.get_window_size(win)
            ctrl.on_mouse_button(mb, action == glfw.PRESS,
                                 cx * ren.width / max(width, 1), cy * ren.height / max(height, 1))

    def _on_cursor(_w, x, y):
        width, height = glfw.get_window_size(win)
        ctrl.on_mouse_move(x * ren.width / max(width, 1), y * ren.height / max(height, 1))

    def _on_scroll(_w, _dx, dy):
        ctrl.on_scroll(dy)

    def _on_focus(_w, focused):
        win_focused[0] = bool(focused)
        if not focused:
            ctrl.clear_inputs()
        else:
            ctrl.prev_t = time.perf_counter()
            needs_redraw[0] = True

    def _on_iconify(_w, iconified):
        win_iconified[0] = bool(iconified)
        if iconified:
            ctrl.clear_inputs()
        else:
            ctrl.prev_t = time.perf_counter()
            needs_redraw[0] = True

    def _on_refresh(_w):
        needs_redraw[0] = True

    def _on_fb_size(_w, _fbw, _fbh):
        needs_redraw[0] = True

    glfw.set_key_callback(win, _on_key)
    glfw.set_mouse_button_callback(win, _on_mouse_btn)
    glfw.set_cursor_pos_callback(win, _on_cursor)
    glfw.set_scroll_callback(win, _on_scroll)
    glfw.set_window_focus_callback(win, _on_focus)
    glfw.set_window_iconify_callback(win, _on_iconify)
    glfw.set_window_refresh_callback(win, _on_refresh)
    glfw.set_framebuffer_size_callback(win, _on_fb_size)

    frame_count = 0
    frame_budget = 1.0 / 60.0
    try:
        while not glfw.window_should_close(win):
            # When unfocused or minimized on Wayland/Hyprland, stay responsive to compositor pings
            # via wait_events_timeout without stalling in eglSwapBuffers or burning background GPU!
            if (args.smoke_frames == 0 and not args.no_pause_unfocused
                    and (win_iconified[0] or not win_focused[0])):
                if not needs_redraw[0] or win_iconified[0]:
                    glfw.wait_events_timeout(0.05)
                    ctrl.prev_t = time.perf_counter()
                    continue
                needs_redraw[0] = False

            t_start = time.perf_counter()
            glfw.poll_events()
            lw, lh = glfw.get_window_size(win)
            if lw >= 160 and lh >= 120:
                # Cap internal render resolution at logical window size (prevents 4K slowdowns on HiDPI)
                rw = min(lw, 1920)
                rh = min(lh, 1080)
                if rw != ren.width or rh != ren.height:
                    ren.resize(rw, rh)
                    app.display_size = (rw, rh)

            dt = ctrl.step_frame()
            if app.recorder.playing and app.recorder.frames:
                pb = app.recorder.next_frame(None).resize((ren.width, ren.height), Image.Resampling.BILINEAR).convert("RGBA")
                if ctrl._last_hud_img is not None and ctrl._last_hud_img.size == pb.size:
                    pb = Image.alpha_composite(pb, ctrl._last_hud_img)
                rgba = np.ascontiguousarray(np.asarray(pb, dtype=np.uint8))
            else:
                rgba = ren.render_rgba_pipelined(
                    app.ocean.camera, app.scene, game=app.game, dt=dt,
                    third_person=app.ocean.third_person, cam_state=app.cam_state,
                    highlight_selected=app.menu.open or app.placing is not None,
                    show_light=app.menu.open and app.menu.current_page.title == "光照",
                )
                if app.recorder.recording:
                    app.recorder.capture(
                        Image.fromarray(rgba[:, :, :3], mode="RGB").resize((320, 180), Image.Resampling.BILINEAR),
                        app._now,
                    )
            blitter.present(rgba)
            frame_count += 1
            if args.smoke_frames > 0 and frame_count >= args.smoke_frames:
                break
            elapsed = time.perf_counter() - t_start
            if elapsed < frame_budget:
                time.sleep(frame_budget - elapsed)
    except KeyboardInterrupt:
        pass
    finally:
        blitter.close()


def _run_native_wgpu_loop(args, shots_dir: Path):
    from rendercanvas.glfw import RenderCanvas, loop
    canvas = RenderCanvas(
        size=(args.width, args.height),
        title="StellarFishery | Desktop High-Precision Ocean & Coastal CG",
        update_mode="continuous",
    )
    app = _init_app_state(args.width, args.height, shots_dir)
    ren = DesktopHighPrecisionRenderer(args.width, args.height, canvas=canvas)
    ctrl = _DesktopController(app, ren, shots_dir)
    print(f"[StellarFishery Desktop] Backend: {ren.backend_name} ({ren.device_name}) "
          f"| Present: Native Zero-Copy WGPU Swapchain @ {args.width}x{args.height}")

    @canvas.add_event_handler("key_down", "key_up", "pointer_down", "pointer_up", "pointer_move", "wheel", "resize")
    def on_event(ev):
        et = ev["event_type"]
        if et.startswith("pointer"):
            lw, lh = canvas.get_logical_size()
            x = ev["x"] * ren.width / max(1, lw)
            y = ev["y"] * ren.height / max(1, lh)
        if et == "resize":
            pw, ph = canvas.get_physical_size()
            if pw >= 160 and ph >= 120:
                ren.resize(pw, ph)
                app.display_size = (pw, ph)
        elif et == "wheel":
            ctrl.on_scroll(-float(ev.get("dy", 0.0)))
        elif et == "pointer_down":
            ctrl.on_mouse_button(int(ev.get("button", 0)), True, x, y)
        elif et == "pointer_up":
            ctrl.on_mouse_button(int(ev.get("button", 0)), False, x, y)
        elif et == "pointer_move":
            ctrl.on_mouse_move(x, y)
        elif et == "key_down":
            mods = ev.get("modifiers", ())
            ctrl.on_key(ev.get("key", ""), True, ctrl_held=("Control" in mods))
        elif et == "key_up":
            mods = ev.get("modifiers", ())
            ctrl.on_key(ev.get("key", ""), False, ctrl_held=("Control" in mods))

    frames = [0]

    def frame():
        pw, ph = canvas.get_physical_size()
        if pw >= 160 and ph >= 120 and (pw != ren.width or ph != ren.height):
            ren.resize(pw, ph)
            app.display_size = (pw, ph)
        dt = ctrl.step_frame()
        ren.render(
            app.ocean.camera, app.scene, game=app.game, dt=dt,
            third_person=app.ocean.third_person, cam_state=app.cam_state,
            highlight_selected=app.menu.open or app.placing is not None,
            show_light=app.menu.open and app.menu.current_page.title == "光照",
        )
        frames[0] += 1
        if args.smoke_frames > 0 and frames[0] >= args.smoke_frames:
            canvas.close()

    canvas.request_draw(frame)
    loop.run()


def main(argv=None):
    parser = argparse.ArgumentParser(description="StellarFishery Desktop High-Precision CG App")
    parser.add_argument("--width", type=int, default=1280, help="Initial window width")
    parser.add_argument("--height", type=int, default=720, help="Initial window height")
    parser.add_argument("--shots-dir", type=str, default="shots", help="Directory for PNG screenshots & OBJ exports")
    parser.add_argument("--present", choices=("auto", "wgpu", "gl"), default="auto",
                        help="Presentation backend (auto chooses zero-copy wgpu on Vulkan/Metal/D3D12, GLFW GL blit on OpenGL)")
    parser.add_argument("--smoke-frames", type=int, default=0,
                        help="Exit automatically after rendering N live frames (for automated testing)")
    parser.add_argument("--no-pause-unfocused", action="store_true",
                        help="Keep rendering continuously even when window loses focus")
    args = parser.parse_args(argv)

    shots_dir = Path(args.shots_dir).resolve()
    shots_dir.mkdir(parents=True, exist_ok=True)

    use_wgpu = (args.present == "wgpu") or (args.present == "auto" and _has_native_wgpu_swapchain())
    if use_wgpu:
        _run_native_wgpu_loop(args, shots_dir)
    else:
        _run_glfw_gl_loop(args, shots_dir)


if __name__ == "__main__":
    main()
