"""Route B Host Engine: GPU 1024x768 PBR/Shadow/Ocean renderer streamed over WebRTC.

Drives `stellar.app.App` with `stellar.gpu_renderer.GpuWorldRenderer` on the
host Vulkan GPU, streams 1024x768 H.264 frames over real WebRTC via
`tools/webrtc/bin/stellar-webrtc-host` to the TrimUI Brick Pro (and any web
browser at http://127.0.0.1:8088), and receives live /dev/input/js0 gamepad
events back over the WebRTC DataChannel.
"""
import argparse
import json
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time

from .app import App
from .gpu_renderer import GpuWorldRenderer
from .input import AXES, AXIS_DEADZONE, BUTTONS, JS_EVENT_AXIS, JS_EVENT_BUTTON, REPEAT_DELAY, REPEAT_RATE

ROOT = Path(__file__).resolve().parent.parent
RELAY_BIN = ROOT / "tools" / "webrtc" / "bin" / "stellar-webrtc-host"


class RemotePad:
    """Decodes Brick Pro js0 packets & browser keyboard events arriving via WebRTC DataChannel."""

    def __init__(self):
        self.axis_map = [0, 1, 2, 3, 4, 5, 16, 17]
        self.button_map = [304, 305, 307, 308, 310, 311, 314, 315, 316, 317, 318]
        self.axes = {}
        self.buttons = set()
        self.activity = {name: 0.0 for name in AXES.values()}
        self.last = {}
        self._nav = None
        self._nav_time = 0.0
        self._hat_prev = (0, 0)
        self.right_pair = ("rx", "ry")
        self.keys_down = set()
        self.connected = False

    def feed(self, msg: dict):
        """Process one JSON packet; returns list of ('press'|'release'|'axis', name, val)."""
        out = []
        t = msg.get("t")
        if t == "connected":
            self.connected = True
            return out
        if t == "map":
            if msg.get("ax"):
                self.axis_map = list(msg["ax"])
            if msg.get("bt"):
                self.button_map = list(msg["bt"])
            return out
        if t == "ev":
            kind = int(msg.get("k", 0))
            number = int(msg.get("n", 0))
            value = int(msg.get("v", 0))
            if (kind & 0x7F) == JS_EVENT_BUTTON:
                if number < len(self.button_map):
                    name = BUTTONS.get(self.button_map[number], str(self.button_map[number]))
                    if value:
                        self.buttons.add(name)
                        out.append(("press", name, value))
                    else:
                        self.buttons.discard(name)
                        out.append(("release", name, value))
            elif (kind & 0x7F) == JS_EVENT_AXIS:
                if number < len(self.axis_map):
                    name = AXES.get(self.axis_map[number], str(self.axis_map[number]))
                    prev = self.last.get(name)
                    self.axes[name] = value
                    self.last[name] = value
                    if prev is not None:
                        self.activity[name] = max(self.activity[name] * 0.98,
                                                  abs(value - prev) * 0.25)
                    out.append(("axis", name, value))
                    # Emit crisp 1-shot D-pad edge events for roaming shortcuts
                    if name == "hatx":
                        old_x = self._hat_prev[0]
                        cur_x = -1 if value < -16000 else (1 if value > 16000 else 0)
                        if cur_x != old_x:
                            self._hat_prev = (cur_x, self._hat_prev[1])
                            if cur_x == -1:
                                out.append(("press", "dpad_left", 1))
                            elif cur_x == 1:
                                out.append(("press", "dpad_right", 1))
                    elif name == "haty":
                        old_y = self._hat_prev[1]
                        cur_y = -1 if value < -16000 else (1 if value > 16000 else 0)
                        if cur_y != old_y:
                            self._hat_prev = (self._hat_prev[0], cur_y)
                            if cur_y == -1:
                                out.append(("press", "dpad_up", 1))
                            elif cur_y == 1:
                                out.append(("press", "dpad_down", 1))
            return out
        if t == "key":
            code = msg.get("code", "")
            down = bool(msg.get("down", False))
            if down:
                self.keys_down.add(code)
                btn_map = {
                    "Enter": "a", "Space": "a",
                    "Escape": "x", "Backspace": "x",
                    "KeyF": "b", "KeyJ": "b",
                    "KeyE": "x", "KeyK": "x",
                    "Tab": "y", "KeyY": "y",
                    "F1": "f1", "F2": "f2",
                    "ArrowUp": "up", "ArrowDown": "down",
                    "ArrowLeft": "left", "ArrowRight": "right",
                }
                if code in btn_map:
                    out.append(("press", btn_map[code], 1))
            else:
                self.keys_down.discard(code)
            return out
        return out

    def right_stick(self):
        candidates = (("rx", "ry"), ("lz", "rz"))
        best = max(candidates, key=lambda pair: self.activity.get(pair[0], 0)
                   + self.activity.get(pair[1], 0))
        if max(self.activity.get(best[0], 0), self.activity.get(best[1], 0)) > 25:
            self.right_pair = best
        return self.right_pair

    @staticmethod
    def centred(value):
        return 0 if abs(value) >= 32767 else value

    def camera_axes(self):
        rx_name, ry_name = self.right_stick()
        lx = self.centred(self.axes.get("lx", 0))
        ly = self.centred(self.axes.get("ly", 0))
        rx = self.centred(self.axes.get(rx_name, 0))
        ry = self.centred(self.axes.get(ry_name, 0))
        # Merge browser keyboard controls when pressed
        if self.keys_down:
            klx = (int("KeyD" in self.keys_down) - int("KeyA" in self.keys_down)) * 32760
            kly = (int("KeyS" in self.keys_down) - int("KeyW" in self.keys_down)) * 32760
            krx = (int("ArrowRight" in self.keys_down) - int("ArrowLeft" in self.keys_down)) * 32760
            kry = (int("ArrowDown" in self.keys_down) - int("ArrowUp" in self.keys_down)) * 32760
            lx = klx or lx
            ly = kly or ly
            rx = krx or rx
            ry = kry or ry
        return [lx, ly, rx, ry]

    def height(self):
        v = int("r1" in self.buttons) - int("l1" in self.buttons)
        if not v and self.keys_down:
            v = int("KeyR" in self.keys_down) - int("KeyC" in self.keys_down)
        return v

    def navigation(self, now):
        hat_x = self.axes.get("hatx", 0)
        hat_y = self.axes.get("haty", 0)
        stick_x = self.axes.get("lx", 0)
        stick_y = self.axes.get("ly", 0)
        direction = None
        if hat_y < -16000:
            direction = "up"
        elif hat_y > 16000:
            direction = "down"
        elif hat_x < -16000:
            direction = "left"
        elif hat_x > 16000:
            direction = "right"
        if direction is None:
            if stick_y < -AXIS_DEADZONE * 32767:
                direction = "up"
            elif stick_y > AXIS_DEADZONE * 32767:
                direction = "down"
            elif stick_x < -AXIS_DEADZONE * 32767:
                direction = "left"
            elif stick_x > AXIS_DEADZONE * 32767:
                direction = "right"
        if direction != self._nav:
            self._nav = direction
            if direction is not None:
                self._nav_time = now + REPEAT_DELAY
                return direction
            return None
        if direction is None:
            return None
        if now >= self._nav_time:
            self._nav_time = now + REPEAT_RATE
            return direction
        return None


def run_stream(brick_url="http://127.0.0.1:8090/offer", web_addr="127.0.0.1:8088",
               width=1024, height=768, fps=30, bitrate="5M", frames=0, demo_scene=False):
    if not RELAY_BIN.is_file():
        raise FileNotFoundError(
            f"Missing {RELAY_BIN}. Build it first with: bash tools/webrtc/build.sh"
        )

    gpu = GpuWorldRenderer(width, height)
    app = App(width, height, initial_height=1.6, app_dir=ROOT / "captures" / "webrtc")
    app.gpu_renderer = gpu
    app.goto_camp()
    app.menu.message = ""
    if demo_scene:
        from .handheld import bottom_height
        app.scene.default_scene(bottom_height)

    cmd = [
        str(RELAY_BIN),
        "-brick", brick_url,
        "-web", web_addr,
        "-width", str(width),
        "-height", str(height),
        "-fps", str(fps),
        "-bitrate", bitrate,
    ]
    print(f"[HOST] Starting WebRTC relay: {' '.join(cmd)}", flush=True)
    relay = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        bufsize=0,
    )

    ev_queue = queue.Queue()
    stop_flag = threading.Event()

    def read_events():
        assert relay.stdout is not None
        for raw_line in relay.stdout:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                ev_queue.put(json.loads(line))
            except json.JSONDecodeError:
                pass
        stop_flag.set()

    reader_thread = threading.Thread(target=read_events, daemon=True)
    reader_thread.start()

    def handle_sig(_signum, _frame):
        stop_flag.set()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    pad = RemotePad()
    frame_interval = 1.0 / max(1, fps)
    start = time.monotonic()
    previous = start
    count = 0

    try:
        while not stop_flag.is_set() and (frames == 0 or count < frames):
            t0 = time.monotonic()
            dt = t0 - previous
            previous = t0

            overlay_open = app.has_overlay()
            while True:
                try:
                    pkt = ev_queue.get_nowait()
                except queue.Empty:
                    break
                for kind, name, _ in pad.feed(pkt):
                    if kind != "press":
                        continue
                    if name in ("select", "mode"):
                        stop_flag.set()
                        break
                    if name == "f1":
                        app.quick_record()
                        continue
                    if name == "f2":
                        app.pending_shot.append(True)
                        continue
                    if name == "y" and not overlay_open:
                        app.ocean.third_person = not app.ocean.third_person
                        continue
                    if app.placing is not None:
                        if name == "a":
                            app.placement_confirm()
                        elif name in ("x", "b"):
                            app.placement_cancel()
                        continue
                    if not overlay_open and name == "b":
                        app.primary_action(t0 - start)
                        continue
                    if not overlay_open and name == "x":
                        app.interact_or_switch()
                        continue
                    if not overlay_open and name == "dpad_left":
                        app.cycle_equipment(-1)
                        continue
                    if not overlay_open and name == "dpad_right":
                        app.cycle_equipment(+1)
                        continue
                    if not overlay_open and name == "dpad_up":
                        app.adjust_zoom(+1)
                        continue
                    if not overlay_open and name == "dpad_down":
                        app.adjust_zoom(-1)
                        continue
                    if not overlay_open and name in ("up", "down", "left", "right"):
                        # Browser arrow keys navigate only when overlay is open
                        continue
                    if name in ("dpad_left", "dpad_right", "dpad_up", "dpad_down"):
                        continue
                    app.handle_action(name, t0)
                    overlay_open = app.has_overlay()

            if stop_flag.is_set():
                break

            if app.placing is not None:
                app.placement_step(pad.camera_axes(), dt)
            elif overlay_open:
                direction = pad.navigation(t0)
                if direction:
                    app.handle_action(direction, t0)
            elif app.game.fishing.state == "qte":
                # Dual-stick left/right hand QTE: back=pull rod, forward=give slack!
                app.game.update_fishing_qte(pad.camera_axes(), dt, t0 - start,
                                            app.ocean.camera, t0)
            else:
                app.move_camera_with_collision(pad.camera_axes(), dt, pad.height())

            image = app.frame(t0 - start, moving=False, dt=dt)
            if app.pending_shot:
                app.pending_shot.clear()
                app.screenshot()

            rgba = image.convert("RGBA").tobytes()
            try:
                assert relay.stdin is not None
                relay.stdin.write(rgba)
            except BrokenPipeError:
                break

            count += 1
            if count % 30 == 0:
                app.fps = count / max(1e-6, time.monotonic() - start)

            remain = frame_interval - (time.monotonic() - t0)
            if remain > 0.001:
                time.sleep(remain)
    finally:
        try:
            if relay.stdin:
                relay.stdin.close()
        except OSError:
            pass
        try:
            relay.wait(timeout=3)
        except subprocess.TimeoutExpired:
            relay.terminate()
        elapsed = max(1e-6, time.monotonic() - start)
        print(f"[HOST] Streamed {count} GPU frames in {elapsed:.2f}s ({count/elapsed:.1f} fps)", flush=True)


def main():
    parser = argparse.ArgumentParser(description="StellarFishery GPU + WebRTC Host Streamer")
    parser.add_argument("--brick", default="http://127.0.0.1:8090/offer",
                        help="Brick Pro signaling URL (pass empty '' for browser-only)")
    parser.add_argument("--web", default="127.0.0.1:8088",
                        help="Browser WebRTC preview address")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--bitrate", default="5M")
    parser.add_argument("--frames", type=int, default=0, help="0 = run continuously")
    parser.add_argument("--demo-scene", action="store_true", help="preload the 6 sample primitives")
    args = parser.parse_args()
    run_stream(
        brick_url=args.brick,
        web_addr=args.web,
        fps=args.fps,
        bitrate=args.bitrate,
        frames=args.frames,
        demo_scene=args.demo_scene,
    )


if __name__ == "__main__":
    main()
