"""Joystick input for the handheld, decoded into named buttons and axes.

Physical labels on the TG4040 do not follow the Linux BTN_SOUTH/EAST order:
BTN_SOUTH (304) is the button labelled B, BTN_EAST (305) is A, BTN_NORTH (307)
is Y and BTN_WEST (308) is X. The D-pad reports as ABS_HAT0Y with up negative.
The right stick has been seen on both ABS_RX/RY (3/4) and ABS_Z/RZ (2/5), so the
active pair is detected from the values themselves.
"""
import os
import select
import struct
import time

JS_EVENT_BUTTON = 1
JS_EVENT_AXIS = 2

BUTTONS = {
    304: "b", 305: "a", 307: "y", 308: "x",
    310: "l1", 311: "r1", 314: "select", 315: "start", 316: "mode",
    317: "f1", 318: "f2",
}
AXES = {0: "lx", 1: "ly", 2: "lz", 3: "rx", 4: "ry", 5: "rz", 16: "hatx", 17: "haty"}

AXIS_DEADZONE = 0.55
REPEAT_DELAY = 0.28
REPEAT_RATE = 0.11


class Pad:
    """Reads /dev/input/js0, exposes edges plus current state."""

    def __init__(self, path="/dev/input/js0"):
        # Remote and desktop controls can use the button mappings on Windows.
        import fcntl

        self.fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        axis_count = fcntl.ioctl(self.fd, 0x80016A11, bytes(1))[0]
        self.axis_map = list(fcntl.ioctl(self.fd, 0x80406A32, bytes(256))[:axis_count])
        button_count = fcntl.ioctl(self.fd, 0x80016A12, bytes(1))[0]
        self.button_map = list(struct.unpack("=512H", fcntl.ioctl(self.fd, 0x84006A34, bytes(1024)))[:button_count])
        self.axes = {}
        self.buttons = set()
        self.activity = {name: 0.0 for name in AXES.values()}
        self.last = {}
        self._nav = None
        self._nav_time = 0.0
        self.right_pair = ("rx", "ry")

    def events(self):
        """Drain pending events; returns a list of ("press"|"release"|"axis", name, value)."""
        out = []
        while select.select([self.fd], [], [], 0)[0]:
            raw = os.read(self.fd, 8)
            if len(raw) < 8:
                break
            _, value, kind, number = struct.unpack("=IhBB", raw)
            if kind & 0x7F == JS_EVENT_BUTTON:
                if number < len(self.button_map):
                    name = BUTTONS.get(self.button_map[number], str(self.button_map[number]))
                    if value:
                        self.buttons.add(name)
                        out.append(("press", name, value))
                    else:
                        self.buttons.discard(name)
                        out.append(("release", name, value))
            elif kind & 0x7F == JS_EVENT_AXIS:
                if number < len(self.axis_map):
                    name = AXES.get(self.axis_map[number], str(self.axis_map[number]))
                    previous = self.last.get(name)
                    self.axes[name] = value
                    self.last[name] = value
                    if previous is not None:
                        # Movement shows up as changes; axes resting at a rail
                        # (the triggers sit at -32767) must not count.
                        self.activity[name] = max(self.activity[name] * 0.98,
                                                  abs(value - previous) * 0.25)
                    out.append(("axis", name, value))
        return out

    def right_stick(self):
        """The pair that is actually moving; this unit wires it to ABS_Z/RZ."""
        candidates = (("rx", "ry"), ("lz", "rz"))
        best = max(candidates, key=lambda pair: self.activity.get(pair[0], 0)
                   + self.activity.get(pair[1], 0))
        if max(self.activity.get(best[0], 0), self.activity.get(best[1], 0)) > 60:
            self.right_pair = best
        return self.right_pair

    @staticmethod
    def centred(value):
        """Zero only values parked on the rail; full stick throw is 32760."""
        return 0 if abs(value) >= 32767 else value

    def navigation(self, now=None):
        """Up/Down/Left/Right with auto-repeat from the D-pad, then the left stick."""
        now = time.monotonic() if now is None else now
        hat_x = self.axes.get("hatx", 0)
        hat_y = self.axes.get("haty", 0)
        stick_x = self.axes.get("lx", 0)
        stick_y = self.axes.get("ly", 0)
        direction = None
        # On this device hat-y is negative for "up".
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

    def camera_axes(self):
        right_x, right_y = self.right_stick()
        return [self.centred(self.axes.get("lx", 0)), self.centred(self.axes.get("ly", 0)),
                self.centred(self.axes.get(right_x, 0)), self.centred(self.axes.get(right_y, 0))]

    def height(self):
        return int("r1" in self.buttons) - int("l1" in self.buttons)

    def close(self):
        os.close(self.fd)
