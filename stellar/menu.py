"""Wheel-style menu for the handheld demo.

Four rows are visible at a time. Up/down move the highlight, left/right switch
between the seven assignment pages, A confirms and X goes back one level. While
the menu is open the camera controls are disabled, so the sticks never fight
the menu.
"""
from dataclasses import dataclass, field

ROWS = 4
MESSAGE_DURATION = 3.5


@dataclass
class Item:
    label: str
    kind: str = "action"          # action | param
    run: callable = None          # action: no arguments; param: run(delta)
    text: callable = None         # extra value text, e.g. "1.20 m"
    step: float = 1.0
    edit: callable = None         # opens a keypad/choice editor for this value

    def value_text(self):
        return self.text() if self.text else ""


@dataclass
class Page:
    title: str
    items: list = field(default_factory=list)


class Menu:
    """Menu state: closed, browsing, or adjusting one parameter."""

    def __init__(self, pages):
        self.pages = pages
        self.open = False
        self.adjusting = False
        self.page = 0
        self.index = 0
        self.step_scale = 1.0
        self.message = ""
        self.message_time = 0.0

    # -- navigation ------------------------------------------------------
    @property
    def current_page(self):
        return self.pages[self.page]

    @property
    def current_item(self):
        items = self.current_page.items
        return items[self.index] if items else None

    def visible(self):
        """Rows of (position, item) for the scrolling window."""
        items = self.current_page.items
        if len(items) <= ROWS:
            start = 0
        else:
            start = min(max(0, self.index - ROWS // 2), len(items) - ROWS)
        return [(start + i, items[start + i]) for i in range(min(ROWS, len(items)))]

    def _clamp(self):
        items = self.current_page.items
        self.index = max(0, min(self.index, max(0, len(items) - 1)))

    def move(self, delta):
        items = self.current_page.items
        if not items:
            return
        self.index = (self.index + delta) % len(items)

    def turn_page(self, delta):
        self.page = (self.page + delta) % len(self.pages)
        self.index = 0
        self.adjusting = False

    # -- input -----------------------------------------------------------
    def handle(self, action, now=0.0):
        """Apply one logical input; returns True when the menu consumed it."""
        if not self.open:
            if action in ("a", "start"):
                self.open = True
                self.adjusting = False
                self.message = ""
                return True
            return False
        if self.adjusting:
            if action == "up":
                self.current_item.run(+self.current_item.step * self.step_scale)
            elif action == "down":
                self.current_item.run(-self.current_item.step * self.step_scale)
            elif action == "left":
                self.step_scale = min(10.0, self.step_scale * 2)
            elif action == "right":
                self.step_scale = max(0.125, self.step_scale / 2)
            elif action == "a":
                if self.current_item.edit:
                    self.current_item.edit()
                self.adjusting = False
            elif action in ("x", "b"):
                self.adjusting = False
            return True
        if action == "up":
            self.move(-1)
        elif action == "down":
            self.move(+1)
        elif action == "left":
            self.turn_page(-1)
        elif action == "right":
            self.turn_page(+1)
        elif action == "a":
            item = self.current_item
            if item is not None:
                if item.kind == "param":
                    self.adjusting = True
                    self.step_scale = 1.0
                else:
                    item.run()
        elif action in ("x", "b", "select"):
            self.open = False
            self.adjusting = False
        return True

    def note(self, message, now=0.0):
        self.message = message
        self.message_time = now

    def tick(self, now):
        """Expire transient toast messages while keeping pinned (time == 0) notices."""
        if self.message and self.message_time > 0.0 and now - self.message_time > MESSAGE_DURATION:
            self.message = ""
            self.message_time = 0.0

    def footer(self):
        if self.adjusting:
            edit_hint = "   A 数字输入" if (self.current_item and self.current_item.edit) else "   A 确认"
            return f"↑↓ 调整   ←→ 步长 x{self.step_scale:.3g}{edit_hint}   X 返回"
        return "↑↓ 选择   ←→ 翻页   A 确认   Y 改名   X 关闭"
