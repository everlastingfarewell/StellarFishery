"""On-screen keyboard and file browser overlays for the handheld.

Y opens the keyboard (and the browser from the storage page); X or B closes the
top-most overlay first, so the menu is only reached once the keyboard is gone.
"""
from dataclasses import dataclass, field
from pathlib import Path

KEY_ROWS = [
    "1234567890",
    "QWERTYUIOP",
    "ASDFGHJKL_",
    "ZXCVBNM.- ",
]
SPECIALS = ["BS", "OK"]


@dataclass
class Keyboard:
    rows: list = field(default_factory=lambda: [list(row) for row in KEY_ROWS])
    pointer: list = field(default_factory=lambda: [0, 0])   # row, column
    text: str = ""
    active: bool = False
    title: str = "输入名字"
    on_done: callable = None

    def open(self, text, title="输入名字", on_done=None):
        self.active = True
        self.text = text or ""
        self.title = title
        self.on_done = on_done
        self.pointer = [0, 0]

    def close(self):
        self.active = False

    def move(self, direction):
        row, column = self.pointer
        if direction == "up":
            row = max(0, row - 1)
        elif direction == "down":
            row = min(len(self.rows) - 1, row + 1)
        elif direction == "left":
            column = max(0, column - 1)
        elif direction == "right":
            column = min(len(self.rows[row]) - 1, column + 1)
        self.pointer = [row, column]

    def char(self):
        row, column = self.pointer
        return self.rows[row][min(column, len(self.rows[row]) - 1)]

    def confirm(self):
        """Type the highlighted character; returns True when the text is done."""
        key = self.char()
        if key == " ":
            self.text += " "
        elif key == "BS":
            self.text = self.text[:-1]
        elif key == "OK":
            if self.on_done:
                self.on_done(self.text)
            self.active = False
            return True
        else:
            self.text += key
        return False


@dataclass
class Browser:
    """Minimal directory picker: up/down, A enters a folder or picks a file, X up."""
    root: Path
    path: Path = None
    entries: list = field(default_factory=list)
    index: int = 0
    active: bool = False
    on_pick: callable = None
    error: str = ""
    pick_dirs: bool = False

    def open(self, path, on_pick=None, pick_dirs=False):
        self.root = Path(path)
        self.on_pick = on_pick
        self.pick_dirs = pick_dirs
        self.active = True
        self.refresh(self.root)
        self.path = self.root

    def refresh(self, path=None):
        if path is not None:
            self.path = Path(path)
        self.error = ""
        try:
            entries = sorted(self.path.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except OSError as error:
            entries = []
            self.error = str(error)
        self.entries = entries[:200]
        self.index = min(self.index, max(0, len(self.entries) - 1))

    def move(self, delta):
        if self.entries:
            self.index = (self.index + delta) % len(self.entries)

    def current(self):
        return self.entries[self.index] if self.entries else None

    def confirm(self):
        entry = self.current()
        if entry is None:
            return False
        if entry.is_dir():
            if self.pick_dirs:
                if self.on_pick:
                    self.on_pick(entry)
                self.active = False
                return True
            self.refresh(entry)
            return False
        if self.on_pick:
            self.on_pick(entry)
        self.active = False
        return True

    def up(self):
        if self.path.parent != self.path:
            self.refresh(self.path.parent)
