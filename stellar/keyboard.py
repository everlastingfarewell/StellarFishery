"""On-screen keyboard and file browser overlays for the handheld.

Y opens the keyboard (and the browser from the storage page); X or B closes the
top-most overlay first, so the menu is only reached once the keyboard is gone.
"""
from dataclasses import dataclass, field
from pathlib import Path

KEY_ROWS = [
    "1234567890",
    "QWERTYUIOP",
    "ASDFGHJKL",
    "ZXCVBNM.-",
    "BS OK",
]
NUMBER_ROWS = [
    "789",
    "456",
    "123",
    "0.-",
    "BS OK",
]


@dataclass
class Keyboard:
    rows: list = field(default_factory=lambda: [list(row) for row in KEY_ROWS])
    pointer: list = field(default_factory=lambda: [0, 0])   # row, column
    text: str = ""
    active: bool = False
    title: str = "输入名字"
    on_done: callable = None
    mode: str = "text"

    def open(self, text, title="输入名字", on_done=None, mode="text"):
        self.active = True
        self.text = text or ""
        self.title = title
        self.on_done = on_done
        self.mode = mode
        self.rows = [list(row.split(" ")) if " " in row else list(row)
                     for row in (NUMBER_ROWS if mode == "number" else KEY_ROWS)]
        self.pointer = [0, 0]

    def close(self, commit=False):
        """Close; `commit` applies the typed text when it is valid."""
        if commit and self.on_done:
            if self.mode != "number" or _is_number(self.text):
                self.on_done(self.text)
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
        column = min(column, len(self.rows[row]) - 1)
        self.pointer = [row, column]

    def char(self):
        row, column = self.pointer
        return self.rows[row][min(column, len(self.rows[row]) - 1)]

    def confirm(self):
        """Type the highlighted key; returns True when the text is committed."""
        key = self.char()
        if key == "BS":
            self.text = self.text[:-1]
        elif key == "OK":
            if self.mode == "number":
                if not _is_number(self.text):
                    return False          # refuse non-numeric text
            if self.on_done:
                self.on_done(self.text)
            self.active = False
            return True
        elif key == " ":
            self.text += " "
        else:
            if self.mode == "number":
                if key == "-":
                    if self.text.startswith("-"):
                        self.text = self.text[1:]
                    else:
                        self.text = "-" + self.text
                    return False
                if len(key) != 1 or not (key.isdigit() or key == "."):
                    return False
                if key == "." and "." in self.text:
                    return False
            self.text += key
        return False


@dataclass
class Browser:
    """Minimal directory picker: up/down, A enters a folder or picks a file, X closes."""
    root: Path
    path: Path = None
    entries: list = field(default_factory=list)
    index: int = 0
    active: bool = False
    on_pick: callable = None
    error: str = ""
    pick_dirs: bool = False
    suffixes: tuple = ()
    message: str = ""

    def open(self, path, on_pick=None, pick_dirs=False, suffixes=()):
        self.root = Path(path)
        self.on_pick = on_pick
        self.pick_dirs = pick_dirs
        self.suffixes = tuple(s.lower() for s in suffixes)
        self.active = True
        self.index = 0
        self.message = ""
        self.refresh(self.root)

    def refresh(self, path=None):
        if path is not None:
            self.path = Path(path)
        self.error = ""
        try:
            raw = list(self.path.iterdir())
            if self.pick_dirs:
                raw = [p for p in raw if p.is_dir()]
            elif self.suffixes:
                raw = [p for p in raw if p.is_dir() or p.suffix.lower() in self.suffixes]
            entries = sorted(raw, key=lambda p: (p.is_file(), p.name.lower()))
        except OSError as error:
            entries = []
            self.error = str(error)
        self.entries = entries[:200]
        self.index = min(self.index, max(0, len(self.entries) - 1))

    def move(self, delta):
        if self.entries:
            self.index = (self.index + delta) % len(self.entries)
            self.message = ""

    def current(self):
        return self.entries[self.index] if self.entries else None

    def confirm(self):
        entry = self.current()
        if entry is None:
            if self.pick_dirs and self.on_pick:
                self.on_pick(self.path)
                self.active = False
                return True
            self.message = "目录为空"
            return False
        if entry.is_dir():
            if self.pick_dirs:
                if self.on_pick:
                    self.on_pick(entry)
                self.active = False
                return True
            self.index = 0
            self.refresh(entry)
            return False
        if self.on_pick:
            self.on_pick(entry)
        self.active = False
        return True

    def up(self):
        if self.path and self.path.parent != self.path:
            self.index = 0
            self.refresh(self.path.parent)
            self.message = ""

    def descend(self):
        """Right moves one level down when the highlighted entry is a folder."""
        entry = self.current()
        if entry is None or not entry.is_dir():
            self.message = "没有下一级了"
            return False
        self.index = 0
        self.refresh(entry)
        return True


def _is_number(text):
    try:
        val = float(text)
        return val == val and abs(val) != float("inf")
    except ValueError:
        return False


@dataclass
class Choice:
    """A short list of named options, e.g. material colours or prism sides."""
    title: str = ""
    options: list = field(default_factory=list)
    index: int = 0
    active: bool = False
    on_pick: callable = None

    def open(self, title, options, on_pick=None):
        self.title = title
        self.options = options
        self.index = 0
        self.on_pick = on_pick
        self.active = True

    def close(self):
        self.active = False

    def move(self, direction):
        if self.options:
            if direction == "up":
                self.index = (self.index - 1) % len(self.options)
            elif direction == "down":
                self.index = (self.index + 1) % len(self.options)

    def confirm(self):
        if self.options and self.on_pick:
            self.on_pick(self.options[self.index][1])
        self.active = False
        return True
