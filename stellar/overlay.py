"""Menu and HUD overlay for the 1024x768 Brick framebuffer.

The overlay is redrawn only when the menu state, the selected object or a value
changes; every other frame just pastes the cached RGBA panel, which keeps the
cost low on the handheld CPU.
"""
import os

from PIL import Image, ImageDraw, ImageFont

from .menu import ROWS

FONT_CANDIDATES = (
    os.environ.get("STELLAR_FONT", ""),
    "/usr/trimui/res/full.ttf",
    "/usr/trimui/res/regular.ttf",
    "/usr/trimui/osd/regular.ttf",
    # Desktop previews: the device fonts above are not on a normal Linux box.
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Light.ttc",
    "/usr/share/fonts/adobe-source-han-sans/SourceHanSansCN-Regular.otf",
)
_fonts = {}
_cache = {"key": None, "image": None}


def font(size):
    if size in _fonts:
        return _fonts[size]
    chosen = None
    for path in FONT_CANDIDATES:
        if path and os.path.isfile(path):
            try:
                chosen = ImageFont.truetype(path, size)
                break
            except OSError:
                chosen = None
    if chosen is None:
        chosen = ImageFont.load_default(size=size)
    _fonts[size] = chosen
    return chosen


def state_key(menu, hud):
    values = tuple(item.value_text() if item else "" for _, item in menu.visible())
    return (menu.open, menu.adjusting, menu.page, menu.index, values,
            hud, menu.message, menu.step_scale)


def draw(menu, width, height, hud, force=False):
    """Return an RGBA overlay image for the current state (cached)."""
    key = state_key(menu, hud)
    if not force and _cache["key"] == key and _cache["image"] is not None:
        return _cache["image"]
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    painter = ImageDraw.Draw(image)
    margin = int(width * 0.03)
    _hud(painter, hud, margin, height)
    if menu.open:
        _panel(painter, menu, width, height, margin)
    _cache["key"], _cache["image"] = key, image
    return image


def apply(image, layer):
    """Paste the non-transparent part of `layer` onto an RGB image."""
    box = layer.getbbox()
    if box is None:
        return image
    image.paste(layer.crop(box), box[:2], layer.crop(box))
    return image


def _hud(painter, hud, margin, height):
    title = font(max(16, height // 46))
    text = hud
    box = painter.textbbox((0, 0), text, font=title)
    painter.rounded_rectangle((margin, margin, margin + box[2] + 24, margin + box[3] + 20),
                              radius=10, fill=(0, 0, 0, 120))
    painter.text((margin + 12, margin + 8), text, font=title, fill=(240, 245, 240, 255))


def _panel(painter, menu, width, height, margin):
    panel_w = min(int(width * 0.62), 760)
    row_h = height // 12
    title_h = int(row_h * 0.9)
    footer_h = int(row_h * 0.8)
    panel_h = title_h + row_h * ROWS + footer_h + 36
    x0, y0 = margin, margin + height // 14
    x1, y1 = x0 + panel_w, y0 + panel_h
    painter.rounded_rectangle((x0, y0, x1, y1), radius=16, fill=(10, 16, 22, 205),
                              outline=(120, 200, 210, 200), width=2)

    page_count = len(menu.pages)
    title = font(max(18, int(row_h * 0.46)))
    painter.text((x0 + 20, y0 + 10),
                 f"{menu.page + 1}/{page_count}  {menu.current_page.title}",
                 font=title, fill=(170, 235, 240, 255))
    if menu.adjusting:
        painter.text((x0 + panel_w - 130, y0 + 10), "调整中", font=title,
                     fill=(255, 200, 90, 255))

    row_font = font(max(16, int(row_h * 0.40)))
    for row, (index, item) in enumerate(menu.visible()):
        top = y0 + title_h + row * row_h
        selected = index == menu.index
        if selected:
            fill = (36, 86, 96, 235) if not menu.adjusting else (110, 76, 26, 235)
            painter.rounded_rectangle((x0 + 10, top + 2, x1 - 10, top + row_h - 4),
                                      radius=10, fill=fill)
        color = (255, 255, 255, 255) if selected else (205, 214, 214, 255)
        painter.text((x0 + 26, top + 6), item.label, font=row_font, fill=color)
        value = item.value_text()
        if value:
            box = painter.textbbox((0, 0), value, font=row_font)
            painter.text((x1 - 26 - box[2], top + 6), value, font=row_font,
                         fill=(255, 226, 160, 255) if selected else (190, 200, 200, 255))

    hint = font(max(12, int(row_h * 0.32)))
    painter.text((x0 + 20, y1 - footer_h - 14), menu.footer(), font=hint,
                 fill=(160, 200, 205, 255))
    if menu.message:
        painter.text((x0 + 20, y1 - footer_h + 12), menu.message, font=hint,
                     fill=(255, 210, 120, 255))


def draw_keyboard(keyboard, width, height):
    """Grid keyboard: D-pad moves, A types, X closes."""
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    painter = ImageDraw.Draw(image)
    margin = int(width * 0.05)
    panel_h = int(height * 0.62)
    x0, y0 = margin, height - panel_h - margin
    x1, y1 = width - margin, height - margin
    painter.rounded_rectangle((x0, y0, x1, y1), radius=16, fill=(8, 14, 20, 225),
                              outline=(120, 220, 200, 220), width=2)
    title = font(max(18, height // 34))
    painter.text((x0 + 20, y0 + 12), keyboard.title, font=title, fill=(170, 240, 220, 255))
    painter.text((x0 + 20, y0 + 12 + title.size + 6), keyboard.text + "_",
                 font=title, fill=(255, 235, 150, 255))
    rows = keyboard.rows
    cell = min(int((x1 - x0 - 40) / 10), int((y1 - y0 - 140) / len(rows)))
    base_y = y0 + 90
    key_font = font(max(14, int(cell * 0.55)))
    for row, chars in enumerate(rows):
        for column, char in enumerate(chars):
            left = x0 + 20 + column * cell
            top = base_y + row * cell
            selected = [row, column] == keyboard.pointer
            if selected:
                painter.rounded_rectangle((left, top, left + cell - 4, top + cell - 4),
                                          radius=8, fill=(40, 110, 100, 240))
            painter.text((left + cell * 0.32, top + cell * 0.08), char,
                         font=key_font, fill=(240, 250, 245, 255))
    hint = font(max(12, height // 58))
    painter.text((x0 + 20, y1 - 34), "D-pad 选择   A 输入   X/B 关闭键盘",
                 font=hint, fill=(160, 205, 200, 255))
    return image


def draw_browser(browser, width, height):
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    painter = ImageDraw.Draw(image)
    margin = int(width * 0.05)
    x0, y0 = margin, margin
    x1, y1 = width - margin, height - margin
    painter.rounded_rectangle((x0, y0, x1, y1), radius=16, fill=(8, 14, 20, 225),
                              outline=(140, 190, 230, 220), width=2)
    title = font(max(18, height // 40))
    painter.text((x0 + 20, y0 + 12), f"{browser.path}", font=title,
                 fill=(180, 225, 250, 255))
    rows = 10
    start = max(0, min(browser.index - rows // 2, max(0, len(browser.entries) - rows)))
    row_h = (y1 - y0 - 120) // rows
    row_font = font(max(14, int(row_h * 0.6)))
    for offset, entry in enumerate(browser.entries[start:start + rows]):
        index = start + offset
        top = y0 + 70 + offset * row_h
        if index == browser.index:
            painter.rounded_rectangle((x0 + 14, top, x1 - 14, top + row_h - 4),
                                      radius=8, fill=(36, 70, 110, 235))
        label = entry.name + ("/" if entry.is_dir() else "")
        painter.text((x0 + 28, top + 4), label, font=row_font, fill=(235, 240, 245, 255))
    hint = font(max(12, height // 60))
    painter.text((x0 + 20, y1 - 34), "D-pad 选择   A 进入/选择   ← 上级   X 关闭",
                 font=hint, fill=(160, 190, 210, 255))
    if browser.error:
        painter.text((x0 + 20, y1 - 60), browser.error, font=hint, fill=(255, 150, 120, 255))
    if getattr(browser, "message", ""):
        painter.text((x0 + 20, y1 - 60), browser.message, font=hint, fill=(255, 210, 120, 255))
    return image


def draw_choice(choice, width, height):
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    painter = ImageDraw.Draw(image)
    margin = int(width * 0.08)
    panel_w = int(width * 0.5)
    row_h = height // 10
    x0, y0 = margin, margin + height // 6
    x1, y1 = x0 + panel_w, y0 + row_h * len(choice.options) + 70
    painter.rounded_rectangle((x0, y0, x1, y1), radius=14, fill=(10, 16, 22, 220),
                              outline=(200, 180, 120, 220), width=2)
    title = font(max(18, height // 40))
    painter.text((x0 + 20, y0 + 10), choice.title, font=title, fill=(240, 220, 160, 255))
    row_font = font(max(16, int(row_h * 0.5)))
    for index, (label, _) in enumerate(choice.options):
        top = y0 + 60 + index * row_h
        if index == choice.index:
            painter.rounded_rectangle((x0 + 12, top, x1 - 12, top + row_h - 4),
                                      radius=8, fill=(90, 76, 30, 235))
        painter.text((x0 + 26, top + 4), label, font=row_font, fill=(245, 240, 230, 255))
    return image
