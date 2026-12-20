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


def state_key(menu, hud, width, height, game_hud="", crosshair=False):
    values = tuple(item.value_text() if item else "" for _, item in menu.visible())
    return (width, height, menu.open, menu.adjusting, menu.page, menu.index, values,
            hud, menu.message, menu.step_scale, game_hud, bool(crosshair))


def draw(menu, width, height, hud, force=False, game_hud="", crosshair=False):
    """Return an RGBA overlay image for the current state (cached)."""
    key = state_key(menu, hud, width, height, game_hud, crosshair)
    if not force and _cache["key"] == key and _cache["image"] is not None:
        return _cache["image"]
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    painter = ImageDraw.Draw(image)
    margin = int(width * 0.03)
    _hud(painter, hud, margin, height)
    if game_hud:
        _game_hud(painter, game_hud, width, margin, height)
    if crosshair and not menu.open:
        _crosshair(painter, width, height)
    if menu.open:
        _panel(painter, menu, width, height, margin)
    elif menu.message:
        _toast(painter, menu.message, width, height, margin)
    _cache["key"], _cache["image"] = key, image
    return image


def apply(image, layer):
    """Paste the non-transparent part of `layer` onto an RGB image."""
    box = layer.getbbox()
    if box is None:
        return image
    patch = layer.crop(box)
    image.paste(patch, box[:2], patch)
    return image


def _hud(painter, hud, margin, height):
    title = font(max(14, height // 46))
    box = painter.textbbox((0, 0), hud, font=title)
    painter.rounded_rectangle((margin, margin, margin + box[2] + 24, margin + box[3] + 20),
                              radius=10, fill=(0, 0, 0, 145))
    painter.text((margin + 12, margin + 8), hud, font=title, fill=(240, 245, 240, 255))


def _game_hud(painter, game_hud, width, margin, height):
    """Compact How-to-Fish status bar on top-right (weapon, ammo, coins, mission)."""
    f = font(max(13, height // 48))
    lines = game_hud.split("\n")
    max_w = 0
    line_h = 0
    for ln in lines:
        b = painter.textbbox((0, 0), ln, font=f)
        max_w = max(max_w, b[2] - b[0])
        line_h = max(line_h, b[3] - b[1] + 6)
    pad_x, pad_y = 14, 8
    x1 = width - margin
    x0 = max(margin, x1 - max_w - pad_x * 2)
    y0 = margin
    y1 = y0 + line_h * len(lines) + pad_y * 2
    painter.rounded_rectangle((x0, y0, x1, y1), radius=10, fill=(8, 20, 28, 165),
                              outline=(100, 200, 210, 160), width=1)
    for i, ln in enumerate(lines):
        col = (255, 232, 145, 255) if i == 0 else (180, 235, 235, 255)
        painter.text((x0 + pad_x, y0 + pad_y + i * line_h), ln, font=f, fill=col)


def _crosshair(painter, width, height):
    """Clean aiming reticle centered at screen (W/2, H/2)."""
    cx, cy = width // 2, height // 2
    r = max(7, height // 80)
    gap = max(3, r // 2)
    col = (140, 245, 250, 210)
    painter.line((cx - r - gap, cy, cx - gap, cy), fill=col, width=2)
    painter.line((cx + gap, cy, cx + r + gap, cy), fill=col, width=2)
    painter.line((cx, cy - r - gap, cx, cy - gap), fill=col, width=2)
    painter.line((cx, cy + gap, cx, cy + r + gap), fill=col, width=2)
    painter.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=(255, 225, 110, 230))


def _toast(painter, message, width, height, margin):
    """Bottom notice banner shown while menu is closed (e.g. placement guide)."""
    hint = font(max(14, height // 38))
    box = painter.textbbox((0, 0), message, font=hint)
    text_w = box[2] - box[0]
    text_h = box[3] - box[1]
    pad_x, pad_y = 20, 12
    x0 = max(margin, (width - text_w) // 2 - pad_x)
    x1 = min(width - margin, x0 + text_w + pad_x * 2)
    y1 = height - margin
    y0 = y1 - text_h - pad_y * 2
    painter.rounded_rectangle((x0, y0, x1, y1), radius=12, fill=(10, 18, 26, 210),
                              outline=(120, 210, 215, 210), width=2)
    painter.text((x0 + pad_x, y0 + pad_y - box[1]), message, font=hint,
                 fill=(255, 224, 130, 255))


def _panel(painter, menu, width, height, margin):
    panel_w = min(int(width * 0.66), 760)
    row_h = max(32, height // 12)
    title_h = int(row_h * 0.9)
    footer_h = int(row_h * 0.95)
    panel_h = title_h + row_h * ROWS + footer_h + 36
    x0, y0 = margin, margin + max(36, height // 14)
    x1, y1 = x0 + panel_w, y0 + panel_h
    painter.rounded_rectangle((x0, y0, x1, y1), radius=16, fill=(10, 16, 22, 210),
                              outline=(120, 200, 210, 210), width=2)

    page_count = len(menu.pages)
    title = font(max(16, int(row_h * 0.46)))
    painter.text((x0 + 20, y0 + 10),
                 f"{menu.page + 1}/{page_count}  {menu.current_page.title}",
                 font=title, fill=(170, 235, 240, 255))
    if menu.adjusting:
        painter.text((x1 - 120, y0 + 10), "调整中", font=title,
                     fill=(255, 200, 90, 255))

    row_font = font(max(14, int(row_h * 0.40)))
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

    hint = font(max(11, int(row_h * 0.30)))
    painter.text((x0 + 20, y1 - footer_h - 6), menu.footer(), font=hint,
                 fill=(160, 200, 205, 255))
    if menu.message:
        painter.text((x0 + 20, y1 - footer_h + int(row_h * 0.42)), menu.message, font=hint,
                     fill=(255, 210, 120, 255))


def draw_keyboard(keyboard, width, height):
    """Grid keyboard: D-pad moves, A types, X closes."""
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    painter = ImageDraw.Draw(image)
    margin = int(width * 0.05)
    panel_h = int(height * 0.64)
    x0, y0 = margin, height - panel_h - margin
    x1, y1 = width - margin, height - margin
    painter.rounded_rectangle((x0, y0, x1, y1), radius=16, fill=(8, 14, 20, 230),
                              outline=(120, 220, 200, 220), width=2)
    title = font(max(16, height // 34))
    painter.text((x0 + 20, y0 + 12), keyboard.title, font=title, fill=(170, 240, 220, 255))
    painter.text((x0 + 20, y0 + 16 + title.size), keyboard.text + "_",
                 font=title, fill=(255, 235, 150, 255))
    rows = keyboard.rows
    max_cols = max(len(r) for r in rows)
    cell = min(int((x1 - x0 - 40) / max(max_cols, 5)), int((y1 - y0 - 140) / len(rows)))
    base_y = y0 + 92
    key_font = font(max(14, int(cell * 0.50)))
    for row, chars in enumerate(rows):
        for column, char in enumerate(chars):
            left = x0 + 20 + column * cell
            top = base_y + row * cell
            selected = [row, column] == keyboard.pointer
            if selected:
                painter.rounded_rectangle((left, top, left + cell - 4, top + cell - 4),
                                          radius=8, fill=(40, 110, 100, 240))
            else:
                painter.rounded_rectangle((left, top, left + cell - 4, top + cell - 4),
                                          radius=8, fill=(22, 34, 44, 180))
            painter.text((left + cell * 0.24, top + cell * 0.14), char,
                         font=key_font, fill=(240, 250, 245, 255))
    hint = font(max(12, height // 58))
    painter.text((x0 + 20, y1 - 34), "D-pad 选择   A 输入   X/B 确认并关闭",
                 font=hint, fill=(160, 205, 200, 255))
    return image


def draw_browser(browser, width, height):
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    painter = ImageDraw.Draw(image)
    margin = int(width * 0.05)
    x0, y0 = margin, margin
    x1, y1 = width - margin, height - margin
    painter.rounded_rectangle((x0, y0, x1, y1), radius=16, fill=(8, 14, 20, 230),
                              outline=(140, 190, 230, 220), width=2)
    title = font(max(16, height // 40))
    painter.text((x0 + 20, y0 + 12), f"{browser.path}", font=title,
                 fill=(180, 225, 250, 255))
    rows = 10
    start = max(0, min(browser.index - rows // 2, max(0, len(browser.entries) - rows)))
    row_h = max(24, (y1 - y0 - 120) // rows)
    row_font = font(max(14, int(row_h * 0.58)))
    if not browser.entries:
        painter.text((x0 + 28, y0 + 80), "（当前目录没有匹配项，按 ← 返回上级）",
                     font=row_font, fill=(180, 195, 210, 255))
    for offset, entry in enumerate(browser.entries[start:start + rows]):
        index = start + offset
        top = y0 + 70 + offset * row_h
        if index == browser.index:
            painter.rounded_rectangle((x0 + 14, top, x1 - 14, top + row_h - 4),
                                      radius=8, fill=(36, 70, 110, 235))
        label = entry.name + ("/" if entry.is_dir() else "")
        painter.text((x0 + 28, top + 4), label, font=row_font, fill=(235, 240, 245, 255))
    hint = font(max(12, height // 60))
    painter.text((x0 + 20, y1 - 34), "↑↓ 选择   → 进入目录   ← 上级   A 确认   X 关闭",
                 font=hint, fill=(160, 190, 210, 255))
    if browser.error:
        painter.text((x0 + 20, y1 - 62), browser.error, font=hint, fill=(255, 150, 120, 255))
    elif getattr(browser, "message", ""):
        painter.text((x0 + 20, y1 - 62), browser.message, font=hint, fill=(255, 210, 120, 255))
    return image


def draw_fishing_qte(fishing, species_name, width, height):
    """Draw the top-center dual-stick tension bar & reel progress widget during fishing QTE."""
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    painter = ImageDraw.Draw(image)
    bar_w = min(int(width * 0.56), 580)
    panel_w = bar_w + 56
    panel_h = 152
    x0 = (width - panel_w) // 2
    y0 = max(64, int(height * 0.11))
    x1, y1 = x0 + panel_w, y0 + panel_h

    border = (255, 95, 75, 240) if fishing.fish_thrashing else (105, 225, 210, 230)
    painter.rounded_rectangle((x0, y0, x1, y1), radius=14, fill=(8, 16, 24, 218),
                              outline=border, width=3)

    title_f = font(max(16, height // 40))
    sub_f = font(max(13, height // 54))

    if fishing.tension > fishing.safe_hi:
        status = f"【{species_name}】太用力! 双摇杆往前送杆!"
        s_col = (255, 110, 90, 255)
    elif fishing.tension < fishing.safe_lo:
        status = f"【{species_name}】太松了! 双摇杆往后拉杆!"
        s_col = (255, 195, 85, 255)
    elif fishing.fish_thrashing:
        status = f"【{species_name}】猛烈挣扎中! 稳住/轻微送杆!"
        s_col = (255, 150, 90, 255)
    else:
        status = f"【{species_name}】体力下降! 双摇杆往后拉杆收线!"
        s_col = (125, 245, 185, 255)

    painter.text((x0 + 24, y0 + 12), status, font=title_f, fill=s_col)

    # Tension bar [0..1] with orange slack zone, green sweet zone, red snap zone
    bx0, by0 = x0 + 28, y0 + 50
    bx1, by1 = bx0 + bar_w, by0 + 26
    lo_x = bx0 + int(bar_w * fishing.safe_lo)
    hi_x = bx0 + int(bar_w * fishing.safe_hi)
    painter.rounded_rectangle((bx0, by0, bx1, by1), radius=8, fill=(32, 42, 52, 230))
    painter.rectangle((bx0 + 2, by0 + 2, lo_x, by1 - 2), fill=(165, 105, 32, 210))
    painter.rectangle((lo_x, by0 + 2, hi_x, by1 - 2), fill=(36, 155, 95, 225))
    painter.rectangle((hi_x, by0 + 2, bx1 - 2, by1 - 2), fill=(185, 48, 42, 220))
    painter.rounded_rectangle((bx0, by0, bx1, by1), radius=8, outline=(210, 230, 235, 200), width=2)

    # Sliding tension needle
    tx = bx0 + int(bar_w * max(0.0, min(1.0, fishing.tension)))
    painter.rounded_rectangle((tx - 5, by0 - 5, tx + 5, by1 + 5), radius=3,
                              fill=(255, 248, 210, 255), outline=(20, 28, 36, 255), width=2)

    # Reel progress bar
    py0, py1 = by1 + 14, by1 + 30
    painter.rounded_rectangle((bx0, py0, bx1, py1), radius=6, fill=(24, 36, 46, 230),
                              outline=(120, 190, 205, 180), width=1)
    fill_w = max(0, int((bar_w - 4) * max(0.0, min(1.0, fishing.progress))))
    if fill_w > 0:
        painter.rounded_rectangle((bx0 + 2, py0 + 2, bx0 + 2 + fill_w, py1 - 2),
                                  radius=5, fill=(95, 225, 245, 240))
    painter.text((bx1 - 95, py0 - 2), f"收线 {int(fishing.progress * 100)}%",
                 font=sub_f, fill=(245, 250, 255, 255))

    # Left / Right hand live indicator + controls hint
    def hand_str(val):
        if val > 0.2:
            return "后拉"
        if val < -0.2:
            return "前送"
        return "保持"

    risk_txt = ""
    if fishing.snap_risk > 0.08:
        risk_txt = f"  断线风险:{int(fishing.snap_risk * 100)}%"
    elif fishing.slack_risk > 0.08:
        risk_txt = f"  脱钩风险:{int(fishing.slack_risk * 100)}%"

    hint = f"左手:{hand_str(fishing.left_hand)}  右手:{hand_str(fishing.right_hand)}  |  后拉=拉杆  前推=送杆  X=放弃{risk_txt}"
    painter.text((x0 + 24, y1 - 30), hint, font=sub_f, fill=(195, 225, 230, 255))
    return image


def draw_choice(choice, width, height):
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    painter = ImageDraw.Draw(image)
    margin = int(width * 0.08)
    panel_w = int(width * 0.54)
    count = max(1, len(choice.options))
    row_h = min(height // 11, max(32, (height - margin * 2 - 110) // count))
    x0, y0 = margin, max(margin, (height - (row_h * count + 84)) // 2)
    x1, y1 = x0 + panel_w, y0 + row_h * count + 80
    painter.rounded_rectangle((x0, y0, x1, y1), radius=14, fill=(10, 16, 22, 230),
                              outline=(200, 180, 120, 220), width=2)
    title = font(max(16, height // 40))
    painter.text((x0 + 20, y0 + 12), choice.title, font=title, fill=(240, 220, 160, 255))
    row_font = font(max(14, int(row_h * 0.48)))
    for index, (label, val) in enumerate(choice.options):
        top = y0 + 56 + index * row_h
        if index == choice.index:
            painter.rounded_rectangle((x0 + 12, top, x1 - 12, top + row_h - 4),
                                      radius=8, fill=(90, 76, 30, 235))
        text_x = x0 + 26
        if isinstance(val, tuple) and len(val) == 3 and all(isinstance(c, (int, float)) for c in val):
            rgb = tuple(int(max(0, min(1, c)) * 255) for c in val) + (255,)
            sw = max(18, row_h - 16)
            painter.rounded_rectangle((x0 + 24, top + 6, x0 + 24 + sw, top + row_h - 10),
                                      radius=4, fill=rgb, outline=(240, 240, 240, 220), width=1)
            text_x = x0 + 36 + sw
        painter.text((text_x, top + 6), label, font=row_font, fill=(245, 240, 230, 255))
    return image
