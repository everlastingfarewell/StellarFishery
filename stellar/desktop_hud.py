"""Right-hand instrument panel. Drawing and hit testing share pixel coordinates."""
from dataclasses import dataclass

from PIL import ImageDraw

from .overlay import font


PAGES = ("", "时间", "风力与天气", "模型精度", "环境光遮蔽", "级联阴影",
         "水面光学", "观察点", "摄影", "线框视图")
PLACES = ("栈桥", "营地", "浅海", "中层", "深海")


@dataclass(frozen=True)
class Slider:
    label: str
    value: int
    maximum: int
    display: str


class Instruments:
    def __init__(self, controller):
        self.ctrl = controller
        self.page = 0
        self.drag = None
        self.rate = 1.
        self.destination = 0

    def open(self, page):
        self.page = page
        self.drag = None
        if page == 7:
            self.destination = self.ctrl.teleport_idx

    def controls(self):
        r = self.ctrl.ren
        clock = self.ctrl.app.game.clock
        if self.page == 1:
            return (Slider("时刻", clock.minute_of_day, 1439, clock.label()[:5]),
                    Slider("时间流速", round(self.rate * 10), 40, f"{self.rate:.1f} ×"))
        if self.page == 2:
            return (Slider("风速", round(r.wind_speed * 10), 420, f"{r.wind_speed:.1f} m/s"),)
        if self.page == 3:
            return (Slider("Loop 细分上限", r.subdiv_level, 2, f"L{r.subdiv_level}"),)
        if self.page in (4, 5):
            strength = (r.ao_strength * r.ssao_enabled if self.page == 4
                        else r.shadow_strength * r.csm_enabled)
            return (Slider("强度", round(strength * 100), 100, f"{strength:.0%}"),)
        if self.page == 6:
            return (Slider("基础反射率", round(r.reflectance * 1000), 500, f"{r.reflectance:.1%}"),
                    Slider("屏幕空间反射", int(r.ssr_enabled), 1, "开" if r.ssr_enabled else "关"),
                    Slider("水底焦散", int(r.caustics_enabled), 1, "开" if r.caustics_enabled else "关"),
                    Slider("泡沫", int(r.foam_enabled), 1, "开" if r.foam_enabled else "关"))
        if self.page == 7:
            return (Slider("位置", self.destination, 4, PLACES[self.destination]),)
        if self.page == 8:
            return (Slider("曝光", round(r.exposure * 100) - 10, 290, f"{r.exposure:.2f}"),)
        if self.page == 9:
            return (Slider("显示线框", int(r.wireframe), 1, "开" if r.wireframe else "关"),)
        return ()

    def adjust(self, row, value):
        r = self.ctrl.ren
        clock = self.ctrl.app.game.clock
        if self.page == 1:
            if row == 0:
                clock.set_minute(value)
            else:
                self.rate = value / 10
        elif self.page == 2:
            r.set_wind(value / 10)
        elif self.page == 3:
            r.subdiv_level = value
        elif self.page == 4:
            r.ssao_enabled = value > 0
            r.ao_strength = value / 100 if value else 1.
        elif self.page == 5:
            r.csm_enabled = value > 0
            r.shadow_strength = value / 100 if value else 1.
        elif self.page == 6:
            if row == 0:
                r.reflectance = value / 1000
            else:
                setattr(r, ("", "ssr_enabled", "caustics_enabled", "foam_enabled")[row], bool(value))
        elif self.page == 7:
            self.destination = value
        elif self.page == 8:
            r.exposure = (value + 10) / 100
        elif self.page == 9:
            if r.supports_wireframe:
                r.wireframe = bool(value)
            else:
                self.ctrl.notify("当前驱动不支持线框")

    def layout(self):
        w, h = self.ctrl.ren.width, self.ctrl.ren.height
        u = max(5, min(w // 70, h // 34, 26))
        return w - w // 3, w - w // 3 + u, w - u, u

    def move(self, x):
        _, left, right, _ = self.layout()
        row = self.drag
        scale = self.controls()[row]
        value = round(scale.maximum * max(0., min(1., (x - left) / (right - left))))
        if value != scale.value:
            self.adjust(row, value)

    def scroll(self, x, y, step):
        edge, _, _, u = self.layout()
        if x < edge:
            return False
        for i, slider in enumerate(self.controls()):
            if abs(y - (7.5 + 4*i)*u) < 1.8*u:
                self.adjust(i, min(slider.maximum, max(0, slider.value + step)))
                break
        return True

    def press(self, x, y):
        edge, left, right, u = self.layout()
        if x < edge:
            return False
        if x > right - 2*u and y < 3*u:
            self.open(0)
            return True
        for i, control in enumerate(self.controls()):
            if abs(y - (8 + 4*i)*u) < u:
                self.drag = i
                self.move(x)
                return True
        if 10*u < y < 13*u and left <= x <= right:
            if self.page == 7:
                self.ctrl.teleport_to(self.destination)
            elif self.page == 8:
                self.ctrl.save_screenshot(clean=True)
        return True

    def draw(self, image, status, stats):
        if not self.page and not (status or stats):
            return
        w, h = image.size
        edge, left, right, u = self.layout()
        d = ImageDraw.Draw(image)
        gold, pale, muted = "#ffda82", "#f3f6ff", "#abc8eb"

        def label(x, y, text, color=pale, size=1., anchor="lm"):
            f = font(max(5, round(size*u)))
            if d.textlength(text, font=f) > right-left:
                f = font(max(4, int(size*u*(right-left) / d.textlength(text, font=f))))
            d.text((x, round(y*u)), text, fill=color, font=f, anchor=anchor)

        if not self.page:
            d.rectangle((edge, 0, w, round((4.4 if stats and status else 2.5)*u)), (10, 26, 50, 207))
            label(left, 1.25, status, pale, .88)
            if stats:
                label(left, 3.15 if status else 1.25, stats, muted, .85)
            return
        d.rectangle((edge, 0, w, h), (10, 24, 49, 231))
        label(left, 1.65, f"{self.page}   {PAGES[self.page]}", gold, 1.28)
        label(right, 1.65, "×", pale, 1.5, "rm")
        d.line((left, 3*u, right, 3*u), "#5675a3")
        r = self.ctrl.ren
        clock = self.ctrl.app.game.clock
        label(left, 4.2, f"{clock.label()}    {r.weather}    {r.wind_speed:.1f} m/s", muted, .88)
        for i, control in enumerate(self.controls()):
            y = (8 + i*4)*u
            label(left, y/u-1.42, control.label)
            label(right, y/u-1.42, control.display, gold, 1., "rm")
            x = round(left + (right-left) * control.value / control.maximum)
            d.line((left, y, right, y), "#4c6586", max(2, u//6))
            d.line((left, y, x, y), "#91cfe9", max(2, u//6))
            radius = max(2, round(u*.34))
            d.ellipse((x-radius, y-radius, x+radius, y+radius), gold if self.drag == i else pale)
        if self.page == 1:
            label(left, 15, f"天文潮位    {self.ctrl.app.game.sea_level:+.2f} m", muted)
        if self.page == 2:
            label(left, 9.4, "0", muted, .8)
            label(right, 9.4, "42 m/s", muted, .8, "rm")
            label(left, 12, f"相对风力   {r.wind_speed / 4.2:.2f} ×", gold)
            label(left, 14, "风速超过 8.4 m/s 时，远海随机出现大浪", muted, .8)
        if self.page in (7, 8):
            d.rectangle((left, 10*u, right, 13*u), fill="#345687")
            label((left+right)//2, 11.5, "前往观察点" if self.page == 7 else "保存无界面截图", pale, 1., "mm")
        d.line((left, h-6*u, right, h-6*u), "#5675a3")
        label(left, h/u-4.7, status, pale, .85)
        if stats:
            label(left, h/u-3.2, stats, muted, .8)
        label(left, h/u-1.45, "滚轮微调    1–9 切换    Esc 关闭", muted, .82)
