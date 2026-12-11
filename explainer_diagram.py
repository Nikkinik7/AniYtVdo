"""
EXPLAINER mode: turns a topic ("how a petrol pump works") into an animated,
labelled diagram video that stays in sync with the Malayalam narration.

The LLM describes each scene as a list of diagram elements in a 0..100 "world"
(x = left->right, y = top->bottom, the screen is tall so y reaches 100 at the
bottom of the frame). Each element appears at a moment of the scene (`t`, 0..1),
and the camera moves between the scene cameras, so the picture reacts to the
narration instead of sitting still.
"""
import math
import re
import textwrap

import numpy as np
from PIL import Image, ImageDraw

import animator_2d as A
from audio_timeline import FPS, FrameWriter, build_timeline

WIDTH, HEIGHT = 1080, 1920
SS = 2  # supersampling factor for smooth edges
MAX_ELEMENTS = 30
DEFAULT_CAM = {"x": 50.0, "y": 45.0, "zoom": 1.0}
ELEMENT_TYPES = {
    "box", "circle", "pipe", "arrow", "text", "callout", "highlight",
    "tank", "spinner", "display", "car", "polygon",
}


# ---------------------------------------------------------------- helpers
def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _ease(t):
    t = _clamp(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _num(v, default, lo=-200.0, hi=300.0):
    try:
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return default
        return _clamp(f, lo, hi)
    except Exception:
        return default


def _color(v, default=None):
    """Accepts '#rrggbb', '#rgb', or [r,g,b]; returns (r,g,b) or default."""
    if v is None:
        return default
    if isinstance(v, str):
        s = v.strip().lstrip("#")
        if len(s) == 3:
            s = "".join(c * 2 for c in s)
        if re.fullmatch(r"[0-9a-fA-F]{6}", s):
            return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
        return default
    if isinstance(v, (list, tuple)) and len(v) >= 3:
        return A.safe_rgb(v, default or (120, 140, 180))
    return default


def _darker(rgb, k=0.7):
    return tuple(int(c * k) for c in rgb)


def _points(raw, limit=12):
    pts = []
    if isinstance(raw, list):
        for p in raw[:limit]:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                pts.append((_num(p[0], 0.0), _num(p[1], 0.0)))
    return pts


def wrap_by_pixels(text: str, font, max_px: float):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if not cur or font.getlength(trial) <= max_px:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


class Camera:
    def __init__(self, x=50.0, y=45.0, zoom=1.0):
        self.x = _num(x, 50.0, 0, 100)
        self.y = _num(y, 45.0, 0, 100)
        self.zoom = _num(zoom, 1.0, 0.5, 3.0)

    @classmethod
    def from_spec(cls, spec):
        s = spec if isinstance(spec, dict) else DEFAULT_CAM
        return cls(s.get("x", 50.0), s.get("y", 45.0), s.get("zoom", 1.0))

    @staticmethod
    def lerp(a, b, t):
        return Camera(
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.zoom + (b.zoom - a.zoom) * t,
        )


class Transform:
    """World (0..100) -> supersampled pixel space for one camera position."""

    def __init__(self, cam: Camera):
        self.cam = cam
        self.zx = WIDTH * SS / 100.0 * cam.zoom
        self.zy = HEIGHT * SS / 100.0 * cam.zoom
        self.cx_px = WIDTH * SS / 2.0
        # The caption band covers the bottom ~20% of the frame, so the camera focus sits at
        # 40% of the height (the middle of the free area) instead of the true centre.
        self.cy_px = HEIGHT * SS * 0.47

    def px(self, x, y):
        return ((x - self.cam.x) * self.zx + self.cx_px, (y - self.cam.y) * self.zy + self.cy_px)

    def len_x(self, v):
        return v * self.zx

    def len_y(self, v):
        return v * self.zy



# ---------------------------------------------------------------- renderer
class DiagramRenderer:
    def __init__(self):
        self._font_cache = {}
        self.font_hook = A.load_malayalam_font(38)
        self.font_caption = A.load_malayalam_font(44)
        self.font_end_title = A.load_malayalam_font(40)
        self.font_end_sub = A.load_malayalam_font(32)
        self.base_bg = self._make_base_background()

    def _make_base_background(self):
        h, w = HEIGHT * SS, WIDTH * SS
        top = np.array([226, 242, 255], dtype=np.float32)
        bottom = np.array([255, 248, 232], dtype=np.float32)
        t = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        grad = top * (1 - t) + bottom * t
        arr = np.repeat(grad[:, None, :], w, axis=1).astype(np.uint8)
        return Image.fromarray(arr, "RGB")

    def font(self, size_px: float, text: str = ""):
        size = max(10, int(round(size_px)))
        is_ml = bool(re.search(r"[\u0D00-\u0D7F]", text)) or text == ""
        key = (size, is_ml)
        if key not in self._font_cache:
            self._font_cache[key] = A.load_malayalam_font(size) if is_ml else A.load_latin_font(size)
        return self._font_cache[key]


def _draw_text_lines(d, center_px, lines, font, fill, line_gap, anchor="mm"):
    cx, cy = center_px
    total_h = (len(lines) - 1) * line_gap
    y = cy - total_h / 2.0
    for ln in lines:
        d.text((cx, y), ln, font=font, fill=fill, anchor=anchor)
        y += line_gap


def _draw_grid(d, xf: Transform):
    # faint dotted grid that pans/zooms with the camera
    for gx in range(0, 101, 5):
        for gy in range(0, 101, 5):
            x_px, y_px = xf.px(gx, gy)
            if -10 <= x_px <= WIDTH * SS + 10 and -10 <= y_px <= HEIGHT * SS + 10:
                r = max(1, int(1.6 * SS * xf.cam.zoom))
                d.ellipse([x_px - r, y_px - r, x_px + r, y_px + r], fill=(200, 216, 232))


def _polyline_length(pts):
    segs, total = [], 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        l = math.hypot(b[0] - a[0], b[1] - a[1])
        segs.append((a, b, l))
        total += l
    return segs, total


def _point_on_path(segs, total, u):
    target = _clamp(u, 0.0, 1.0) * total
    walked = 0.0
    for a, b, l in segs:
        if l <= 0:
            continue
        if walked + l >= target:
            f = (target - walked) / l
            return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
        walked += l
    return segs[-1][1] if segs else (0, 0)


# ---------------------------------------------------------------- element drawers
def draw_box(d, el, xf, sc, R, t_sec):
    x, y = _num(el.get("x"), 0.0), _num(el.get("y"), 0.0)
    w, h = _num(el.get("w"), 10.0, 0, 200), _num(el.get("h"), 10.0, 0, 200)
    ccx, ccy = x + w / 2, y + h / 2
    x0, y0 = xf.px(ccx - w * sc / 2, ccy - h * sc / 2)
    x1, y1 = xf.px(ccx + w * sc / 2, ccy + h * sc / 2)
    rad = max(0, int(xf.len_x(_num(el.get("radius"), 2.0, 0, 50)) * sc))
    fill = _color(el.get("fill"), (255, 255, 255))
    outline = _color(el.get("outline"), (60, 70, 90))
    ow = max(0, int(round(_num(el.get("outline_w"), 3.0, 0, 20) * SS * xf.cam.zoom)))
    d.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=fill, outline=outline if ow else None, width=ow)
    _label(d, el, xf, (x0 + x1) / 2, (y0 + y1) / 2, (y1 - y0), R)


def _label(d, el, xf, cx_px, cy_px, box_h_px, R):
    text = A.strip_unsupported_glyphs(el.get("label", ""))
    if not text:
        return
    size_units = _num(el.get("label_size"), 3.2, 0.8, 12)
    size_px = size_units * (WIDTH / 100.0) * SS * xf.cam.zoom * 1.0
    font = R.font(size_px, text)
    color = _color(el.get("label_color"), (30, 41, 59))
    pos = str(el.get("label_pos", "center")).lower()
    max_px = xf.len_x(_num(el.get("w"), 40.0, 5, 200)) * 0.9 if el.get("w") else WIDTH * SS * 0.8
    lines = wrap_by_pixels(text, font, max_px)[:3]
    gap = size_px * 1.25
    if pos == "top":
        cy = cy_px - box_h_px / 2 - gap * (len(lines) / 2.0 + 0.4)
    elif pos == "below":
        cy = cy_px + box_h_px / 2 + gap * (len(lines) / 2.0 + 0.4)
    else:
        cy = cy_px
    _draw_text_lines(d, (cx_px, cy), lines, font, color, gap)


def draw_circle(d, el, xf, sc, R, t_sec):
    cx, cy = _num(el.get("x"), 50.0), _num(el.get("y"), 50.0)
    r = _num(el.get("r"), 4.0, 0, 100) * sc
    px, py = xf.px(cx, cy)
    rr = xf.len_x(r)
    fill = _color(el.get("fill"), (255, 255, 255))
    outline = _color(el.get("outline"), None)
    ow = max(0, int(round(_num(el.get("outline_w"), 3.0, 0, 20) * SS * xf.cam.zoom))) if outline else 0
    d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=fill, outline=outline, width=ow)
    _label(d, el, xf, px, py, rr * 2, R)


def draw_pipe(d, el, xf, prog_local, t_sec, R):
    pts = [xf.px(x, y) for x, y in _points(el.get("points"))]
    if len(pts) < 2:
        return
    width = max(3, int(xf.len_x(_num(el.get("width"), 1.2, 0.2, 10))))
    color = _color(el.get("color"), (90, 110, 130))
    edge = _darker(color, 0.62)
    d.line(pts, fill=edge, width=width + max(3, width // 3), joint="curve")
    d.line(pts, fill=color, width=width, joint="curve")
    for p in (pts[0], pts[-1]):
        rr = width / 2.0
        d.ellipse([p[0] - rr, p[1] - rr, p[0] + rr, p[1] + rr], fill=color)

    flow = el.get("flow")
    if isinstance(flow, dict) or flow is True:
        flow = flow if isinstance(flow, dict) else {}
        count = int(_clamp(_num(flow.get("count"), 6, 1, 20), 1, 20))
        speed = _num(flow.get("speed"), 0.35, 0.02, 3.0)
        fcol = _color(flow.get("color"), (255, 255, 255))
        segs, total = _polyline_length(pts)
        if total > 0:
            rr = max(3, int(xf.len_x(0.55) * 0.5))
            for k in range(count):
                u = (t_sec * speed + k / float(count)) % 1.0
                px, py = _point_on_path(segs, total, u)
                d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=fcol, outline=edge, width=max(1, rr // 3))


def draw_arrow(d, el, xf, prog_local, t_sec, R):
    pts = [xf.px(x, y) for x, y in _points(el.get("points"))]
    if len(pts) < 2:
        return
    color = _color(el.get("color"), (30, 41, 59))
    width = max(3, int(xf.len_x(_num(el.get("width"), 0.5, 0.1, 5))))
    d.line(pts, fill=color, width=width, joint="curve")
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    ang = math.atan2(y1 - y0, x1 - x0)
    head = max(14, width * 3.2)
    p1 = (x1 - head * math.cos(ang - 0.45), y1 - head * math.sin(ang - 0.45))
    p2 = (x1 - head * math.cos(ang + 0.45), y1 - head * math.sin(ang + 0.45))
    d.polygon([(x1, y1), p1, p2], fill=color)


def draw_text(d, el, xf, prog_local, t_sec, R):
    text = A.strip_unsupported_glyphs(el.get("text", ""))
    if not text:
        return
    x, y = _num(el.get("x"), 50.0), _num(el.get("y"), 50.0)
    px, py = xf.px(x, y)
    size_px = _num(el.get("size"), 5.0, 1, 20) * (WIDTH / 100.0) * SS * xf.cam.zoom * 1.0
    font = R.font(size_px, text)
    color = _color(el.get("color"), (15, 23, 42))
    max_px = xf.len_x(_num(el.get("w"), 80.0, 5, 200))
    lines = wrap_by_pixels(text, font, max_px)[:4]
    gap = size_px * 1.2
    if el.get("bg"):
        widest = max(font.getlength(ln) for ln in lines)
        pad = size_px * 0.5
        bg = _color(el.get("bg"), (255, 255, 255))
        d.rounded_rectangle(
            [px - widest / 2 - pad, py - gap * len(lines) / 2 - pad * 0.6,
             px + widest / 2 + pad, py + gap * len(lines) / 2 + pad * 0.6],
            radius=int(size_px * 0.6), fill=bg,
        )
    align = str(el.get("align", "center")).lower()
    if align == "left":
        y_ = py - gap * (len(lines) - 1) / 2.0
        for ln in lines:
            d.text((px, y_), ln, font=font, fill=color, anchor="lm")
            y_ += gap
    else:
        _draw_text_lines(d, (px, py), lines, font, color, gap)


def draw_callout(d, el, xf, prog_local, t_sec, R):
    ax, ay = _num(el.get("x"), 50.0), _num(el.get("y"), 50.0)
    bx, by = _num(el.get("to_x"), ax + 15.0), _num(el.get("to_y"), ay - 10.0)
    text = A.strip_unsupported_glyphs(el.get("text", ""))
    if not text:
        return
    ap = xf.px(ax, ay)
    bp = xf.px(bx, by)
    size_px = _num(el.get("size"), 3.6, 1, 12) * (WIDTH / 100.0) * SS * xf.cam.zoom * 1.0
    font = R.font(size_px, text)
    lines = wrap_by_pixels(text, font, xf.len_x(_num(el.get("w"), 36.0, 10, 90)))[:3]
    gap = size_px * 1.2
    widest = max(font.getlength(ln) for ln in lines)
    pad_x, pad_y = size_px * 0.7, size_px * 0.5
    bw, bh = widest + pad_x * 2, gap * len(lines) + pad_y * 2
    color = _color(el.get("color"), (15, 23, 42))
    fill = _color(el.get("fill"), (255, 255, 255))
    edge = _color(el.get("outline"), (30, 41, 59))
    d.line([ap, bp], fill=edge, width=max(3, int(3 * SS * xf.cam.zoom)))
    rr = max(4, int(7 * SS * xf.cam.zoom))
    d.ellipse([ap[0] - rr, ap[1] - rr, ap[0] + rr, ap[1] + rr], fill=fill, outline=edge, width=max(2, rr // 3))
    d.rounded_rectangle([bp[0] - bw / 2, bp[1] - bh / 2, bp[0] + bw / 2, bp[1] + bh / 2],
                        radius=int(bh * 0.3), fill=fill, outline=edge, width=max(2, int(3 * SS * xf.cam.zoom)))
    _draw_text_lines(d, bp, lines, font, color, gap)


def draw_highlight(d, el, xf, prog_local, t_sec, R):
    x, y = _num(el.get("x"), 50.0), _num(el.get("y"), 50.0)
    r = _num(el.get("r"), 5.0, 0.5, 60)
    px, py = xf.px(x, y)
    pulse = 1.0 + 0.10 * math.sin(t_sec * 4.0)
    rr = xf.len_x(r) * pulse
    color = _color(el.get("color"), (239, 68, 68))
    width = max(4, int(5 * SS * xf.cam.zoom))
    d.ellipse([px - rr, py - rr, px + rr, py + rr], outline=color, width=width)


def draw_tank(d, el, xf, prog_local, t_sec, R):
    x, y = _num(el.get("x"), 10.0), _num(el.get("y"), 60.0)
    w, h = _num(el.get("w"), 20.0, 1, 200), _num(el.get("h"), 20.0, 1, 200)
    x0, y0 = xf.px(x, y)
    x1, y1 = xf.px(x + w, y + h)
    rad = max(4, int(xf.len_x(2.5)))
    container = _color(el.get("container"), (203, 213, 225))
    outline = _color(el.get("outline"), (71, 85, 105))
    ow = max(3, int(4 * SS * xf.cam.zoom))
    d.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=container, outline=outline, width=ow)

    lf = _clamp(_num(el.get("level_from"), 0.0, 0, 1), 0, 1)
    lt = _clamp(_num(el.get("level_to"), lf, 0, 1), 0, 1)
    start = _num(el.get("t"), 0.0, 0, 1)
    u = _clamp((prog_local - start) / max(0.05, 1.0 - start), 0.0, 1.0)
    level = lf + (lt - lf) * _ease(u)
    if level > 0.01:
        inset = ow + 2
        liquid_top = y1 - inset - (y1 - y0 - 2 * inset) * level
        liquid = _color(el.get("liquid"), (255, 193, 7))
        d.rounded_rectangle([x0 + inset, liquid_top, x1 - inset, y1 - inset], radius=max(2, rad - inset),
                            fill=liquid)
        # gentle surface wave
        amp = max(3, int(6 * SS * xf.cam.zoom))
        wave_pts = []
        for i in range(0, 13):
            px_ = x0 + inset + (x1 - x0 - 2 * inset) * i / 12.0
            wave_pts.append((px_, liquid_top + amp * math.sin(t_sec * 5 + i * 0.9)))
        d.line(wave_pts, fill=_darker(liquid, 0.85), width=max(2, ow // 2), joint="curve")
    _label(d, el, xf, (x0 + x1) / 2, (y0 + y1) / 2, y1 - y0, R)


def draw_spinner(d, el, xf, prog_local, t_sec, R):
    cx, cy = _num(el.get("x"), 50.0), _num(el.get("y"), 50.0)
    r = _num(el.get("r"), 4.0, 0.5, 40)
    teeth = int(_clamp(_num(el.get("teeth"), 8, 3, 24), 3, 24))
    speed = _num(el.get("speed"), 0.6, -4, 4)  # turns per second
    px, py = xf.px(cx, cy)
    R_px = xf.len_x(r)
    color = _color(el.get("color"), (100, 116, 139))
    edge = _darker(color, 0.6)
    ang0 = t_sec * speed * 2 * math.pi
    poly = []
    for i in range(teeth * 2):
        a = ang0 + i * math.pi / teeth
        rad = R_px if i % 2 == 0 else R_px * 0.78
        poly.append((px + rad * math.cos(a), py + rad * math.sin(a)))
    d.polygon(poly, fill=color, outline=edge)
    hub = R_px * 0.32
    d.ellipse([px - hub, py - hub, px + hub, py + hub], fill=(248, 250, 252), outline=edge, width=max(2, int(3 * SS)))
    _label(d, el, xf, px, py, R_px * 2, R)


def draw_display(d, el, xf, prog_local, t_sec, R):
    x, y = _num(el.get("x"), 50.0), _num(el.get("y"), 50.0)
    w, h = _num(el.get("w"), 14.0, 1, 200), _num(el.get("h"), 7.0, 1, 200)
    x0, y0 = xf.px(x, y)
    x1, y1 = xf.px(x + w, y + h)
    d.rounded_rectangle([x0, y0, x1, y1], radius=max(4, int(xf.len_x(1.0))),
                        fill=_color(el.get("fill"), (15, 23, 42)),
                        outline=_color(el.get("outline"), (148, 163, 184)), width=max(3, int(3 * SS * xf.cam.zoom)))
    text = A.strip_unsupported_glyphs(el.get("text", "0.00"))
    size_px = min(h * xf.zy * 0.55, w * xf.zx * 0.16)
    font = R.font(size_px, text)
    d.text(((x0 + x1) / 2, (y0 + y1) / 2), text, font=font,
           fill=_color(el.get("color"), (74, 222, 128)), anchor="mm")
    if el.get("label"):
        _label(d, el, xf, (x0 + x1) / 2, (y0 + y1) / 2, y1 - y0, R)


def draw_car(d, el, xf, prog_local, t_sec, R):
    x, y = _num(el.get("x"), 60.0), _num(el.get("y"), 78.0)
    w = _num(el.get("w"), 34.0, 5, 150)
    h = w * 0.42
    body = _color(el.get("color"), (239, 68, 68))
    edge = _darker(body, 0.55)
    bx0, by0 = xf.px(x, y + h * 0.25)
    bx1, by1 = xf.px(x + w, y + h * 0.80)
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=int(xf.len_x(w * 0.08)), fill=body, outline=edge,
                        width=max(3, int(3 * SS * xf.cam.zoom)))
    cx0, cy0 = xf.px(x + w * 0.24, y - h * 0.05)
    cx1, cy1 = xf.px(x + w * 0.74, y + h * 0.28)
    d.rounded_rectangle([cx0, cy0, cx1, cy1], radius=int(xf.len_x(w * 0.06)),
                        fill=(186, 230, 253), outline=edge, width=max(3, int(3 * SS * xf.cam.zoom)))
    for wx in (x + w * 0.22, x + w * 0.78):
        wxp, wyp = xf.px(wx, y + h * 0.82)
        rr = xf.len_x(w * 0.11)
        d.ellipse([wxp - rr, wyp - rr, wxp + rr, wyp + rr], fill=(30, 41, 59), outline=(15, 23, 42),
                  width=max(3, int(3 * SS * xf.cam.zoom)))
        rr2 = rr * 0.45
        d.ellipse([wxp - rr2, wyp - rr2, wxp + rr2, wyp + rr2], fill=(203, 213, 225))
    _label(d, el, xf, (bx0 + bx1) / 2, (by0 + by1) / 2, by1 - by0, R)


def draw_polygon(d, el, xf, prog_local, t_sec, R):
    pts = [xf.px(x, y) for x, y in _points(el.get("points"))]
    if len(pts) < 3:
        return
    fill = _color(el.get("fill"), (203, 213, 225))
    outline = _color(el.get("outline"), None)
    d.polygon(pts, fill=fill, outline=outline)


DRAWERS = {
    "box": draw_box,
    "circle": draw_circle,
    "pipe": draw_pipe,
    "arrow": draw_arrow,
    "text": draw_text,
    "callout": draw_callout,
    "highlight": draw_highlight,
    "tank": draw_tank,
    "spinner": draw_spinner,
    "display": draw_display,
    "car": draw_car,
    "polygon": draw_polygon,
}


def sanitize_elements(elements, scene_idx=0):
    """Clean LLM output: drop unknown types, clamp numbers, give every element a reveal time."""
    clean = []
    if not isinstance(elements, list):
        return clean
    for el in elements[:MAX_ELEMENTS]:
        if not isinstance(el, dict):
            continue
        etype = str(el.get("type", "")).lower().strip()
        if etype not in ELEMENT_TYPES:
            continue
        el = dict(el)
        el["type"] = etype
        clean.append(el)
    n = len(clean)
    for i, el in enumerate(clean):
        if "t" not in el:
            el["t"] = 0.04 + 0.62 * (i / max(1, n - 1))
        el["t"] = _num(el.get("t"), 0.0, 0.0, 0.95)
    return clean


def draw_element(d, el, xf, prog, t_sec, R):
    if prog < el.get("t", 0.0):
        return
    drawer = DRAWERS.get(el.get("type"))
    if drawer is None:
        return
    local = (prog - el.get("t", 0.0)) / max(0.05, 1.0 - el.get("t", 0.0))
    sc = 0.82 + 0.18 * _ease((prog - el.get("t", 0.0)) / 0.10)
    try:
        if el["type"] in ("box", "circle"):
            drawer(d, el, xf, sc, R, t_sec)
        else:
            drawer(d, el, xf, local, t_sec, R)
    except Exception as e:  # never let one bad element kill the whole video
        print(f"[Explainer] element skipped ({el.get('type')}): {e}")


# ---------------------------------------------------------------- full render
def _caption_frame(frame: Image.Image, text: str, font):
    clean = A.strip_unsupported_glyphs(text)
    if not clean:
        return frame
    d = ImageDraw.Draw(frame)
    # Captions sit in the TOP safe zone under the hook banner: YouTube draws the channel name,
    # title and description over the bottom of a Short, so nothing important goes there.
    x0, y0, x1, y1 = 60, 250, WIDTH - 60, 450
    d.rounded_rectangle([x0, y0, x1, y1], radius=30, fill=(15, 23, 42), outline=(56, 189, 248), width=4)
    lines = wrap_by_pixels(clean, font, (x1 - x0) - 80)[:3]
    gap = 58
    cy = (y0 + y1) / 2.0
    _draw_text_lines(d, ((x0 + x1) / 2.0, cy), lines, font, (255, 255, 255), gap)
    return frame


def render_explainer_video(scenes: list, temp_dir: str, output_mp4: str,
                           end_screen_text: str = "", text_hook: str = ""):
    A.require_malayalam_font()
    entries, voice_wav, bgm_wav, total_sec = build_timeline(scenes, temp_dir)
    R = DiagramRenderer()
    caption_font = A.load_malayalam_font(44)

    writer = FrameWriter(output_mp4, voice_wav, bgm_wav)
    prev_cam = None
    global_frame = 0
    last_idx = len(entries) - 1
    try:
        for si, entry in enumerate(entries):
            sc = entry["scene"]
            n = entry["n"]
            elements = sanitize_elements(sc.get("elements", []), si)
            cam_end = Camera.from_spec(sc.get("camera"))
            cam_start = prev_cam or cam_end
            prev_cam = cam_end
            for f in range(n):
                prog = f / float(max(1, n - 1))
                t_sec = global_frame / float(FPS)
                # camera settles in the first 35% of the scene, then holds, so the new content is framed early
                cam = Camera.lerp(cam_start, cam_end, _ease(prog / 0.35))
                xf = Transform(cam)

                img = R.base_bg.copy()
                d = ImageDraw.Draw(img)
                _draw_grid(d, xf)
                for el in elements:
                    draw_element(d, el, xf, prog, t_sec, R)

                frame = img.resize((WIDTH, HEIGHT), resample=Image.Resampling.LANCZOS)
                frame = _caption_frame(frame, sc.get("text", ""), caption_font)
                if si == 0 and text_hook:
                    frame = A.draw_opening_text_hook(frame, text_hook, R.font_hook)
                if si == last_idx and end_screen_text and prog > 0.45:
                    frame = A.draw_end_screen_overlay(frame, end_screen_text, R.font_end_title, R.font_end_sub)

                writer.write(frame.tobytes())
                global_frame += 1
        writer.close()
    except Exception:
        writer.abort()
        raise
    return total_sec
