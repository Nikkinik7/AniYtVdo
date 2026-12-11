import os
import re
import math
import textwrap
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, features
from audio_timeline import FrameWriter, build_timeline

WIDTH = 1080
HEIGHT = 1920
FPS = 30
SUPERSAMPLE = 2

ML_FONT_PATHS = [
    "/usr/share/fonts/truetype/noto/NotoSansMalayalam-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMalayalam-Regular.ttf",
]
LATIN_FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def strip_unsupported_glyphs(text: str) -> str:
    """NotoSansMalayalam ഫോണ്ടിൽ ബോക്സ് ([] tofu) ആയി വരുന്ന ഇമോജികൾ നീക്കം ചെയ്യുന്നു"""
    if not text:
        return ""
    cleaned = re.sub(r"[\U00010000-\U0010FFFF\u2600-\u27BF\uFE0F]", "", str(text))
    return re.sub(r"\s+", " ", cleaned).strip()


def safe_rgb(val, default=(120, 140, 180)) -> tuple:
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        try:
            r = max(0, min(255, int(val[0])))
            g = max(0, min(255, int(val[1])))
            b = max(0, min(255, int(val[2])))
            return (r, g, b)
        except Exception:
            return default
    return default


def blend_rgb(base_rgb: tuple, overlay_rgb: tuple, alpha: float) -> tuple:
    return tuple(
        int(round(base_rgb[i] * (1.0 - alpha) + overlay_rgb[i] * alpha))
        for i in range(3)
    ) + (255,)


def load_malayalam_font(size: int) -> ImageFont.FreeTypeFont:
    has_raqm = features.check("raqm")
    layout_engine = ImageFont.Layout.RAQM if has_raqm else ImageFont.Layout.BASIC
    for path in ML_FONT_PATHS + LATIN_FONT_PATHS:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size, layout_engine=layout_engine)
            except Exception:
                return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def require_malayalam_font() -> str:
    """Fail loudly (instead of drawing tofu boxes) when the Malayalam font is missing."""
    for path in ML_FONT_PATHS:
        if os.path.exists(path):
            return path
    raise RuntimeError(
        "Malayalam font not found. Install it with: "
        "sudo apt-get install fonts-noto-core libraqm0 "
        "(expected /usr/share/fonts/truetype/noto/NotoSansMalayalam-Bold.ttf)"
    )


def load_latin_font(size: int) -> ImageFont.FreeTypeFont:
    for path in LATIN_FONT_PATHS + ML_FONT_PATHS:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_vector_primitives(
    draw: ImageDraw.ImageDraw,
    shapes: list,
    map_x,
    map_y,
    scale_val,
    default_outline=(28, 25, 36, 255),
    outline_width: int = 4,
):
    if not isinstance(shapes, list):
        return

    for sh in shapes[:22]:
        if not isinstance(sh, dict):
            continue
        stype = str(sh.get("type", "ellipse")).lower().strip()
        fill_rgb = safe_rgb(sh.get("fill"), (180, 200, 220))
        fill_col = fill_rgb + (255,)
        has_outline = sh.get("outline", True)
        out_col = default_outline if has_outline else None
        ow = max(1, int(outline_width)) if has_outline else 0

        try:
            if stype in ("ellipse", "circle"):
                x1, x2 = map_x(sh.get("x1", -20)), map_x(sh.get("x2", 20))
                y1, y2 = map_y(sh.get("y1", -20)), map_y(sh.get("y2", 20))
                bx0, bx1 = min(x1, x2), max(x1, x2)
                by0, by1 = min(y1, y2), max(y1, y2)
                if bx1 - bx0 < 2:
                    bx1 = bx0 + 2
                if by1 - by0 < 2:
                    by1 = by0 + 2
                draw.ellipse([bx0, by0, bx1, by1], fill=fill_col, outline=out_col, width=ow)

            elif stype in ("rect", "rounded_rect", "box"):
                x1, x2 = map_x(sh.get("x1", -20)), map_x(sh.get("x2", 20))
                y1, y2 = map_y(sh.get("y1", -20)), map_y(sh.get("y2", 20))
                bx0, bx1 = min(x1, x2), max(x1, x2)
                by0, by1 = min(y1, y2), max(y1, y2)
                if bx1 - bx0 < 2:
                    bx1 = bx0 + 2
                if by1 - by0 < 2:
                    by1 = by0 + 2
                rad = max(0, int(scale_val(sh.get("radius", 6))))
                draw.rounded_rectangle([bx0, by0, bx1, by1], radius=rad, fill=fill_col, outline=out_col, width=ow)

            elif stype == "polygon":
                raw_pts = sh.get("points", [])
                if isinstance(raw_pts, list) and len(raw_pts) >= 3:
                    pts = []
                    for pt in raw_pts[:12]:
                        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                            pts.append((map_x(pt[0]), map_y(pt[1])))
                    if len(pts) >= 3:
                        draw.polygon(pts, fill=fill_col, outline=out_col)
                        if out_col:
                            draw.line(pts + [pts[0]], fill=out_col, width=ow)

            elif stype == "line":
                x1, y1 = map_x(sh.get("x1", -15)), map_y(sh.get("y1", 0))
                x2, y2 = map_x(sh.get("x2", 15)), map_y(sh.get("y2", 0))
                lw = max(2, int(scale_val(sh.get("width", 4))))
                draw.line([(x1, y1), (x2, y2)], fill=fill_col, width=lw)

            elif stype == "arc":
                x1, x2 = map_x(sh.get("x1", -20)), map_x(sh.get("x2", 20))
                y1, y2 = map_y(sh.get("y1", -20)), map_y(sh.get("y2", 20))
                bx0, bx1 = min(x1, x2), max(x1, x2)
                by0, by1 = min(y1, y2), max(y1, y2)
                if bx1 - bx0 < 2:
                    bx1 = bx0 + 2
                if by1 - by0 < 2:
                    by1 = by0 + 2
                st = int(sh.get("start", 0))
                en = int(sh.get("end", 180))
                lw = max(2, int(scale_val(sh.get("width", 4))))
                draw.arc([bx0, by0, bx1, by1], start=st, end=en, fill=fill_col, width=lw)
        except Exception:
            continue


def draw_coconut_tree(draw: ImageDraw.ImageDraw, base_x: int, base_y: int, trunk_h: int, dark_mode: bool = False):
    trunk_c = (42, 34, 32) if dark_mode else (112, 74, 46)
    leaf_c = (16, 46, 36) if dark_mode else (34, 128, 56)
    top_x = base_x + int(trunk_h * 0.08)
    top_y = base_y - trunk_h
    draw.line([(base_x, base_y), (top_x, top_y)], fill=trunk_c, width=22)
    dark_leaf = tuple(max(0, c - 22) for c in leaf_c)
    for ang in (-160, -125, -95, -60, -25, 10, 150):
        rad = math.radians(ang)
        length = 150 if abs(ang) in (25, 160, 10, 150) else 125
        left_pts, right_pts = [], []
        for k in range(0, 21):
            t = k / 20.0
            # frond rises out of the crown, then droops under its own weight
            x = top_x + math.cos(rad) * length * t
            y = top_y + math.sin(rad) * length * t * 0.8 + 70 * t * t
            width = 17 * math.sin(math.pi * min(1.0, t * 1.05)) ** 0.8 + 2
            nx, ny = -math.sin(rad), math.cos(rad)
            left_pts.append((x + nx * width, y + ny * width))
            right_pts.append((x - nx * width, y - ny * width))
        leaf = left_pts + right_pts[::-1]
        draw.polygon(leaf, fill=leaf_c, outline=dark_leaf)
    draw.ellipse([top_x - 9, top_y - 9, top_x + 9, top_y + 9], fill=trunk_c)


def create_dynamic_background(bg_spec: dict) -> Image.Image:
    """1560x2240 wide parallax background supporting any setting and custom vector shapes"""
    bw, bh = 1560, 2240
    if not isinstance(bg_spec, dict):
        bg_spec = {}

    setting = str(bg_spec.get("setting_name", "village_road")).lower().strip()
    is_dark = any(k in setting for k in ("dawn", "night", "dark", "evening"))

    preset_palettes = {
        "classroom": ((248, 240, 218), (232, 218, 188), (156, 108, 72)),
        "school_ground": ((112, 198, 248), (218, 242, 255), (216, 178, 118)),
        "office": ((226, 236, 248), (241, 245, 249), (120, 130, 148)),
        "house_verandah": ((125, 198, 248), (224, 242, 254), (168, 116, 76)),
        "bedroom_home": ((244, 236, 222), (226, 212, 192), (146, 98, 64)),
        "bedroom_dawn": ((24, 32, 62), (48, 62, 102), (92, 64, 46)),
        "dawn_path": ((18, 28, 64), (44, 68, 118), (34, 58, 44)),
        "temple_pond": ((34, 58, 108), (94, 146, 198), (32, 118, 178)),
        "kerala_temple": ((253, 224, 168), (254, 243, 199), (168, 126, 84)),
        "tea_shop": ((147, 197, 253), (224, 242, 254), (138, 96, 62)),
        "village_road": ((104, 192, 248), (218, 242, 255), (84, 158, 74)),
        "kitchen": ((254, 246, 228), (236, 220, 192), (164, 114, 74)),
        "fish_market": ((96, 188, 246), (208, 238, 255), (112, 120, 130)),
        "hospital": ((224, 242, 254), (241, 245, 249), (203, 213, 225)),
        "beach": ((56, 189, 248), (186, 230, 253), (245, 215, 148)),
        "forest": ((110, 214, 148), (187, 247, 208), (34, 126, 52)),
        "bus_rain": ((72, 92, 118), (128, 148, 172), (58, 72, 88)),
        "night_sky": ((16, 22, 54), (42, 56, 108), (22, 40, 36)),
    }
    def_top, def_mid, def_gnd = preset_palettes.get(setting, ((116, 196, 248), (224, 242, 255), (96, 165, 86)))

    top_c = safe_rgb(bg_spec.get("sky_top_rgb"), def_top)
    mid_c = safe_rgb(bg_spec.get("sky_bottom_rgb"), def_mid)
    ground_c = safe_rgb(bg_spec.get("ground_rgb"), def_gnd)
    floor_style = str(bg_spec.get("floor_style", "plain")).lower().strip()
    horizon_ratio = float(bg_spec.get("horizon_ratio", 0.60))
    horizon_ratio = max(0.50, min(0.68, horizon_ratio))

    img = Image.new("RGB", (bw, bh), top_c)
    draw = ImageDraw.Draw(img)

    horizon_y = int(bh * horizon_ratio)
    for y in range(horizon_y):
        t = y / float(max(1, horizon_y))
        r = int(top_c[0] * (1 - t) + mid_c[0] * t)
        g = int(top_c[1] * (1 - t) + mid_c[1] * t)
        b = int(top_c[2] * (1 - t) + mid_c[2] * t)
        draw.line([(0, y), (bw, y)], fill=(r, g, b))

    cx_mid = bw // 2

    if "office" in setting:
        # Office interior: glass partition wall, desk & monitor, potted plant, tiled floor (NOT bedroom/road!)
        draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)
        for ty in range(horizon_y + 70, bh, 110):
            draw.line([(0, ty), (bw, ty)], fill=(148, 163, 184), width=3)
        # Glass office window looking out to city sky
        draw.rounded_rectangle([240, 260, 740, 740], radius=16, fill=(186, 230, 253), outline=(71, 85, 105), width=14)
        draw.line([(490, 260), (490, 740)], fill=(71, 85, 105), width=10)
        # Wall board / schedule
        draw.rounded_rectangle([840, 300, 1320, 660], radius=14, fill=(255, 255, 255), outline=(100, 116, 139), width=10)
        for ly in range(370, 600, 65):
            draw.line([(890, ly), (1250, ly)], fill=(148, 163, 184), width=8)
        # Office desk & computer monitor
        draw.rounded_rectangle([240, 1220, 1320, 1310], radius=14, fill=(100, 72, 48), outline=(51, 35, 22), width=8)
        draw.rectangle([300, 1310, 360, 1720], fill=(71, 85, 105))
        draw.rectangle([1200, 1310, 1260, 1720], fill=(71, 85, 105))
        draw.rounded_rectangle([940, 960, 1240, 1210], radius=14, fill=(30, 41, 59), outline=(15, 23, 42), width=8)
        draw.rectangle([965, 985, 1215, 1175], fill=(125, 211, 252))

    elif "verandah" in setting or "varandha" in setting or "porch" in setting:
        # Kerala House Verandah (Varandha): roof overhang, wooden pillars, courtyard & coconut trees
        draw_coconut_tree(draw, 210, horizon_y, 520, dark_mode=False)
        draw_coconut_tree(draw, bw - 210, horizon_y, 490, dark_mode=False)
        # Sloped roof overhang above verandah
        draw.polygon([(140, 220), (cx_mid, 90), (bw - 140, 220)], fill=(168, 68, 38), outline=(88, 34, 18))
        # Verandah wall & doorway
        draw.rectangle([260, 220, bw - 260, horizon_y], fill=(254, 246, 228), outline=(120, 82, 52), width=8)
        draw.rectangle([cx_mid - 110, horizon_y - 360, cx_mid + 110, horizon_y], fill=(112, 72, 42), outline=(64, 38, 20), width=8)
        # Wooden verandah pillars
        for px in (300, bw - 340):
            draw.rectangle([px, 215, px + 42, horizon_y + 120], fill=(120, 74, 42), outline=(64, 38, 20), width=6)
        # Raised verandah floor
        draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)
        draw.line([(0, horizon_y), (bw, horizon_y)], fill=(92, 58, 34), width=8)

    elif "classroom" in setting:
        draw.rectangle([0, 0, bw, 195], fill=(116, 68, 38))
        for rx in range(60, bw, 180):
            draw.line([(rx, 0), (rx, 195)], fill=(78, 44, 24), width=14)
        for wx1 in (180, 1070):
            wx2 = wx1 + 310
            draw.rounded_rectangle([wx1, 310, wx2, 740], radius=14, fill=(134, 214, 128), outline=(108, 64, 36), width=16)
            draw.ellipse([wx1 + 30, 390, wx1 + 210, 560], fill=(74, 168, 72))
            for bx in range(wx1 + 55, wx2, 55):
                draw.line([(bx, 310), (bx, 740)], fill=(78, 48, 28), width=8)
            for by in (450, 595):
                draw.line([(wx1, by), (wx2, by)], fill=(78, 48, 28), width=8)
        draw.ellipse([cx_mid - 65, 225, cx_mid + 65, 355], fill=(255, 255, 255), outline=(64, 44, 32), width=10)
        draw.line([(cx_mid, 290), (cx_mid, 248)], fill=(30, 41, 59), width=6)
        draw.line([(cx_mid, 290), (cx_mid + 35, 290)], fill=(220, 38, 38), width=5)
        draw.rounded_rectangle([cx_mid - 200, 385, cx_mid + 200, 745], radius=16, fill=(32, 78, 58), outline=(112, 68, 38), width=16)
        board_text = strip_unsupported_glyphs(bg_spec.get("board_text", ""))
        if board_text:
            f_chalk = load_malayalam_font(44)
            draw.text((cx_mid, 510), board_text[:24], font=f_chalk, fill=(248, 250, 252), anchor="mm")
        else:
            # generic chalk scribbles so the board never shows a fixed sum
            for ly in (470, 530, 590):
                draw.line([(cx_mid - 260, ly), (cx_mid + 260 - (ly % 3) * 40, ly)], fill=(226, 232, 240), width=5)
        draw.line([(cx_mid - 140, 610), (cx_mid + 140, 610)], fill=(253, 224, 71), width=5)
        draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)
        draw.line([(0, horizon_y), (bw, horizon_y)], fill=(88, 56, 36), width=8)

    elif "school_ground" in setting or "playground" in setting:
        draw_coconut_tree(draw, 220, horizon_y, 540, dark_mode=False)
        draw_coconut_tree(draw, bw - 220, horizon_y, 500, dark_mode=False)
        draw.rectangle([cx_mid - 400, horizon_y - 310, cx_mid + 400, horizon_y], fill=(254, 243, 199), outline=(120, 72, 40), width=10)
        draw.polygon([(cx_mid - 450, horizon_y - 305), (cx_mid, horizon_y - 470), (cx_mid + 450, horizon_y - 305)], fill=(180, 62, 38), outline=(92, 32, 18))
        for wx in (cx_mid - 310, cx_mid - 140, cx_mid + 80, cx_mid + 240):
            draw.rectangle([wx, horizon_y - 210, wx + 75, horizon_y - 110], fill=(125, 211, 252), outline=(92, 54, 32), width=6)
        draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)

    elif "bedroom" in setting:
        draw.rounded_rectangle([240, 250, 650, 720], radius=18, fill=(15, 23, 54), outline=(92, 58, 34), width=18)
        draw.ellipse([480, 310, 570, 400], fill=(254, 249, 195))
        draw.ellipse([460, 295, 545, 385], fill=(15, 23, 54))
        draw.line([445, 250, 445, 720], fill=(92, 58, 34), width=14)
        draw.line([240, 485, 650, 485], fill=(92, 58, 34), width=14)
        draw.ellipse([920, 310, 1100, 490], fill=(248, 250, 252), outline=(71, 52, 38), width=12)
        draw.line([(1010, 400), (975, 435)], fill=(30, 41, 59), width=8)
        draw.line([(1010, 400), (1010, 465)], fill=(220, 38, 38), width=6)
        draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)
        draw.rounded_rectangle([cx_mid - 500, 1140, cx_mid + 500, 1680], radius=26, fill=(120, 74, 42), outline=(64, 38, 20), width=14)
        draw.rounded_rectangle([cx_mid - 460, 1210, cx_mid + 460, 1620], radius=20, fill=(226, 232, 240))
        draw.rounded_rectangle([cx_mid - 430, 1230, cx_mid - 180, 1370], radius=24, fill=(255, 255, 255), outline=(148, 163, 184), width=6)
        draw.rounded_rectangle([cx_mid - 160, 1220, cx_mid + 450, 1610], radius=18, fill=(59, 130, 246))

    elif "pond" in setting or "kulam" in setting:
        draw.ellipse([1020, 210, 1180, 370], fill=(254, 249, 195))
        draw.ellipse([985, 190, 1140, 345], fill=top_c)
        draw_coconut_tree(draw, 240, horizon_y, 520, dark_mode=True)
        draw_coconut_tree(draw, bw - 240, horizon_y, 480, dark_mode=True)
        draw.polygon([(cx_mid - 120, horizon_y), (cx_mid, horizon_y - 210), (cx_mid + 120, horizon_y)], fill=(45, 52, 72))
        step_top = horizon_y
        for st_i in range(4):
            sy1 = step_top + st_i * 75
            sy2 = sy1 + 75
            shade = 135 - st_i * 14
            draw.rectangle([0, sy1, bw, sy2], fill=(shade + 25, shade - 10, shade - 25), outline=(55, 42, 38), width=5)
        water_y = step_top + 300
        draw.rectangle([0, water_y, bw, bh], fill=(28, 116, 178))
        for wy in range(water_y + 45, bh, 85):
            for wx in range(80, bw - 120, 260):
                draw.arc([wx, wy, wx + 180, wy + 28], start=10, end=170, fill=(147, 210, 252), width=5)

    elif "temple" in setting or "ambalam" in setting:
        draw.ellipse([1060, 220, 1220, 380], fill=(253, 224, 71))
        draw_coconut_tree(draw, 210, horizon_y, 540, dark_mode=False)
        draw_coconut_tree(draw, bw - 210, horizon_y, 500, dark_mode=False)
        draw.rectangle([cx_mid - 360, horizon_y - 360, cx_mid + 360, horizon_y], fill=(254, 243, 199), outline=(120, 72, 40), width=10)
        draw.rectangle([cx_mid - 100, horizon_y - 290, cx_mid + 100, horizon_y], fill=(69, 26, 3), outline=(217, 119, 6), width=10)
        draw.ellipse([cx_mid - 35, horizon_y - 210, cx_mid + 35, horizon_y - 120], fill=(254, 240, 138))
        draw.polygon([(cx_mid - 450, horizon_y - 350), (cx_mid, horizon_y - 610), (cx_mid + 450, horizon_y - 350)], fill=(180, 62, 38), outline=(92, 32, 18))
        draw.polygon([(cx_mid - 18, horizon_y - 610), (cx_mid, horizon_y - 690), (cx_mid + 18, horizon_y - 610)], fill=(250, 204, 21), outline=(146, 64, 14))
        for lx in (cx_mid - 260, cx_mid + 260):
            draw.line([(lx, horizon_y - 350), (lx, horizon_y - 230)], fill=(120, 72, 40), width=6)
            draw.ellipse([lx - 22, horizon_y - 235, lx + 22, horizon_y - 205], fill=(250, 204, 21), outline=(146, 64, 14), width=4)
            draw.ellipse([lx - 10, horizon_y - 255, lx + 10, horizon_y - 232], fill=(254, 240, 138))
        draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)
        draw.line([(0, horizon_y), (bw, horizon_y)], fill=(92, 64, 42), width=8)

    elif "tea" in setting or "chaya" in setting:
        draw_coconut_tree(draw, bw - 200, horizon_y, 520, dark_mode=False)
        draw.rectangle([220, horizon_y - 420, 1060, horizon_y], fill=(254, 243, 199), outline=(120, 72, 40), width=10)
        draw.polygon([(180, horizon_y - 410), (640, horizon_y - 590), (1100, horizon_y - 410)], fill=(168, 68, 38), outline=(88, 34, 18))
        for jx in (340, 470, 600, 730):
            draw.rounded_rectangle([jx, horizon_y - 250, jx + 74, horizon_y - 140], radius=16, fill=(224, 242, 254), outline=(71, 85, 105), width=5)
            draw.ellipse([jx + 12, horizon_y - 210, jx + 62, horizon_y - 155], fill=(245, 158, 11))
        draw.rectangle([240, horizon_y - 140, 1040, horizon_y], fill=(138, 86, 48), outline=(72, 42, 22), width=8)
        draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)

    elif "dawn" in setting or "path" in setting:
        draw.ellipse([1040, 210, 1200, 370], fill=(254, 249, 195))
        draw.ellipse([1005, 190, 1160, 345], fill=top_c)
        draw_coconut_tree(draw, 220, horizon_y, 540, dark_mode=True)
        draw_coconut_tree(draw, bw - 220, horizon_y, 500, dark_mode=True)
        draw.ellipse([-120, horizon_y - 240, 760, horizon_y + 150], fill=(22, 44, 42))
        draw.ellipse([620, horizon_y - 270, bw + 140, horizon_y + 150], fill=(18, 36, 38))
        draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)
        draw.polygon([(cx_mid - 230, horizon_y), (cx_mid + 230, horizon_y), (cx_mid + 580, bh), (cx_mid - 580, bh)], fill=(68, 74, 88))
        for ry in range(horizon_y + 70, bh, 190):
            draw.rectangle([cx_mid - 12, ry, cx_mid + 12, ry + 85], fill=(148, 163, 184))

    elif "hospital" in setting:
        draw.rectangle([0, 0, bw, horizon_y], fill=(236, 248, 244))
        draw.rectangle([cx_mid - 80, 210, cx_mid + 80, 390], fill=(255, 255, 255), outline=(120, 140, 160), width=8)
        draw.rectangle([cx_mid - 45, 238, cx_mid + 45, 362], fill=(220, 38, 38))
        draw.rectangle([cx_mid - 12, 255, cx_mid + 12, 345], fill=(255, 255, 255))
        draw.rectangle([cx_mid - 45, 283, cx_mid + 45, 317], fill=(255, 255, 255))
        for wx in (150, 1010):
            draw.rounded_rectangle([wx, 460, wx + 380, 880], radius=16, fill=(186, 230, 253), outline=(148, 163, 184), width=12)
        draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)
        for ry in range(horizon_y + 90, bh, 150):
            draw.line([(0, ry), (bw, ry)], fill=(186, 200, 210), width=3)
        draw.rounded_rectangle([160, 1280, 1400, 1420], radius=40, fill=(255, 255, 255), outline=(148, 163, 184), width=8)

    elif "beach" in setting:
        draw.ellipse([1120, 180, 1280, 340], fill=(254, 249, 195))
        draw.rectangle([0, horizon_y - 150, bw, horizon_y + 10], fill=(56, 160, 230))
        for wy in range(horizon_y - 130, horizon_y, 46):
            draw.arc([80, wy, 420, wy + 30], start=10, end=170, fill=(224, 242, 254), width=5)
        draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)
        draw_coconut_tree(draw, bw - 230, horizon_y, 520, dark_mode=False)

    elif "forest" in setting:
        rnd = np.random.default_rng(11)
        for _ in range(9):
            tx = int(rnd.integers(40, bw - 40))
            draw.rectangle([tx - 22, horizon_y - 520, tx + 22, horizon_y + 40], fill=(92, 58, 34))
            draw.ellipse([tx - 170, horizon_y - 760, tx + 170, horizon_y - 300], fill=(34, 126, 52))
        draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)

    elif "night_sky" in setting or "night" in setting:
        rnd = np.random.default_rng(5)
        for _ in range(60):
            sx, sy = int(rnd.integers(20, bw - 20)), int(rnd.integers(20, horizon_y - 60))
            r_ = int(rnd.integers(2, 6))
            draw.ellipse([sx - r_, sy - r_, sx + r_, sy + r_], fill=(254, 252, 220))
        draw.ellipse([1060, 240, 1200, 380], fill=(254, 249, 195))
        draw.ellipse([1020, 220, 1160, 360], fill=top_c)
        draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)

    elif "bus" in setting:
        draw.rectangle([0, 0, bw, horizon_y], fill=(60, 74, 96))
        for wx in (120, 620, 1120):
            draw.rounded_rectangle([wx, 260, wx + 320, 760], radius=12, fill=(96, 120, 150), outline=(30, 41, 59), width=14)
        draw.rectangle([0, horizon_y, bw, bh], fill=(52, 58, 70))
        for sx_ in (180, 900):
            draw.rounded_rectangle([sx_, 1220, sx_ + 460, 1560], radius=40, fill=(148, 60, 60), outline=(74, 30, 30), width=10)

    elif "kitchen" in setting:
        draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)
        draw.rounded_rectangle([240, 300, bw - 240, 360], radius=12, fill=(138, 90, 54), outline=(72, 44, 22), width=10)
        for jx, jc in [(340, (239, 68, 68)), (480, (250, 204, 21)), (620, (34, 197, 94)), (980, (59, 130, 246))]:
            draw.rounded_rectangle([jx, 210, jx + 70, 300], radius=12, fill=jc, outline=(40, 40, 48), width=6)
        draw.rectangle([220, 1180, bw - 220, 1420], fill=(214, 211, 209), outline=(87, 83, 78), width=10)

    elif "fish_market" in setting:
        draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)
        for sx in range(0, bw, 160):
            c = (239, 68, 68) if (sx // 160) % 2 == 0 else (255, 255, 255)
            draw.polygon([(sx, 200), (sx + 160, 200), (sx + 180, 340), (sx - 20, 340)], fill=c)
        draw.rectangle([240, 1160, bw - 240, 1380], fill=(120, 82, 52), outline=(60, 40, 24), width=10)

    else:
        for cx, cy, cw in [(280, 240, 240), (960, 310, 290)]:
            draw.ellipse([cx, cy, cx + cw, cy + 95], fill=(255, 255, 255))
        draw_coconut_tree(draw, 220, horizon_y, 520, dark_mode=is_dark)
        draw_coconut_tree(draw, bw - 220, horizon_y, 480, dark_mode=is_dark)
        draw.ellipse([-140, horizon_y - 250, 780, horizon_y + 160], fill=blend_rgb(ground_c, (30, 90, 40), 0.25)[:3])
        draw.ellipse([600, horizon_y - 290, bw + 140, horizon_y + 160], fill=blend_rgb(ground_c, (20, 75, 35), 0.32)[:3])
        draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)
        if floor_style == "road" or "road" in setting:
            draw.polygon([(cx_mid - 230, horizon_y), (cx_mid + 230, horizon_y), (cx_mid + 580, bh), (cx_mid - 580, bh)], fill=(86, 92, 102))
            for ry in range(horizon_y + 70, bh, 190):
                draw.rectangle([cx_mid - 12, ry, cx_mid + 12, ry + 85], fill=(250, 204, 21))

    bg_shapes = bg_spec.get("bg_shapes", [])
    if isinstance(bg_shapes, list) and len(bg_shapes) > 0:
        filtered = []
        for sh in bg_shapes:
            if isinstance(sh, dict):
                w_span = abs(float(sh.get("x2", 0)) - float(sh.get("x1", 0)))
                h_span = abs(float(sh.get("y2", 0)) - float(sh.get("y1", 0)))
                if w_span < 70 and h_span < 70:
                    filtered.append(sh)
        render_vector_primitives(
            draw=draw,
            shapes=filtered,
            map_x=lambda v: int((max(-10.0, min(110.0, float(v))) / 100.0) * bw),
            map_y=lambda v: int((max(-10.0, min(110.0, float(v))) / 100.0) * bh),
            scale_val=lambda v: (float(v) / 100.0) * bw,
            default_outline=(38, 42, 52, 220),
            outline_width=5,
        )

    img = img.filter(ImageFilter.GaussianBlur(radius=1.3))
    return img


def render_closeup_insert(
    insert_spec: dict,
    global_frame: int,
    font_ml_big: ImageFont.FreeTypeFont,
    font_ml_sub: ImageFont.FreeTypeFont,
    font_latin_big: ImageFont.FreeTypeFont,
) -> Image.Image:
    if not isinstance(insert_spec, dict):
        insert_spec = {}

    insert_type = str(insert_spec.get("insert_type", "alarm_phone")).lower().strip()
    raw_main = strip_unsupported_glyphs(insert_spec.get("main_text", "04:30")) or "04:30"
    raw_sub = strip_unsupported_glyphs(insert_spec.get("sub_text", ""))

    raw_main = re.sub(r"\bAM\b", "പുലർച്ചെ", raw_main, flags=re.IGNORECASE)
    raw_main = re.sub(r"\bPM\b", "വൈകുന്നേരം", raw_main, flags=re.IGNORECASE)

    if insert_type == "notebook_write":
        img = Image.new("RGB", (WIDTH, HEIGHT), (186, 138, 86))
        d = ImageDraw.Draw(img)
        for wy in range(0, HEIGHT, 160):
            d.line([(0, wy), (WIDTH, wy)], fill=(154, 108, 62), width=6)

        px1, py1, px2, py2 = 110, 260, WIDTH - 110, HEIGHT - 320
        d.rounded_rectangle([px1 + 10, py1 + 14, px2 + 10, py2 + 14], radius=16, fill=(92, 62, 34))
        d.rounded_rectangle([px1, py1, px2, py2], radius=16, fill=(254, 252, 244), outline=(71, 55, 42), width=6)
        d.line([(px1 + 95, py1), (px1 + 95, py2)], fill=(239, 68, 68), width=4)
        for ly in range(py1 + 110, py2 - 60, 75):
            d.line([(px1 + 20, ly), (px2 - 20, ly)], fill=(147, 197, 253), width=3)

        wrapped = textwrap.fill(raw_main, width=22)
        lines = wrapped.split("\n")[:4]
        ty = py1 + 195
        for line in lines:
            d.text((px1 + 125, ty), line, font=font_ml_sub, fill=(30, 41, 59), anchor="la")
            ty += 75
        if raw_sub:
            d.text((px1 + 125, ty + 30), raw_sub, font=font_ml_sub, fill=(220, 38, 38), anchor="la")

        scribble_x = WIDTH // 2 + int(math.sin(global_frame * 0.45) * 95)
        scribble_y = py1 + 520 + int(math.cos(global_frame * 0.35) * 20)
        d.line([(scribble_x, scribble_y), (scribble_x + 170, scribble_y - 240)], fill=(28, 24, 34), width=28)
        d.line([(scribble_x, scribble_y), (scribble_x + 170, scribble_y - 240)], fill=(250, 204, 21), width=20)
        d.polygon([(scribble_x, scribble_y), (scribble_x + 16, scribble_y - 34), (scribble_x + 32, scribble_y - 14)], fill=(244, 194, 160))
        d.ellipse([scribble_x + 35, scribble_y - 135, scribble_x + 165, scribble_y - 15], fill=(234, 180, 146), outline=(28, 24, 34), width=5)
        return img

    if insert_type == "chat_screen":
        img = Image.new("RGB", (WIDTH, HEIGHT), (168, 126, 84))
        d = ImageDraw.Draw(img)
        cx, cy = WIDTH // 2, HEIGHT // 2 - 30
        pw, ph = 640, 1220
        px1, py1, px2, py2 = cx - pw // 2, cy - ph // 2, cx + pw // 2, cy + ph // 2
        d.rounded_rectangle([px1, py1, px2, py2], radius=64, fill=(15, 23, 42), outline=(71, 85, 105), width=12)
        d.rounded_rectangle([px1 + 24, py1 + 36, px2 - 24, py2 - 36], radius=46, fill=(236, 229, 221))
        d.rounded_rectangle([px1 + 24, py1 + 36, px2 - 24, py1 + 150], radius=36, fill=(7, 94, 84))
        header = strip_unsupported_glyphs(insert_spec.get("header", "")) or raw_main
        d.text((cx, py1 + 92), header[:22], font=font_ml_sub, fill=(255, 255, 255), anchor="mm")
        incoming = strip_unsupported_glyphs(insert_spec.get("incoming_text", ""))
        if incoming:
            d.rounded_rectangle([px1 + 54, py1 + 200, px2 - 120, py1 + 360], radius=24, fill=(255, 255, 255), outline=(203, 213, 225), width=3)
            in_lines = textwrap.fill(incoming, width=18).split("\n")[:2]
            for li, ln_ in enumerate(in_lines):
                d.text((px1 + 80, py1 + 228 + li * 56), ln_, font=font_ml_sub, fill=(15, 23, 42), anchor="la")
        if raw_sub:
            d.rounded_rectangle([px1 + 110, py1 + 410, px2 - 54, py1 + 610], radius=24, fill=(220, 248, 198), outline=(134, 239, 172), width=3)
            wrapped = textwrap.fill(raw_sub, width=20)
            ty = py1 + 445
            for line in wrapped.split("\n")[:2]:
                d.text((px1 + 135, ty), line, font=font_ml_sub, fill=(15, 23, 42), anchor="la")
                ty += 56
        return img

    img = Image.new("RGB", (WIDTH, HEIGHT), (14, 20, 42))
    d = ImageDraw.Draw(img)
    for y in range(HEIGHT):
        t = y / float(HEIGHT)
        c = (int(12 + 22 * t), int(18 + 28 * t), int(38 + 48 * t))
        d.line([(0, y), (WIDTH, y)], fill=c)

    if insert_type == "incoming_call":
        # Incoming Phone Call Screen (caller name, ringing waves, green answer & red decline)
        pulse_r = int(math.sin(global_frame * 0.45) * 16)
        cx, cy = WIDTH // 2, HEIGHT // 2 - 40
        for ri in range(3):
            rr = 330 + ri * 85 + pulse_r
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(74, 222, 128), width=4)

        d.rounded_rectangle([cx - 110, cy + 360, cx + 110, HEIGHT + 40], radius=55, fill=(224, 170, 136), outline=(28, 24, 34), width=6)

        pw, ph = 490, 920
        px1, py1 = cx - pw // 2, cy - ph // 2
        px2, py2 = cx + pw // 2, cy + ph // 2
        d.rounded_rectangle([px1, py1, px2, py2], radius=64, fill=(15, 23, 42), outline=(148, 163, 184), width=10)
        d.rounded_rectangle([px1 + 24, py1 + 36, px2 - 24, py2 - 36], radius=46, fill=(20, 35, 58))

        # Caller avatar circle
        av_y = py1 + 215
        d.ellipse([cx - 82, av_y - 82, cx + 82, av_y + 82], fill=(59, 130, 246), outline=(255, 255, 255), width=5)
        d.ellipse([cx - 34, av_y - 45, cx + 34, av_y + 15], fill=(244, 194, 160))
        d.pieslice([cx - 62, av_y + 12, cx + 62, av_y + 110], start=180, end=360, fill=(255, 255, 255))

        use_font = font_ml_big if re.search(r"[\u0D00-\u0D7F]", raw_main) else font_latin_big
        d.text((cx, cy + 25), raw_main, font=use_font, fill=(255, 255, 255), anchor="mm")
        status_txt = raw_sub or "ഫോൺ കോൾ വരുന്നു"
        d.text((cx, cy + 105), status_txt, font=font_ml_sub, fill=(134, 239, 172), anchor="mm")

        # Decline (Red) & Accept (Green) buttons
        d.ellipse([cx - 145, py2 - 210, cx - 55, py2 - 120], fill=(220, 38, 38), outline=(255, 255, 255), width=4)
        d.ellipse([cx + 55, py2 - 210, cx + 145, py2 - 120], fill=(22, 163, 74), outline=(255, 255, 255), width=4)
        return img

    if insert_type == "alarm_phone":
        shake_x = int(math.sin(global_frame * 1.8) * 16)
        shake_y = int(math.cos(global_frame * 2.1) * 9)
        cx, cy = WIDTH // 2 + shake_x, HEIGHT // 2 - 40 + shake_y

        for ri in range(3):
            rr = 340 + ri * 85 + int(math.sin(global_frame * 0.45 + ri) * 18)
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(56, 189, 248), width=4)

        d.rounded_rectangle([cx - 110, cy + 360, cx + 110, HEIGHT + 40], radius=55, fill=(224, 170, 136), outline=(28, 24, 34), width=6)

        pw, ph = 490, 920
        px1, py1 = cx - pw // 2, cy - ph // 2
        px2, py2 = cx + pw // 2, cy + ph // 2
        d.rounded_rectangle([px1, py1, px2, py2], radius=64, fill=(15, 23, 42), outline=(148, 163, 184), width=10)
        d.rounded_rectangle([px1 + 24, py1 + 36, px2 - 24, py2 - 36], radius=46, fill=(24, 36, 68))

        bx, by = cx, py1 + 210
        bell_swing = int(math.sin(global_frame * 1.5) * 18)
        d.pieslice([bx - 65 + bell_swing, by - 65, bx + 65 + bell_swing, by + 65], start=180, end=360, fill=(250, 204, 21), outline=(28, 24, 34), width=5)
        d.rectangle([bx - 75 + bell_swing, by - 5, bx + 75 + bell_swing, by + 18], fill=(250, 204, 21), outline=(28, 24, 34), width=5)
        d.ellipse([bx - 18 - bell_swing, by + 16, bx + 18 - bell_swing, by + 44], fill=(245, 158, 11))

        use_font = font_ml_big if re.search(r"[\u0D00-\u0D7F]", raw_main) else font_latin_big
        d.text((cx, cy - 20), raw_main, font=use_font, fill=(255, 255, 255), anchor="mm")
        if raw_sub:
            d.text((cx, cy + 75), raw_sub, font=font_ml_sub, fill=(253, 224, 71), anchor="mm")

        d.rounded_rectangle([cx - 185, py2 - 220, cx + 185, py2 - 130], radius=45, fill=(220, 38, 38), outline=(255, 255, 255), width=4)
        d.text((cx, py2 - 175), "അലാറം നിർത്തുക", font=font_ml_sub, fill=(255, 255, 255), anchor="mm")
    else:
        cx, cy = WIDTH // 2, HEIGHT // 2 - 40
        d.rounded_rectangle([140, cy - 360, WIDTH - 140, cy + 360], radius=44, fill=(254, 249, 235), outline=(146, 64, 14), width=12)
        d.text((cx, cy + 40), raw_main, font=font_ml_big, fill=(15, 23, 42), anchor="mm")
        if raw_sub:
            d.text((cx, cy + 135), raw_sub, font=font_ml_sub, fill=(180, 83, 9), anchor="mm")

    return img


AUTO_PALETTE = [
    {"skin_rgb": [234, 180, 146], "hair_rgb": [26, 24, 32], "shirt_rgb": [46, 125, 238], "bottom_rgb": [36, 52, 84], "gender": "male"},
    {"skin_rgb": [180, 120, 80], "hair_rgb": [26, 24, 32], "shirt_rgb": [238, 80, 80], "bottom_rgb": [120, 20, 40], "gender": "female"},
    {"skin_rgb": [141, 85, 36], "hair_rgb": [20, 18, 22], "shirt_rgb": [34, 197, 94], "bottom_rgb": [51, 65, 85], "gender": "male"},
    {"skin_rgb": [224, 172, 130], "hair_rgb": [120, 72, 40], "shirt_rgb": [245, 158, 11], "bottom_rgb": [30, 41, 59], "gender": "female"},
    {"skin_rgb": [198, 134, 96], "hair_rgb": [226, 230, 238], "shirt_rgb": [168, 85, 247], "bottom_rgb": [71, 85, 105], "gender": "male", "age_group": "elderly"},
    {"skin_rgb": [255, 219, 172], "hair_rgb": [60, 40, 30], "shirt_rgb": [14, 165, 233], "bottom_rgb": [30, 58, 138], "gender": "female", "age_group": "child"},
]


def auto_char_spec(char_id: str, index: int = 0) -> dict:
    """A distinct, complete character for an id the script did not define."""
    base = AUTO_PALETTE[index % len(AUTO_PALETTE)]
    spec = {"name": str(char_id), "entity_kind": "human", "age_group": base.get("age_group", "adult"), "scale": 1.0,
            "hair_style": "long" if base["gender"] == "female" else "wavy",
            "bottom_type": "saree" if base["gender"] == "female" and base.get("age_group") != "child" else "pants",
            "voice_role": "man" if base["gender"] == "male" else "mother"}
    spec.update(dict(base))
    return spec


def draw_dynamic_prop(
    draw: ImageDraw.ImageDraw,
    prop_spec: dict,
    cx: int,
    cy: int,
    scale: float = 1.0,
    phase: float = 0.0,
):
    if not isinstance(prop_spec, dict):
        return
    name = str(prop_spec.get("name", "none")).lower().strip()
    if not name or name in ("none", "null", "empty"):
        return

    shapes = prop_spec.get("shapes", [])
    if prop_spec.get("sparkle", False):
        r = int(34 * scale)
        pulse = 0.75 + 0.25 * math.sin(phase * 8.0)
        ray_len = int(r * 1.6 * pulse)
        for ang_deg in range(0, 360, 45):
            rad = math.radians(ang_deg + phase * 35)
            x2 = cx + int(math.cos(rad) * ray_len)
            y2 = cy + int(math.sin(rad) * ray_len)
            draw.line([(cx, cy), (x2, y2)], fill=(254, 240, 138, 220), width=max(2, int(3 * scale)))

    if isinstance(shapes, list) and len(shapes) > 0:
        unit = 1.15 * scale
        render_vector_primitives(
            draw=draw,
            shapes=shapes,
            map_x=lambda v: cx + int(max(-65.0, min(65.0, float(v))) * unit),
            map_y=lambda v: cy + int(max(-65.0, min(65.0, float(v))) * unit),
            scale_val=lambda v: abs(float(v)) * unit,
            default_outline=(28, 24, 34, 255),
            outline_width=max(2, int(4 * scale)),
        )
        return

    outline = (28, 24, 34, 255)
    ow = max(2, int(4 * scale))
    if "umbrella" in name or "കുട" in name:
        # canopy with ribs; the handle runs down from the canopy tip to (cx, cy)
        top_y = cy - int(95 * scale)
        rx = int(110 * scale)
        canopy = [(cx - rx, cy - int(20 * scale))]
        for k in range(0, 13):
            a = math.pi + math.pi * k / 12.0
            canopy.append((cx + int(math.cos(a) * rx), cy - int(20 * scale) + int(math.sin(a) * int(70 * scale))))
        draw.polygon(canopy, fill=(220, 38, 38, 255), outline=outline)
        for k in range(1, 6):
            x_end = cx - rx + int(2 * rx * k / 6.0)
            draw.line([(cx, top_y), (x_end, cy - int(20 * scale))], fill=(254, 240, 138, 255), width=max(1, ow - 2))
        draw.line([(cx, top_y), (cx, cy + int(110 * scale))], fill=outline, width=max(3, ow + 1))
        draw.arc([cx - int(16 * scale), cy + int(96 * scale), cx + int(16 * scale), cy + int(128 * scale)], 0, 180, fill=outline, width=max(3, ow))
        return
    if "book" in name or "പുസ്തക" in name:
        w, h = int(70 * scale), int(90 * scale)
        draw.rounded_rectangle([cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2], radius=int(6 * scale), fill=(37, 99, 235, 255), outline=outline, width=ow)
        draw.rectangle([cx - w // 2 + 6, cy - h // 2 + 6, cx + w // 2 - 6, cy + h // 2 - 6], fill=(254, 252, 232, 255))
        return
    if "bag" in name or "ബാഗ്" in name:
        w, h = int(92 * scale), int(78 * scale)
        draw.arc([cx - int(24 * scale), cy - h // 2 - int(34 * scale), cx + int(24 * scale), cy - h // 2 + int(14 * scale)], 180, 360, fill=outline, width=max(3, ow))
        draw.rounded_rectangle([cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2], radius=int(14 * scale), fill=(120, 53, 15, 255), outline=outline, width=ow)
        return
    if "phone" in name or "mobile" in name or "alarm" in name:
        w, h = int(42 * scale), int(76 * scale)
        draw.rounded_rectangle([cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2], radius=int(10 * scale), fill=(30, 41, 59, 255), outline=outline, width=ow)
        draw.rounded_rectangle([cx - w // 2 + 4, cy - h // 2 + 6, cx + w // 2 - 4, cy + h // 2 - 6], radius=int(6 * scale), fill=(56, 189, 248, 255))
    elif "tea" in name or "glass" in name or "cup" in name:
        w, h = int(34 * scale), int(44 * scale)
        draw.polygon([(cx - w // 2, cy - h // 2), (cx + w // 2, cy - h // 2), (cx + w // 3, cy + h // 2), (cx - w // 3, cy + h // 2)], fill=(217, 119, 6, 255), outline=outline)
    elif "book" in name or "notebook" in name or "paper" in name:
        w, h = int(66 * scale), int(50 * scale)
        draw.rounded_rectangle([cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2], radius=int(8 * scale), fill=(59, 130, 246, 255), outline=outline, width=ow)
        draw.rectangle([cx - w // 2 + 6, cy - h // 2 + 5, cx + w // 2 - 4, cy + h // 2 - 5], fill=(255, 255, 255, 255))
        draw.line([(cx, cy - h // 2), (cx, cy + h // 2)], fill=outline, width=ow)


def draw_arm(
    draw: ImageDraw.ImageDraw,
    shoulder: tuple,
    elbow: tuple,
    hand: tuple,
    sleeve_color: tuple,
    skin_color: tuple,
    outline: tuple,
    s: int,
):
    draw.line([shoulder, elbow], fill=outline, width=38 * s)
    draw.line([shoulder, elbow], fill=sleeve_color, width=28 * s)
    draw.ellipse([shoulder[0] - 16 * s, shoulder[1] - 16 * s, shoulder[0] + 16 * s, shoulder[1] + 16 * s], fill=sleeve_color)

    draw.line([elbow, hand], fill=outline, width=30 * s)
    draw.line([elbow, hand], fill=skin_color, width=20 * s)
    draw.ellipse([elbow[0] - 12 * s, elbow[1] - 12 * s, elbow[0] + 12 * s, elbow[1] + 12 * s], fill=skin_color)

    hr = 18 * s
    draw.ellipse([hand[0] - hr, hand[1] - hr, hand[0] + hr, hand[1] + hr], fill=skin_color, outline=outline, width=4 * s)


def render_ai_robot_sprite(
    char_spec: dict,
    emotion: str,
    mouth_open: float,
    blink: bool,
    is_speaking: bool,
    action: str = "idle",
    global_frame: int = 0,
    flip_x: bool = False,
) -> tuple:
    w, h = 640 * SUPERSAMPLE, 1280 * SUPERSAMPLE
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)

    s = SUPERSAMPLE
    cx = w // 2
    hover_y = int(math.sin(global_frame * 0.16) * 22 * s)
    glitch_x = int(math.sin(global_frame * 1.9) * 18 * s) if action == "glitch" else 0
    cx += glitch_x

    accent = safe_rgb(char_spec.get("accent_rgb"), (34, 211, 238))
    outline = blend_rgb(accent, (0, 0, 0), 0.45)
    body_fill = blend_rgb(accent, (255, 255, 255), 0.82) if action != "glitch" else (243, 232, 255, 245)
    screen_fill = (15, 23, 42, 255)
    cyan_glow = accent + (255,) if action != "glitch" else (192, 132, 252, 255)
    ow = 6 * s

    base_y = 660 * s + hover_y

    for idx, (rw, ry_off, alpha) in enumerate([(135, 340, 150), (95, 395, 115), (55, 445, 85)]):
        pulse = int(math.sin(global_frame * 0.25 + idx) * 10 * s)
        d.ellipse(
            [cx - (rw * s + pulse), base_y + ry_off * s - 16 * s, cx + (rw * s + pulse), base_y + ry_off * s + 16 * s],
            outline=accent + (alpha,),
            width=6 * s,
        )

    d.rounded_rectangle([cx - 105 * s, base_y + 35 * s, cx + 105 * s, base_y + 275 * s], radius=65 * s, fill=body_fill, outline=outline, width=ow)
    d.rounded_rectangle([cx - 64 * s, base_y + 85 * s, cx + 64 * s, base_y + 185 * s], radius=22 * s, fill=screen_fill, outline=cyan_glow, width=4 * s)
    for bi, bx in enumerate(range(-40, 45, 20)):
        bh_bar = int((12 + (mouth_open * 34 if is_speaking else 6) * abs(math.sin(global_frame * 0.4 + bi))) * s)
        d.line([(cx + bx * s, base_y + 135 * s - bh_bar), (cx + bx * s, base_y + 135 * s + bh_bar)], fill=cyan_glow, width=8 * s)

    l_hand_y = base_y + 145 * s + int(math.cos(global_frame * 0.2) * 14 * s)
    r_hand_y = base_y + 135 * s - (int(mouth_open * 45 * s) if is_speaking else int(math.sin(global_frame * 0.2) * 14 * s))
    d.line([(cx - 110 * s, base_y + 95 * s), (cx - 155 * s, l_hand_y)], fill=outline, width=22 * s)
    d.ellipse([cx - 178 * s, l_hand_y - 22 * s, cx - 132 * s, l_hand_y + 22 * s], fill=cyan_glow, outline=outline, width=4 * s)

    r_hand_x = cx + 165 * s
    d.line([(cx + 110 * s, base_y + 95 * s), (r_hand_x, r_hand_y)], fill=outline, width=22 * s)
    d.ellipse([r_hand_x - 22 * s, r_hand_y - 22 * s, r_hand_x + 22 * s, r_hand_y + 22 * s], fill=cyan_glow, outline=outline, width=4 * s)

    head_top = base_y - 245 * s
    head_bot = base_y + 15 * s
    d.line([(cx, head_top), (cx, head_top - 58 * s)], fill=outline, width=10 * s)
    d.ellipse([cx - 18 * s, head_top - 84 * s, cx + 18 * s, head_top - 48 * s], fill=cyan_glow, outline=outline, width=4 * s)

    d.rounded_rectangle([cx - 138 * s, head_top, cx + 138 * s, head_bot], radius=78 * s, fill=body_fill, outline=outline, width=ow)
    d.rounded_rectangle([cx - 108 * s, head_top + 34 * s, cx + 108 * s, head_bot - 30 * s], radius=52 * s, fill=screen_fill, outline=cyan_glow, width=4 * s)

    eye_y = head_top + 115 * s
    for side in (-1, 1):
        ex = cx + side * 48 * s
        if blink:
            d.line([(ex - 24 * s, eye_y), (ex + 24 * s, eye_y)], fill=cyan_glow, width=8 * s)
        elif emotion in ("happy", "laughing"):
            d.arc([ex - 24 * s, eye_y - 18 * s, ex + 24 * s, eye_y + 22 * s], start=190, end=350, fill=cyan_glow, width=8 * s)
        else:
            d.ellipse([ex - 22 * s, eye_y - 24 * s, ex + 22 * s, eye_y + 24 * s], fill=cyan_glow)
            d.ellipse([ex - 8 * s, eye_y - 12 * s, ex + 6 * s, eye_y + 2 * s], fill=(255, 255, 255, 255))

    my = head_top + 185 * s
    if is_speaking and mouth_open > 0.14:
        mw = int((26 + mouth_open * 22) * s)
        mh = int((8 + mouth_open * 18) * s)
        d.rounded_rectangle([cx - mw, my - mh, cx + mw, my + mh], radius=10 * s, fill=cyan_glow)
    else:
        d.arc([cx - 32 * s, my - 14 * s, cx + 32 * s, my + 18 * s], start=15, end=165, fill=cyan_glow, width=7 * s)

    final_sprite = canvas.resize((640, 1280), resample=Image.Resampling.LANCZOS)
    hx_1x = r_hand_x // s
    hy_1x = r_hand_y // s
    head_top_1x = max(20, head_top // s - 35)

    if flip_x:
        final_sprite = final_sprite.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        hx_1x = 640 - hx_1x

    return final_sprite, (hx_1x, hy_1x), head_top_1x


def render_animal_creature_sprite(
    char_spec: dict,
    emotion: str,
    mouth_open: float,
    blink: bool,
    is_speaking: bool,
    action: str = "idle",
    global_frame: int = 0,
    flip_x: bool = False,
) -> tuple:
    w, h = 640 * SUPERSAMPLE, 1280 * SUPERSAMPLE
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)

    s = SUPERSAMPLE
    outline = (28, 24, 34, 255)
    ow = 5 * s

    species = str(char_spec.get("species", "animal")).lower().strip()
    body_rgb = safe_rgb(char_spec.get("body_rgb"), (234, 152, 56))
    accent_rgb = safe_rgb(char_spec.get("accent_rgb"), (254, 240, 195))
    ear_style = str(char_spec.get("ear_style", "pointed")).lower().strip()
    snout_style = str(char_spec.get("snout_style", "snout")).lower().strip()
    pattern = str(char_spec.get("pattern", "none")).lower().strip()
    has_wings = bool(char_spec.get("has_wings", species in ("hen", "chicken", "crow", "bird", "duck", "eagle", "parrot")))
    has_horns = bool(char_spec.get("has_horns", species in ("cow", "goat", "bull", "deer")))

    body_col = body_rgb + (255,)
    body_shadow = blend_rgb(body_rgb, (0, 0, 0), 0.18)
    accent_col = accent_rgb + (255,)

    cx = w // 2
    foot_y = 1210 * s
    speed = 0.55 if action == "run" else 0.34
    bounce = int(abs(math.sin(global_frame * speed)) * 18 * s) if (is_speaking or action in ("walk", "run")) else int(math.sin(global_frame * 0.12) * 5 * s)

    body_cy = 835 * s - bounce
    head_cx = cx + 18 * s
    head_cy = 565 * s - bounce

    d.ellipse([cx - 140 * s, foot_y - 18 * s, cx + 140 * s, foot_y + 26 * s], fill=(0, 0, 0, 60))

    leg_col = (245, 158, 11, 255) if has_wings else body_shadow
    stride = int(math.sin(global_frame * speed) * 48 * s) if action in ("walk", "run") else 0
    for lx in (cx - 52 * s + stride, cx + 52 * s - stride):
        d.line([(lx, body_cy + 115 * s), (lx, foot_y - 22 * s)], fill=outline, width=36 * s if not has_wings else 20 * s)
        d.line([(lx, body_cy + 115 * s), (lx, foot_y - 22 * s)], fill=leg_col, width=26 * s if not has_wings else 12 * s)
        d.rounded_rectangle([lx - 26 * s, foot_y - 30 * s, lx + 38 * s, foot_y + 4 * s], radius=14 * s, fill=leg_col, outline=outline, width=ow)

    d.ellipse([cx - 122 * s, body_cy - 145 * s, cx + 122 * s, body_cy + 155 * s], fill=body_col, outline=outline, width=ow)
    d.ellipse([cx - 68 * s, body_cy - 85 * s, cx + 82 * s, body_cy + 115 * s], fill=accent_col)

    if pattern == "stripes":
        for sy in (-60, -15, 30, 75):
            d.line([(cx - 112 * s, body_cy + sy * s), (cx - 55 * s, body_cy + (sy + 12) * s)], fill=outline, width=10 * s)
            d.line([(cx + 55 * s, body_cy + (sy + 12) * s), (cx + 112 * s, body_cy + sy * s)], fill=outline, width=10 * s)

    if has_horns:
        d.arc([head_cx - 125 * s, head_cy - 175 * s, head_cx - 35 * s, head_cy - 65 * s], start=90, end=250, fill=(245, 245, 240, 255), width=18 * s)
        d.arc([head_cx + 35 * s, head_cy - 175 * s, head_cx + 125 * s, head_cy - 65 * s], start=290, end=90, fill=(245, 245, 240, 255), width=18 * s)

    if species in ("hen", "chicken", "rooster"):
        for kx in (-24, 0, 24):
            d.ellipse([head_cx + kx * s - 16 * s, head_cy - 148 * s, head_cx + kx * s + 16 * s, head_cy - 102 * s], fill=(220, 38, 38, 255), outline=outline, width=4 * s)
    elif ear_style == "pointed":
        d.polygon([(head_cx - 98 * s, head_cy - 55 * s), (head_cx - 75 * s, head_cy - 155 * s), (head_cx - 22 * s, head_cy - 85 * s)], fill=body_col, outline=outline)
        d.polygon([(head_cx + 22 * s, head_cy - 85 * s), (head_cx + 75 * s, head_cy - 155 * s), (head_cx + 98 * s, head_cy - 55 * s)], fill=body_col, outline=outline)

    d.ellipse([head_cx - 112 * s, head_cy - 112 * s, head_cx + 112 * s, head_cy + 112 * s], fill=body_col, outline=outline, width=ow)

    eye_y = head_cy - 24 * s
    for side in (-1, 1):
        ex = head_cx + side * 42 * s
        d.ellipse([ex - 22 * s, eye_y - 24 * s, ex + 22 * s, eye_y + 24 * s], fill=(255, 255, 255, 255), outline=outline, width=4 * s)
        d.ellipse([ex - 10 * s, eye_y - 12 * s, ex + 12 * s, eye_y + 12 * s], fill=(22, 20, 30, 255))

    my = head_cy + 42 * s
    if snout_style == "beak" or has_wings:
        beak_col = (245, 158, 11, 255)
        open_gap = int(mouth_open * 22 * s) if is_speaking else 0
        d.polygon([(head_cx - 24 * s, my - 12 * s), (head_cx + 46 * s, my + 2 * s), (head_cx - 24 * s, my + 12 * s)], fill=beak_col, outline=outline)
        d.polygon([(head_cx - 20 * s, my + 10 * s), (head_cx + 38 * s, my + 14 * s + open_gap), (head_cx - 20 * s, my + 24 * s + open_gap)], fill=(217, 119, 6, 255), outline=outline)
    else:
        d.ellipse([head_cx - 52 * s, my - 22 * s, head_cx + 52 * s, my + 48 * s], fill=accent_col, outline=outline, width=4 * s)
        d.ellipse([head_cx - 18 * s, my - 14 * s, head_cx + 18 * s, my + 8 * s], fill=(35, 28, 36, 255))

    flap = int(math.sin(global_frame * 0.45) * 35 * s) if is_speaking else int(math.sin(global_frame * 0.12) * 10 * s)
    hand_x = cx + 115 * s
    hand_y = body_cy - 10 * s - flap
    if has_wings:
        d.ellipse([cx - 35 * s, body_cy - 65 * s - flap // 2, cx + 125 * s, body_cy + 45 * s - flap], fill=body_shadow, outline=outline, width=ow)
    else:
        draw_arm(d, (cx + 68 * s, body_cy - 55 * s), (cx + 105 * s, body_cy + 15 * s), (hand_x, hand_y), body_col, accent_col, outline, s)

    final_sprite = canvas.resize((640, 1280), resample=Image.Resampling.LANCZOS)
    hx_1x = hand_x // s
    hy_1x = hand_y // s
    head_top_1x = max(20, (head_cy - 140 * s) // s)

    if flip_x:
        final_sprite = final_sprite.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        hx_1x = 640 - hx_1x

    return final_sprite, (hx_1x, hy_1x), head_top_1x


def render_full_body_character(
    char_spec: dict,
    emotion: str,
    mouth_open: float,
    blink: bool,
    is_speaking: bool,
    action: str = "idle",
    action_progress: float = 0.0,
    global_frame: int = 0,
    flip_x: bool = False,
) -> tuple:
    if not isinstance(char_spec, dict):
        char_spec = {}

    kind = str(char_spec.get("entity_kind", "human")).lower().strip()
    if kind in ("robot", "ai"):
        return render_ai_robot_sprite(
            char_spec=char_spec,
            emotion=emotion,
            mouth_open=mouth_open,
            blink=blink,
            is_speaking=is_speaking,
            action=action,
            global_frame=global_frame,
            flip_x=flip_x,
        )
    if kind in ("animal", "bird", "creature"):
        return render_animal_creature_sprite(
            char_spec=char_spec,
            emotion=emotion,
            mouth_open=mouth_open,
            blink=blink,
            is_speaking=is_speaking,
            action=action,
            global_frame=global_frame,
            flip_x=flip_x,
        )

    gender = str(char_spec.get("gender", "male")).lower().strip()
    age_group = str(char_spec.get("age_group", "adult")).lower().strip()
    hair_style = str(char_spec.get("hair_style", "braids" if (gender == "female" and age_group == "child") else ("long" if gender == "female" else "wavy"))).lower().strip()
    garment = str(char_spec.get("bottom_type", "saree" if (gender == "female" and age_group != "child") else ("skirt" if gender == "female" else "pants"))).lower().strip()
    headgear = str(char_spec.get("headgear", "none")).lower().strip()
    accessory = str(char_spec.get("accessory", "none")).lower().strip()
    mala = str(char_spec.get("mala", "none")).lower().strip()
    tilak = str(char_spec.get("tilak", "none")).lower().strip()
    shawl = str(char_spec.get("shawl", "none")).lower().strip()
    beard = str(char_spec.get("beard", "none")).lower().strip()

    skin_rgb = safe_rgb(char_spec.get("skin_rgb"), (234, 180, 146))
    hair_default = (226, 230, 238) if age_group == "elderly" else (26, 24, 32)
    hair_rgb = safe_rgb(char_spec.get("hair_rgb"), hair_default)
    shirt_rgb = safe_rgb(char_spec.get("shirt_rgb"), (46, 125, 238))
    bottom_rgb = safe_rgb(char_spec.get("bottom_rgb"), (36, 52, 84))
    collar_rgb = safe_rgb(char_spec.get("accent_rgb"), (255, 255, 255))

    w, h = 640 * SUPERSAMPLE, 1280 * SUPERSAMPLE
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)

    s = SUPERSAMPLE
    outline = (26, 24, 34, 255)
    ow = 5 * s

    skin = skin_rgb + (255,)
    skin_shadow = blend_rgb(skin_rgb, (90, 50, 35), 0.16)
    hair = hair_rgb + (255,)
    shirt = shirt_rgb + (255,)
    shirt_shadow = blend_rgb(shirt_rgb, (0, 0, 0), 0.16)
    pants = bottom_rgb + (255,)
    pants_shadow = blend_rgb(bottom_rgb, (0, 0, 0), 0.18)
    shoes = (38, 36, 44, 255)
    collar = collar_rgb + (255,)

    cx = w // 2
    foot_y = 1210 * s

    is_walking = action == "walk"
    is_running = action == "run"
    is_bathing = action == "bathe_pond"
    is_sitting_bed = action == "wake_up_bed"
    is_seated_bench = action in ("sit_bench", "sit_desk", "whisper_cover", "eat_food")
    is_facing_board = action == "write_board"

    gait_speed = 0.54 if is_running else (0.34 if is_walking else 0.0)
    gait_phase = global_frame * gait_speed
    gait_bob = int(abs(math.sin(gait_phase)) * (26 if is_running else 16) * s) if (is_walking or is_running) else 0
    forward_lean = 36 * s if is_running else (18 * s if action == "pat_head" else 0)
    pond_dip = int(abs(math.sin(global_frame * 0.24)) * 48 * s) if is_bathing else 0

    bend_factor = 0.0
    if action == "bend_pickup":
        bend_factor = math.sin(min(1.0, action_progress) * math.pi)

    hip_y = int((765 + bend_factor * 95) * s) - gait_bob + pond_dip
    shoulder_y = int((475 + bend_factor * 215) * s) - gait_bob + pond_dip
    torso_shift_x = int(bend_factor * 95 * s) + forward_lean
    head_nod_x = int(math.sin(global_frame * 0.22) * 8 * s) if action in ("wave_hi", "pat_head", "namaste") else 0
    head_cx = cx + int(bend_factor * 145 * s) + forward_lean + head_nod_x
    head_cy = int((295 + bend_factor * 290) * s) - gait_bob + pond_dip

    if not is_bathing and not is_sitting_bed and not is_seated_bench:
        d.ellipse([cx - 145 * s, foot_y - 18 * s, cx + 145 * s, foot_y + 28 * s], fill=(0, 0, 0, 62))

    if not is_bathing and not is_sitting_bed:
        if is_seated_bench:
            d.rounded_rectangle([cx - 84 * s, hip_y - 22 * s, cx + 84 * s, hip_y + 62 * s], radius=24 * s, fill=pants, outline=outline, width=ow)
            for lx in (cx - 48 * s, cx + 48 * s):
                d.line([(lx, hip_y + 45 * s), (lx, foot_y - 35 * s)], fill=outline, width=58 * s)
                d.line([(lx, hip_y + 45 * s), (lx, foot_y - 35 * s)], fill=pants if garment == "pants" else skin, width=46 * s)
                d.rounded_rectangle([lx - 24 * s, foot_y - 45 * s, lx + 34 * s, foot_y - 12 * s], radius=14 * s, fill=shoes, outline=outline, width=4 * s)
        else:
            knee_bend_x = int(bend_factor * 28 * s)
            max_stride = 105 if is_running else (72 if is_walking else 0)
            stride_x = int(math.sin(gait_phase) * max_stride * s)
            lift_l = int(max(0.0, math.sin(gait_phase)) * (46 if is_running else 28) * s)
            lift_r = int(max(0.0, -math.sin(gait_phase)) * (46 if is_running else 28) * s)

            left_hip = (cx - 46 * s, hip_y)
            right_hip = (cx + 46 * s, hip_y)
            left_ankle = (cx - 54 * s + stride_x, foot_y - 26 * s - lift_l)
            right_ankle = (cx + 54 * s - stride_x, foot_y - 26 * s - lift_r)

            if garment in ("mundu", "saree", "robe"):
                flare = abs(stride_x) // 2
                d.polygon(
                    [
                        (cx - 86 * s, hip_y - 10 * s),
                        (cx + 86 * s, hip_y - 10 * s),
                        (cx + 98 * s + flare, foot_y - 24 * s),
                        (cx - 98 * s - flare, foot_y - 24 * s),
                    ],
                    fill=pants,
                    outline=outline,
                )
                border_c = (234, 179, 8, 255) if bottom_rgb[0] < 60 else collar
                d.line([(cx - 94 * s - flare, foot_y - 46 * s), (cx + 94 * s + flare, foot_y - 46 * s)], fill=border_c, width=10 * s)
            elif garment == "skirt":
                for hx, ax, ay in [(left_hip[0], left_ankle[0], left_ankle[1]), (right_hip[0], right_ankle[0], right_ankle[1])]:
                    d.line([(hx, hip_y + 80 * s), (ax, ay)], fill=outline, width=48 * s)
                    d.line([(hx, hip_y + 80 * s), (ax, ay)], fill=skin, width=36 * s)
                d.polygon(
                    [
                        (cx - 78 * s, hip_y - 10 * s),
                        (cx + 78 * s, hip_y - 10 * s),
                        (cx + 115 * s, hip_y + 185 * s),
                        (cx - 115 * s, hip_y + 185 * s),
                    ],
                    fill=pants,
                    outline=outline,
                )
            else:
                l_knee = (left_hip[0] - knee_bend_x + stride_x // 2 + (18 * s if is_running else 0), (hip_y + left_ankle[1]) // 2)
                r_knee = (right_hip[0] - knee_bend_x - stride_x // 2 + (18 * s if is_running else 0), (hip_y + right_ankle[1]) // 2)
                d.line([left_hip, l_knee, left_ankle], fill=outline, width=54 * s)
                d.line([left_hip, l_knee, left_ankle], fill=pants_shadow, width=42 * s)
                d.line([right_hip, r_knee, right_ankle], fill=outline, width=54 * s)
                d.line([right_hip, r_knee, right_ankle], fill=pants, width=42 * s)
                d.rounded_rectangle([cx - 84 * s, hip_y - 22 * s, cx + 84 * s, hip_y + 42 * s], radius=24 * s, fill=pants, outline=outline, width=ow)

            is_barefoot = str(char_spec.get("footwear", "shoes")).lower() == "barefoot"
            for ax, ay in [(left_ankle[0], left_ankle[1]), (right_ankle[0], right_ankle[1])]:
                if is_barefoot:
                    d.rounded_rectangle([ax - 22 * s, ay - 6 * s, ax + 42 * s, ay + 24 * s], radius=14 * s, fill=skin, outline=outline, width=4 * s)
                else:
                    d.rounded_rectangle([ax - 28 * s, ay - 8 * s, ax + 46 * s, ay + 30 * s], radius=18 * s, fill=shoes, outline=outline, width=ow)

    back_shoulder = (cx - 88 * s + torso_shift_x, shoulder_y + 22 * s)
    sway = math.sin(global_frame * 0.12) * 8 * s
    arm_sleeve_back = skin_shadow if is_bathing else shirt_shadow

    if action == "namaste":
        back_elbow = (back_shoulder[0] - 12 * s, back_shoulder[1] + 95 * s)
        back_hand = (cx + 12 * s, shoulder_y + 72 * s)
    elif is_bathing:
        splash_b = int(abs(math.cos(global_frame * 0.35)) * 110 * s)
        back_elbow = (back_shoulder[0] - 58 * s, back_shoulder[1] + 35 * s - splash_b // 2)
        back_hand = (head_cx - 65 * s, head_cy + 40 * s - splash_b)
    elif is_walking or is_running:
        swing_amp = 95 if is_running else 65
        arm_swing = int(-math.sin(gait_phase) * swing_amp * s)
        back_elbow = (back_shoulder[0] + arm_swing // 2, back_shoulder[1] + (95 if is_running else 125) * s)
        back_hand = (back_shoulder[0] + arm_swing, back_shoulder[1] + (175 if is_running else 240) * s)
    elif action in ("celebrate", "head_in_hands"):
        back_elbow = (back_shoulder[0] - 65 * s, back_shoulder[1] - 45 * s)
        back_hand = (head_cx - 75 * s, head_cy - 40 * s) if action == "head_in_hands" else (back_shoulder[0] - 85 * s, back_shoulder[1] - 145 * s)
    else:
        back_elbow = (back_shoulder[0] - 28 * s, back_shoulder[1] + 125 * s)
        back_hand = (back_shoulder[0] - 18 * s + sway, back_shoulder[1] + 245 * s)
    draw_arm(d, back_shoulder, back_elbow, back_hand, arm_sleeve_back, skin_shadow, outline, s)

    tcx = cx + torso_shift_x
    torso_fill = skin if is_bathing else shirt
    torso_pts = [
        (cx - 96 * s + torso_shift_x, shoulder_y),
        (cx + 96 * s + torso_shift_x, shoulder_y),
        (cx + 84 * s, hip_y + 12 * s),
        (cx - 84 * s, hip_y + 12 * s),
    ]
    # rounded shoulders and a softly rounded hem (was a sharp trapezoid)
    d.rounded_rectangle(
        [cx - 96 * s + torso_shift_x, shoulder_y, cx + 96 * s + torso_shift_x, hip_y + 12 * s],
        radius=58 * s, fill=torso_fill, outline=outline, width=ow, corners=(True, True, True, True),
    )
    # soft side shading gives the torso volume
    shade = blend_rgb(torso_fill[:3], (0, 0, 0), 0.14)
    d.rounded_rectangle(
        [cx + 40 * s + torso_shift_x, shoulder_y + 40 * s, cx + 92 * s + torso_shift_x, hip_y + 4 * s],
        radius=40 * s, fill=shade,
    )
    if not is_bathing and not is_facing_board:
        d.polygon([(tcx - 42 * s, shoulder_y), (tcx, shoulder_y + 56 * s), (tcx + 42 * s, shoulder_y)], fill=collar, outline=outline)

    if mala in ("rudraksha", "tulsi", "chain") and not is_facing_board:
        bead_c = (120, 53, 15, 255) if mala == "rudraksha" else (217, 119, 6, 255)
        for deg in range(25, 160, 12):
            rad = math.radians(deg)
            bx = tcx + int(math.cos(rad) * 56 * s)
            by = shoulder_y + int(math.sin(rad) * 86 * s)
            d.ellipse([bx - 7 * s, by - 7 * s, bx + 7 * s, by + 7 * s], fill=bead_c, outline=outline, width=2 * s)
        d.ellipse([tcx - 12 * s, shoulder_y + 82 * s, tcx + 12 * s, shoulder_y + 108 * s], fill=(250, 204, 21, 255), outline=outline, width=3 * s)

    if not is_bathing and shawl in ("black_thorthu", "saffron_shawl", "white_thorthu"):
        shawl_c = (24, 24, 30, 255) if shawl == "black_thorthu" else ((234, 88, 12, 255) if shawl == "saffron_shawl" else (248, 250, 252, 255))
        d.rounded_rectangle([tcx - 86 * s, shoulder_y - 10 * s, tcx - 32 * s, hip_y + 35 * s], radius=14 * s, fill=shawl_c, outline=outline, width=4 * s)
        d.line([(tcx - 82 * s, hip_y + 15 * s), (tcx - 36 * s, hip_y + 15 * s)], fill=(234, 179, 8, 255), width=6 * s)
    elif accessory == "school_bag":
        d.line([(tcx - 56 * s, shoulder_y), (tcx - 64 * s, hip_y - 20 * s)], fill=(250, 204, 21, 255), width=14 * s)
        d.line([(tcx + 56 * s, shoulder_y), (tcx + 64 * s, hip_y - 20 * s)], fill=(250, 204, 21, 255), width=14 * s)

    d.rounded_rectangle([head_cx - 33 * s, head_cy + 80 * s, head_cx + 33 * s, shoulder_y + 26 * s], radius=22 * s, fill=skin_shadow, outline=outline, width=ow)

    if is_facing_board:
        d.rounded_rectangle([head_cx - 104 * s, head_cy - 118 * s, head_cx + 104 * s, head_cy + 114 * s], radius=96 * s, fill=hair, outline=outline, width=ow)
        if hair_style in ("bun", "long"):
            d.ellipse([head_cx - 46 * s, head_cy - 155 * s, head_cx + 46 * s, head_cy - 75 * s], fill=hair, outline=outline, width=ow)
    else:
        if hair_style == "long":
            # long hair: two side locks that fall past the jaw. A full block behind the face
            # showed a dark rim under the chin, which read as a beard.
            for side in (-1, 1):
                lx_ = head_cx + side * 100 * s
                d.rounded_rectangle([lx_ - 22 * s, head_cy - 60 * s, lx_ + 22 * s, head_cy + 160 * s],
                                    radius=20 * s, fill=hair, outline=outline, width=4 * s)
        elif hair_style == "braids":
            for side in (-1, 1):
                bx = head_cx + side * 105 * s
                d.rounded_rectangle([bx - 22 * s, head_cy - 10 * s, bx + 22 * s, head_cy + 175 * s], radius=18 * s, fill=hair, outline=outline, width=4 * s)
                d.ellipse([bx - 16 * s, head_cy + 145 * s, bx + 16 * s, head_cy + 170 * s], fill=(250, 204, 21, 255))
        elif hair_style == "bun":
            d.ellipse([head_cx - 48 * s, head_cy - 175 * s, head_cx + 48 * s, head_cy - 95 * s], fill=hair, outline=outline, width=ow)

        d.ellipse([head_cx - 118 * s, head_cy - 12 * s, head_cx - 82 * s, head_cy + 44 * s], fill=skin_shadow, outline=outline, width=ow)
        d.ellipse([head_cx + 82 * s, head_cy - 12 * s, head_cx + 118 * s, head_cy + 44 * s], fill=skin_shadow, outline=outline, width=ow)

        d.rounded_rectangle([head_cx - 102 * s, head_cy - 112 * s, head_cx + 102 * s, head_cy + 118 * s], radius=94 * s, fill=skin, outline=outline, width=ow)

        if beard in ("short_beard", "full_beard", "stubble"):
            beard_c = blend_rgb(skin_rgb, hair_rgb, 0.72) if beard == "stubble" else hair
            d.pieslice([head_cx - 98 * s, head_cy + 12 * s, head_cx + 98 * s, head_cy + 118 * s], start=15, end=165, fill=beard_c)

        skin_hi = blend_rgb(skin_rgb, (255, 255, 255), 0.22)
        d.ellipse([head_cx - 74 * s, head_cy - 92 * s, head_cx - 22 * s, head_cy - 30 * s], fill=skin_hi)
        cheek_rgb = (238, 108, 118) if emotion in ("happy", "laughing", "surprised") else (232, 128, 128)
        cheek_fill = blend_rgb(skin_rgb, cheek_rgb, 0.25)
        d.ellipse([head_cx - 78 * s, head_cy + 18 * s, head_cx - 42 * s, head_cy + 42 * s], fill=cheek_fill)
        d.ellipse([head_cx + 42 * s, head_cy + 18 * s, head_cx + 78 * s, head_cy + 42 * s], fill=cheek_fill)

        if hair_style != "bald":
            d.pieslice([head_cx - 108 * s, head_cy - 132 * s, head_cx + 108 * s, head_cy + 10 * s], start=180, end=360, fill=hair, outline=outline, width=ow)
            if hair_style in ("wavy", "curly"):
                for cx_puff in (-72, -36, 0, 36, 72):
                    d.ellipse([head_cx + cx_puff * s - 28 * s, head_cy - 134 * s, head_cx + cx_puff * s + 28 * s, head_cy - 78 * s], fill=hair)
            elif hair_style == "side_part":
                d.polygon([(head_cx - 98 * s, head_cy - 54 * s), (head_cx - 25 * s, head_cy - 102 * s), (head_cx + 98 * s, head_cy - 62 * s)], fill=hair)
            else:
                d.polygon(
                    [
                        (head_cx - 95 * s, head_cy - 58 * s),
                        (head_cx - 38 * s, head_cy - 86 * s),
                        (head_cx + 12 * s, head_cy - 52 * s),
                        (head_cx + 62 * s, head_cy - 88 * s),
                        (head_cx + 95 * s, head_cy - 58 * s),
                    ],
                    fill=hair,
                )

        if tilak in ("bhasmam_chandanam", "bhasmam"):
            for ty_off in (-72, -62, -52):
                d.line([(head_cx - 34 * s, head_cy + ty_off * s), (head_cx + 34 * s, head_cy + ty_off * s)], fill=(255, 255, 255, 245), width=4 * s)
            if tilak == "bhasmam_chandanam":
                d.ellipse([head_cx - 11 * s, head_cy - 74 * s, head_cx + 11 * s, head_cy - 50 * s], fill=(250, 204, 21, 255))
                d.ellipse([head_cx - 5 * s, head_cy - 68 * s, head_cx + 5 * s, head_cy - 56 * s], fill=(220, 38, 38, 255))
        elif tilak == "chandanam":
            d.ellipse([head_cx - 12 * s, head_cy - 74 * s, head_cx + 12 * s, head_cy - 50 * s], fill=(250, 204, 21, 255))
        elif tilak == "kumkum" or (gender == "female" and age_group != "child"):
            d.ellipse([head_cx - 9 * s, head_cy - 66 * s, head_cx + 9 * s, head_cy - 48 * s], fill=(220, 38, 38, 255))

        if headgear == "police_cap":
            d.pieslice([head_cx - 118 * s, head_cy - 165 * s, head_cx + 118 * s, head_cy - 65 * s], start=180, end=360, fill=(138, 90, 43, 255), outline=outline, width=ow)
            d.rectangle([head_cx - 105 * s, head_cy - 95 * s, head_cx + 118 * s, head_cy - 75 * s], fill=(30, 41, 59, 255))
        elif headgear == "crown":
            d.polygon(
                [
                    (head_cx - 85 * s, head_cy - 95 * s),
                    (head_cx - 85 * s, head_cy - 165 * s),
                    (head_cx - 42 * s, head_cy - 125 * s),
                    (head_cx, head_cy - 178 * s),
                    (head_cx + 42 * s, head_cy - 125 * s),
                    (head_cx + 85 * s, head_cy - 165 * s),
                    (head_cx + 85 * s, head_cy - 95 * s),
                ],
                fill=(250, 204, 21, 255),
                outline=outline,
            )

        eye_y = head_cy - 10 * s
        for side in (-1, 1):
            ex = head_cx + side * 42 * s
            if blink or action == "namaste" or emotion == "laughing":
                if action == "namaste" or emotion == "laughing":
                    d.arc([ex - 22 * s, eye_y - 12 * s, ex + 22 * s, eye_y + 14 * s], start=190, end=350, fill=outline, width=5 * s)
                else:
                    d.arc([ex - 22 * s, eye_y - 8 * s, ex + 22 * s, eye_y + 12 * s], start=10, end=170, fill=outline, width=5 * s)
            else:
                d.ellipse([ex - 22 * s, eye_y - 24 * s, ex + 22 * s, eye_y + 24 * s], fill=(255, 255, 255, 255), outline=outline, width=4 * s)
                look_x = 5 * s
                look_y = 6 * s if action in ("point_ground", "bend_pickup", "cook_stir", "hold_item", "pat_head") else 0
                d.ellipse([ex - 11 * s + look_x, eye_y - 12 * s + look_y, ex + 11 * s + look_x, eye_y + 12 * s + look_y], fill=(24, 22, 32, 255))
                d.ellipse([ex - 5 * s + look_x, eye_y - 8 * s + look_y, ex + 2 * s + look_x, eye_y - 1 * s + look_y], fill=(255, 255, 255, 255))
                d.ellipse([ex + 3 * s + look_x, eye_y - 15 * s + look_y, ex + 7 * s + look_x, eye_y - 11 * s + look_y], fill=(255, 255, 255, 255))

        if accessory == "glasses" or age_group == "elderly":
            d.ellipse([head_cx - 72 * s, eye_y - 30 * s, head_cx - 12 * s, eye_y + 30 * s], outline=(30, 30, 38, 255), width=5 * s)
            d.ellipse([head_cx + 12 * s, eye_y - 30 * s, head_cx + 72 * s, eye_y + 30 * s], outline=(30, 30, 38, 255), width=5 * s)
            d.line([(head_cx - 12 * s, eye_y), (head_cx + 12 * s, eye_y)], fill=(30, 30, 38, 255), width=5 * s)

        brow_y = head_cy - 44 * s
        for side in (-1, 1):
            bx1 = head_cx + side * 20 * s
            bx2 = head_cx + side * 64 * s
            if emotion == "angry":
                y1, y2 = brow_y + 8 * s, brow_y - 8 * s
            elif emotion in ("sad", "scared"):
                y1, y2 = brow_y - 6 * s, brow_y + 8 * s
            elif emotion in ("happy", "laughing", "surprised") or action in ("wave_hi", "pat_head", "namaste"):
                y1, y2 = brow_y - 8 * s, brow_y - 10 * s
            else:
                y1, y2 = brow_y - 4 * s, brow_y - 6 * s
            d.line([(bx1, y1), (bx2, y2)], fill=hair, width=7 * s)

        d.arc([head_cx - 8 * s, head_cy + 4 * s, head_cx + 10 * s, head_cy + 28 * s], start=290, end=110, fill=outline, width=4 * s)

        my = head_cy + 62 * s
        if is_speaking and mouth_open > 0.14:
            open_h = int((10 + mouth_open * 24) * s)
            open_w = int((20 + mouth_open * 14) * s)
            d.ellipse([head_cx - open_w, my - open_h // 2, head_cx + open_w, my + open_h], fill=(153, 27, 45, 255), outline=outline, width=4 * s)
            if mouth_open > 0.42:
                d.pieslice([head_cx - open_w + 5 * s, my, head_cx + open_w - 5 * s, my + open_h + 3 * s], start=180, end=360, fill=(244, 114, 132, 255))
        else:
            if action in ("crying", "sick_bed") or emotion in ("sad", "angry", "scared"):
                d.arc([head_cx - 26 * s, my + 4 * s, head_cx + 26 * s, my + 26 * s], start=195, end=345, fill=outline, width=5 * s)
            elif emotion in ("happy", "laughing") or action in ("namaste", "wave_hi", "pat_head", "celebrate"):
                d.pieslice([head_cx - 32 * s, my - 10 * s, head_cx + 32 * s, my + 24 * s], start=0, end=180, fill=(255, 255, 255, 255), outline=outline, width=4 * s)
            elif emotion in ("sad", "angry", "scared"):
                d.arc([head_cx - 24 * s, my + 4 * s, head_cx + 24 * s, my + 24 * s], start=195, end=345, fill=outline, width=5 * s)
            else:
                d.arc([head_cx - 24 * s, my - 8 * s, head_cx + 24 * s, my + 12 * s], start=15, end=165, fill=outline, width=5 * s)

        if accessory == "mustache" or beard in ("short_beard", "full_beard") or (gender == "male" and age_group == "elderly"):
            d.arc([head_cx - 32 * s, head_cy + 36 * s, head_cx + 32 * s, head_cy + 60 * s], start=190, end=350, fill=hair, width=8 * s)

    front_shoulder = (cx + 76 * s + torso_shift_x, shoulder_y + 24 * s)
    pocket_pos = (cx + 58 * s, hip_y + 38 * s)
    arm_sleeve = skin if is_bathing else shirt

    if action == "crying":
        # Emotional crying / apology: head bowed slightly, hand near face, tears on cheeks
        head_cy += int(18 * s)
        front_elbow = (front_shoulder[0] + 62 * s, front_shoulder[1] + 55 * s)
        front_hand = (head_cx + 34 * s, head_cy + 78 * s)
        for tear_side in (-1, 1):
            tx = head_cx + tear_side * 42 * s
            ty_start = head_cy + 14 * s
            ty_end = ty_start + int((22 + (global_frame * 3) % 28) * s)
            d.line([(tx, ty_start), (tx, ty_end)], fill=(96, 165, 250, 240), width=5 * s)
    elif action == "sick_bed":
        # Weak/ill posture: slumped slightly, resting arm gently, no cheerful waving
        head_cy += int(24 * s)
        front_elbow = (front_shoulder[0] + 38 * s, front_shoulder[1] + 120 * s)
        front_hand = (front_shoulder[0] + 22 * s, front_shoulder[1] + 215 * s)
    elif action == "wave_hi":
        wave_dx = int(math.sin(global_frame * 0.48) * 44 * s)
        front_elbow = (front_shoulder[0] + 68 * s, front_shoulder[1] - 48 * s)
        front_hand = (front_shoulder[0] + 105 * s + wave_dx, head_cy - 68 * s)
    elif action == "pat_head":
        pat_dy = int(abs(math.sin(global_frame * 0.42)) * 22 * s)
        front_elbow = (front_shoulder[0] + 105 * s, front_shoulder[1] + 25 * s)
        front_hand = (front_shoulder[0] + 195 * s, front_shoulder[1] + 55 * s + pat_dy)
    elif action == "namaste":
        front_elbow = (front_shoulder[0] + 24 * s, front_shoulder[1] + 95 * s)
        front_hand = (cx + 20 * s, shoulder_y + 72 * s)
    elif action == "raise_hand":
        front_elbow = (front_shoulder[0] + 45 * s, front_shoulder[1] - 95 * s)
        front_hand = (front_shoulder[0] + 55 * s, head_cy - 135 * s)
    elif action == "write_board":
        scrib = int(math.sin(global_frame * 0.45) * 32 * s)
        front_elbow = (front_shoulder[0] + 68 * s, front_shoulder[1] - 55 * s)
        front_hand = (front_shoulder[0] + 95 * s + scrib, head_cy - 45 * s)
    elif action == "whisper_cover":
        front_elbow = (front_shoulder[0] + 74 * s, front_shoulder[1] + 25 * s)
        front_hand = (head_cx + 38 * s, head_cy + 62 * s)
    elif action == "eat_food":
        bite = int(abs(math.sin(global_frame * 0.35)) * 75 * s)
        front_elbow = (front_shoulder[0] + 72 * s, front_shoulder[1] + 55 * s)
        front_hand = (head_cx + 36 * s, head_cy + 135 * s - bite)
    elif action == "apply_tilak":
        front_elbow = (front_shoulder[0] + 72 * s, front_shoulder[1] + 15 * s)
        front_hand = (head_cx + 24 * s, head_cy - 56 * s)
    elif is_bathing:
        splash_lift = int(abs(math.sin(global_frame * 0.35)) * 120 * s)
        front_elbow = (front_shoulder[0] + 65 * s, front_shoulder[1] + 45 * s - splash_lift // 2)
        front_hand = (head_cx + 65 * s, head_cy + 40 * s - splash_lift)
    elif is_walking or is_running:
        swing_amp = 95 if is_running else 65
        arm_swing = int(math.sin(gait_phase) * swing_amp * s)
        front_elbow = (front_shoulder[0] + arm_swing // 2, front_shoulder[1] + (95 if is_running else 125) * s)
        front_hand = (front_shoulder[0] + arm_swing, front_shoulder[1] + (175 if is_running else 240) * s)
    elif action in ("hold_item", "hold_phone", "wake_up_bed"):
        front_elbow = (front_shoulder[0] + 72 * s, front_shoulder[1] + 75 * s)
        front_hand = (front_shoulder[0] + 115 * s, front_shoulder[1] - 10 * s)
    elif action == "head_in_hands":
        front_elbow = (front_shoulder[0] + 78 * s, front_shoulder[1] - 25 * s)
        front_hand = (head_cx + 75 * s, head_cy - 40 * s)
    elif action == "bend_pickup":
        reach_y = int((shoulder_y + 245 + bend_factor * 265) * s)
        reach_x = int((front_shoulder[0] + 65 + bend_factor * 85) * s)
        front_elbow = ((front_shoulder[0] + reach_x) // 2 + 18 * s, (front_shoulder[1] + reach_y) // 2)
        front_hand = (reach_x, reach_y)
    elif action == "point_ground":
        front_elbow = (front_shoulder[0] + 75 * s, front_shoulder[1] + 95 * s)
        front_hand = (front_shoulder[0] + 155 * s, front_shoulder[1] + 185 * s)
    elif action == "show_item":
        bob = int(math.sin(global_frame * 0.25) * 8 * s)
        front_elbow = (front_shoulder[0] + 78 * s, front_shoulder[1] + 75 * s)
        front_hand = (front_shoulder[0] + 135 * s, front_shoulder[1] - 18 * s + bob)
    elif action == "give_item":
        ext = int(min(1.0, action_progress * 1.4) * 55 * s)
        front_elbow = (front_shoulder[0] + 95 * s, front_shoulder[1] + 45 * s)
        front_hand = (front_shoulder[0] + 175 * s + ext, front_shoulder[1] + 25 * s)
    elif action == "pocket_pull":
        t_pull = min(1.0, action_progress * 1.35)
        start_hx, start_hy = pocket_pos
        end_hx, end_hy = front_shoulder[0] + 135 * s, front_shoulder[1] - 15 * s
        hx = int(start_hx * (1 - t_pull) + end_hx * t_pull)
        hy = int(start_hy * (1 - t_pull) + end_hy * t_pull)
        front_elbow = (front_shoulder[0] + 85 * s, max(front_shoulder[1] + 55 * s, hy + 45 * s))
        front_hand = (hx, hy)
    elif action == "think":
        front_elbow = (front_shoulder[0] + 68 * s, front_shoulder[1] + 35 * s)
        front_hand = (head_cx + 35 * s, head_cy + 95 * s)
    elif action == "celebrate":
        front_elbow = (front_shoulder[0] + 75 * s, front_shoulder[1] - 45 * s)
        front_hand = (front_shoulder[0] + 95 * s, front_shoulder[1] - 145 * s)
    elif action == "talk_gesture" or is_speaking:
        gest = int(mouth_open * 48 * s + math.sin(global_frame * 0.35) * 14 * s)
        front_elbow = (front_shoulder[0] + 68 * s, front_shoulder[1] + 85 * s)
        front_hand = (front_shoulder[0] + 122 * s, front_shoulder[1] + 28 * s - gest)
    else:
        front_elbow = (front_shoulder[0] + 24 * s, front_shoulder[1] + 125 * s)
        front_hand = (front_shoulder[0] + 18 * s - sway, front_shoulder[1] + 242 * s)

    draw_arm(d, front_shoulder, front_elbow, front_hand, arm_sleeve, skin, outline, s)

    if action == "namaste":
        px_n, py_n = cx + 16 * s, shoulder_y + 62 * s
        d.polygon(
            [(px_n - 14 * s, py_n + 26 * s), (px_n, py_n - 34 * s), (px_n + 14 * s, py_n + 26 * s)],
            fill=skin,
            outline=outline,
        )
        d.line([(px_n, py_n - 32 * s), (px_n, py_n + 26 * s)], fill=outline, width=4 * s)

    if is_bathing:
        water_line_y = hip_y - 18 * s
        d.rectangle([0, water_line_y, w, h], fill=(28, 116, 178, 225))
        d.line([(60 * s, water_line_y), (w - 60 * s, water_line_y)], fill=(186, 230, 253, 255), width=8 * s)
        for di in range(10):
            ang = (di / 10.0) * math.pi + (global_frame * 0.25)
            dx = head_cx + int(math.cos(ang) * (135 + (global_frame * 7 + di * 19) % 55) * s)
            dy = head_cy + int(math.sin(ang) * 95 * s)
            d.ellipse([dx - 8 * s, dy - 10 * s, dx + 8 * s, dy + 10 * s], fill=(186, 230, 253, 230))

    final_sprite = canvas.resize((640, 1280), resample=Image.Resampling.LANCZOS)
    hx_1x = front_hand[0] // s
    hy_1x = front_hand[1] // s
    head_top_1x = max(20, (head_cy - 145 * s) // s)

    if flip_x:
        final_sprite = final_sprite.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        hx_1x = 640 - hx_1x

    return final_sprite, (hx_1x, hy_1x), head_top_1x


def draw_character_name_tag(
    overlay_draw: ImageDraw.ImageDraw,
    center_x: int,
    top_y: int,
    name_text: str,
    is_speaking: bool,
    is_ai: bool,
    font_tag: ImageFont.FreeTypeFont,
):
    clean_name = strip_unsupported_glyphs(name_text)[:16]
    if not clean_name:
        return
    bbox = overlay_draw.textbbox((0, 0), clean_name, font=font_tag)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 20, 10
    bw = max(92, tw + pad_x * 2)
    bh = th + pad_y * 2

    x1 = max(24, min(WIDTH - bw - 24, center_x - bw // 2))
    y1 = max(36, top_y - bh - 12)
    x2 = x1 + bw
    y2 = y1 + bh

    if is_ai:
        bg_fill = (14, 116, 144, 235) if is_speaking else (15, 23, 42, 200)
        border_col = (103, 232, 249, 255)
    else:
        bg_fill = (37, 99, 235, 235) if is_speaking else (30, 41, 59, 200)
        border_col = (255, 255, 255, 240)

    overlay_draw.rounded_rectangle([x1, y1, x2, y2], radius=bh // 2, fill=bg_fill, outline=border_col, width=3)
    overlay_draw.text(((x1 + x2) // 2, (y1 + y2) // 2), clean_name, font=font_tag, fill=(255, 255, 255, 255), anchor="mm")


def apply_ambient_effects(
    frame: Image.Image,
    global_frame: int,
    nostalgia: bool = False,
    rain: bool = False,
    sparkles: bool = False,
) -> Image.Image:
    if nostalgia:
        arr = np.asarray(frame, dtype=np.float32)
        arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.08 + 12, 0, 255)
        arr[:, :, 1] = np.clip(arr[:, :, 1] * 1.02 + 6, 0, 255)
        arr[:, :, 2] = np.clip(arr[:, :, 2] * 0.84, 0, 255)
        frame = Image.fromarray(arr.astype(np.uint8))

    overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    if rain:
        for ri in range(28):
            rx = ((ri * 137 + global_frame * 14) % (WIDTH + 100)) - 50
            ry = ((ri * 251 + global_frame * 34) % (HEIGHT + 100)) - 50
            d.line([(rx, ry), (rx - 14, ry + 48)], fill=(219, 234, 254, 155), width=3)

    if sparkles:
        for si in range(6):
            sx = int((math.sin(si * 2.1 + global_frame * 0.03) * 0.42 + 0.5) * WIDTH)
            sy = int(((si * 173 - global_frame * 4) % (HEIGHT - 300)) + 150)
            sr = 5 + (si % 4) * 2
            alpha = int(110 + 100 * math.sin(global_frame * 0.15 + si))
            d.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(254, 240, 138, max(30, alpha)))

    return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")


def draw_opening_text_hook(
    frame: Image.Image,
    hook_text: str,
    font_hook: ImageFont.FreeTypeFont,
) -> Image.Image:
    clean = strip_unsupported_glyphs(hook_text)
    if not clean:
        return frame
    overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    wrapped = textwrap.fill(clean, width=28)
    lines = wrapped.split("\n")[:2]
    line_h = 54
    box_h = len(lines) * line_h + 34
    box_w = WIDTH - 120
    x1 = 60
    y1 = 72
    x2 = x1 + box_w
    y2 = y1 + box_h

    d.rounded_rectangle([x1 + 4, y1 + 6, x2 + 4, y2 + 6], radius=26, fill=(0, 0, 0, 120))
    d.rounded_rectangle([x1, y1, x2, y2], radius=26, fill=(220, 38, 38, 238), outline=(254, 240, 138, 255), width=4)

    yc = y1 + 17
    for line in lines:
        d.text((WIDTH // 2, yc), line, font=font_hook, fill=(255, 255, 255, 255), anchor="ma")
        yc += line_h

    return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")


def draw_end_screen_overlay(
    frame: Image.Image,
    end_text: str,
    font_title: ImageFont.FreeTypeFont,
    font_sub: ImageFont.FreeTypeFont,
) -> Image.Image:
    clean_end = strip_unsupported_glyphs(end_text) or "അടുത്ത കഥയ്ക്കായി ചാനൽ സബ്സ്ക്രൈബ് ചെയ്യൂ!"
    overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # Subscribe card in the TOP safe zone. YouTube draws the channel name, title and
    # description over the bottom of a Short, so the card must not sit low on the frame.
    d.rounded_rectangle([70, 300, WIDTH - 70, 640], radius=34, fill=(15, 23, 42, 230), outline=(56, 189, 248, 255), width=5)
    wrapped = textwrap.fill(clean_end, width=28)
    lines = wrapped.split("\n")[:2]
    yc = 352
    for line in lines:
        d.text((WIDTH // 2, yc), line, font=font_title, fill=(255, 255, 255, 255), anchor="ma")
        yc += 62
    d.rounded_rectangle([WIDTH // 2 - 240, 508, WIDTH // 2 + 240, 592], radius=42, fill=(220, 38, 38, 255), outline=(255, 255, 255, 255), width=4)
    d.text((WIDTH // 2, 550), "സബ്സ്ക്രൈബ് ചെയ്യൂ!", font=font_sub, fill=(255, 255, 255, 255), anchor="mm")

    return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")


def render_cartoon_video(
    scenes: list,
    temp_dir: str,
    output_mp4: str,
    character_cast: dict = None,
    story_mode: str = "NARRATION",
    end_screen_text: str = "",
    text_hook: str = "",
):
    if not isinstance(character_cast, dict):
        character_cast = {}

    def resolve_char(cid):
        """Cast entry, or a distinct generated character. Never another character's look."""
        spec = character_cast.get(cid)
        if isinstance(spec, dict):
            return spec
        return auto_char_spec(cid, index=sum(ord(c) for c in str(cid)))

    font_tag = load_malayalam_font(28)
    font_hook = load_malayalam_font(38)
    font_end_title = load_malayalam_font(40)
    font_end_sub = load_malayalam_font(32)
    font_ml_big = load_malayalam_font(54)
    font_latin_big = load_latin_font(68)

    require_malayalam_font()

    # Frame-exact audio: every scene is padded to whole video frames (see audio_timeline.py)
    entries, master_voice_wav, bgm_wav, total_duration = build_timeline(scenes, temp_dir)
    timeline = [(e["scene"], e["env"]) for e in entries]
    writer = FrameWriter(output_mp4, master_voice_wav, bgm_wav)

    bg_cache = {}
    global_frame = 0
    total_scenes = len(timeline)

    try:
        for sc_idx, (sc, envelope) in enumerate(timeline):
            framing = str(sc.get("framing", "two_shot")).lower().strip()
            bg_spec = sc.get("bg_spec") or {}
            bg_key = str(bg_spec.get("setting_name", f"scene_{sc_idx}")).lower().strip()
            if bg_key not in bg_cache:
                bg_cache[bg_key] = create_dynamic_background(bg_spec)
            bg_full = bg_cache[bg_key]

            left_id = str(sc.get("left_char_id", "char_1")).strip()
            right_id = str(sc.get("right_char_id", "none")).strip()
            third_id = str(sc.get("third_char_id", "none")).strip()
            speaker_id = str(sc.get("speaker_id", left_id)).strip()

            left_spec = resolve_char(left_id)
            right_spec = resolve_char(right_id) if right_id != "none" else {}
            third_spec = resolve_char(third_id) if third_id != "none" else {}

            left_name = str(sc.get("left_name") or left_spec.get("name", "")).strip()
            right_name = str(sc.get("right_name") or right_spec.get("name", "")).strip()

            emotion = sc.get("emotion", "neutral")
            action = sc.get("action", "talk_gesture")
            prop_spec = sc.get("prop_spec") or {"name": "none"}
            prop_state = str(sc.get("prop_state", "none")).lower().strip()
            shot = str(sc.get("shot", "full_body")).lower().strip()
            insert_spec = sc.get("insert_spec") or {}
            nostalgia = bool(sc.get("nostalgia", False))
            rain = ("rain" in bg_key) or bool(sc.get("rain", False))
            sparkles = (emotion in ("celebrate", "happy")) or (action in ("celebrate", "namaste", "wave_hi", "pat_head")) or bool(sc.get("sparkles", False))

            is_narration_voice = (story_mode == "NARRATION")
            n_frames = len(envelope)

            for f_idx in range(n_frames):
                progress = f_idx / float(max(1, n_frames - 1))
                ease = progress * progress * (3 - 2 * progress)
                blink = (global_frame % 95) in (0, 1, 2)
                mouth_val = envelope[f_idx]

                # General rule: any close-up insert transitions into character action after 45% of the scene
                active_framing = framing
                active_action = action
                if framing == "closeup_insert" and progress > 0.45:
                    active_framing = "solo_center"
                    if active_action in ("idle", ""):
                        active_action = "talk_gesture"

                if active_framing == "closeup_insert":
                    frame = render_closeup_insert(
                        insert_spec=insert_spec,
                        global_frame=global_frame,
                        font_ml_big=font_ml_big,
                        font_ml_sub=font_hook,
                        font_latin_big=font_latin_big,
                    )
                elif active_framing == "split_3":
                    frame = Image.new("RGB", (WIDTH, HEIGHT), (20, 24, 36))
                    panel_h = HEIGHT // 3
                    panel_specs = [
                        (left_id, left_spec, "bedroom_dawn"),
                        (right_id if right_id != "none" else left_id, right_spec if right_id != "none" else left_spec, "night_sky"),
                        (third_id if third_id != "none" else left_id, third_spec if third_id != "none" else left_spec, "village_road"),
                    ]
                    for p_i, (cid, cspec, p_bg_name) in enumerate(panel_specs):
                        if p_bg_name not in bg_cache:
                            bg_cache[p_bg_name] = create_dynamic_background({"setting_name": p_bg_name})
                        p_bg = bg_cache[p_bg_name].crop((240, 220, 1320, 860)).resize((WIDTH, panel_h), Image.Resampling.BILINEAR)
                        spr, _, _ = render_full_body_character(
                            char_spec=cspec,
                            emotion="happy",
                            mouth_open=0.0,
                            blink=((global_frame + p_i * 25) % 95) in (0, 1, 2),
                            is_speaking=False,
                            action="hold_item",
                            action_progress=progress,
                            global_frame=global_frame,
                            flip_x=(p_i == 1),
                        )
                        sw, sh = int(spr.width * 0.92), int(spr.height * 0.92)
                        spr_r = spr.resize((sw, sh), Image.Resampling.LANCZOS)
                        p_bg.paste(spr_r, ((WIDTH - sw) // 2, -60), spr_r)
                        frame.paste(p_bg, (0, p_i * panel_h))
                        if p_i > 0:
                            d_sp = ImageDraw.Draw(frame)
                            d_sp.line([(0, p_i * panel_h), (WIDTH, p_i * panel_h)], fill=(15, 23, 42), width=10)
                else:
                    is_close = shot == "close"
                    base_zoom = 1.22 if shot == "medium" else (1.45 if is_close else 1.0)
                    zoom = base_zoom + 0.05 * ease
                    crop_w = int(WIDTH / zoom)
                    crop_h = int(HEIGHT / zoom)

                    if active_action in ("walk", "run"):
                        pan_shift = int((ease - 0.5) * 320)
                    elif active_framing in ("solo_center", "group_walk", "bench_group"):
                        pan_shift = 0
                    else:
                        pan_shift = -30 if speaker_id == left_id else 30

                    cx_bg = (bg_full.width // 2) + pan_shift
                    cy_bg = (bg_full.height // 2) - (130 if shot == "medium" else 0)
                    x1 = max(0, min(bg_full.width - crop_w, cx_bg - crop_w // 2))
                    y1 = max(0, min(bg_full.height - crop_h, cy_bg - crop_h // 2))

                    frame = bg_full.crop((x1, y1, x1 + crop_w, y1 + crop_h)).resize(
                        (WIDTH, HEIGHT), resample=Image.Resampling.BILINEAR
                    )

                    char_mult = 1.20 if shot == "medium" else (1.70 if is_close else 0.96)
                    ground_foot_y = 2040 if shot == "medium" else 1715
                    if active_action == "wake_up_bed":
                        ground_foot_y = 1620

                    left_hand_screen = (540, 1180)
                    right_hand_screen = (720, 1180)
                    tag_layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
                    td = ImageDraw.Draw(tag_layer)

                    distinct_ids = []
                    for cid in (left_id, right_id, third_id):
                        if cid and cid != "none" and cid not in distinct_ids:
                            distinct_ids.append(cid)

                    if active_framing == "group_walk" and len(distinct_ids) >= 2:
                        x_slots = [280, 800] if len(distinct_ids) == 2 else [190, 540, 890]
                        run_zoom = 0.86 + 0.12 * ease
                        for gi, (cid, sx_center) in enumerate(zip(distinct_ids[:3], x_slots)):
                            cspec = resolve_char(cid)
                            g_act = "run" if active_action == "run" else "walk"
                            spr, _, _ = render_full_body_character(
                                char_spec=cspec,
                                emotion="happy",
                                mouth_open=0.0,
                                blink=((global_frame + gi * 22) % 95) in (0, 1, 2),
                                is_speaking=False,
                                action=g_act,
                                action_progress=progress,
                                global_frame=global_frame + gi * 7,
                                flip_x=(gi == len(distinct_ids) - 1),
                            )
                            sc_g = float(cspec.get("scale", 0.96)) * run_zoom
                            sw, sh = int(spr.width * sc_g), int(spr.height * sc_g)
                            spr_r = spr.resize((sw, sh), Image.Resampling.LANCZOS)
                            px = sx_center - sw // 2
                            py = ground_foot_y - int(1210 * sc_g) + int(ease * 70)
                            frame.paste(spr_r, (px, py), spr_r)

                    elif active_framing == "bench_group":
                        bench_ids = distinct_ids if distinct_ids else [left_id]
                        if len(bench_ids) == 1:
                            x_slots = [540]
                        elif len(bench_ids) == 2:
                            x_slots = [340, 740]
                        else:
                            x_slots = [230, 540, 850]

                        for bi, (cid, sx_center) in enumerate(zip(bench_ids[:3], x_slots)):
                            cspec = resolve_char(cid)
                            is_spk = cid == speaker_id
                            b_act = active_action if is_spk else "sit_bench"
                            b_emo = emotion if is_spk else "happy"
                            b_lip = is_spk and (not is_narration_voice or bool(sc.get("char_speaks_visually", False)))
                            spr, b_hand, _ = render_full_body_character(
                                char_spec=cspec,
                                emotion=b_emo,
                                mouth_open=mouth_val if b_lip else 0.0,
                                blink=((global_frame + bi * 28) % 95) in (0, 1, 2),
                                is_speaking=b_lip,
                                action=b_act,
                                action_progress=progress,
                                global_frame=global_frame + bi * 5,
                                flip_x=(bi == len(bench_ids) - 1 and len(bench_ids) > 1),
                            )
                            sc_b = float(cspec.get("scale", 0.96)) * 1.04
                            sw, sh = int(spr.width * sc_b), int(spr.height * sc_b)
                            spr_r = spr.resize((sw, sh), Image.Resampling.LANCZOS)
                            px = sx_center - sw // 2
                            py = 1760 - int(1210 * sc_b)
                            frame.paste(spr_r, (px, py), spr_r)
                            if is_spk:
                                left_hand_screen = (px + int(b_hand[0] * sc_b), py + int(b_hand[1] * sc_b))

                        d_desk = ImageDraw.Draw(frame)
                        desk_y = 1265
                        d_desk.rectangle([40, desk_y, WIDTH - 40, desk_y + 38], fill=(196, 146, 92), outline=(72, 44, 22), width=6)
                        d_desk.rectangle([60, desk_y + 38, WIDTH - 60, desk_y + 240], fill=(156, 108, 62), outline=(72, 44, 22), width=6)

                    else:
                        effective_solo = (active_framing == "solo_center") or (len(distinct_ids) <= 1)

                        if left_id and left_id != "none":
                            l_active = (speaker_id == left_id) or effective_solo
                            l_lip_speaking = l_active and (not is_narration_voice or bool(sc.get("char_speaks_visually", False)))
                            l_emo = emotion if l_active else "happy"
                            l_kind = str(left_spec.get("entity_kind", "human")).lower()
                            l_act = active_action if l_active else "idle"

                            l_sprite, l_hand, l_head_top = render_full_body_character(
                                char_spec=left_spec,
                                emotion=l_emo,
                                mouth_open=mouth_val if l_lip_speaking else 0.0,
                                blink=blink,
                                is_speaking=l_lip_speaking,
                                action=l_act,
                                action_progress=progress,
                                global_frame=global_frame,
                                flip_x=False,
                            )
                            base_scale = float(left_spec.get("scale", 1.0))
                            scale = max(0.65, min(1.25, base_scale)) * char_mult
                            sw, sh = int(l_sprite.width * scale), int(l_sprite.height * scale)
                            l_resized = l_sprite.resize((sw, sh), resample=Image.Resampling.LANCZOS)

                            if effective_solo:
                                walk_offset = int((ease - 0.5) * (240 if l_act == "run" else 170)) if l_act in ("walk", "run") else 0
                                paste_x = (WIDTH - sw) // 2 + walk_offset
                            else:
                                walk_offset = int(ease * 65) if l_act in ("walk", "run") else 0
                                paste_x = (-10 if shot == "medium" else 20) + walk_offset

                            paste_y = ground_foot_y - int(1210 * scale)
                            if is_close:
                                paste_y = 760 - int((l_head_top + 150) * scale)
                            frame.paste(l_resized, (paste_x, paste_y), l_resized)
                            left_hand_screen = (paste_x + int(l_hand[0] * scale), paste_y + int(l_hand[1] * scale))

                            if left_name and not effective_solo:
                                draw_character_name_tag(
                                    td,
                                    center_x=paste_x + sw // 2,
                                    top_y=paste_y + int(l_head_top * scale),
                                    name_text=left_name,
                                    is_speaking=l_active,
                                    is_ai=l_kind in ("robot", "ai"),
                                    font_tag=font_tag,
                                )

                        if not effective_solo and right_id and right_id != "none" and right_id != left_id:
                            r_active = speaker_id == right_id
                            r_lip_speaking = r_active and (not is_narration_voice or bool(sc.get("char_speaks_visually", False)))
                            r_emo = emotion if (r_active or emotion in ("sad", "scared", "angry")) else "happy"
                            r_kind = str(right_spec.get("entity_kind", "human")).lower()
                            default_r_act = "sick_bed" if emotion in ("sad", "scared") and ("അച്ഛൻ" in right_name or "രോഗ" in right_name or "പനി" in right_name) else ("walk" if str(right_spec.get("age_group")) == "child" else ("wave_hi" if emotion in ("happy", "laughing") else "idle"))
                            r_act = active_action if r_active else default_r_act

                            r_sprite, r_hand, r_head_top = render_full_body_character(
                                char_spec=right_spec,
                                emotion=r_emo,
                                mouth_open=mouth_val if r_lip_speaking else 0.0,
                                blink=((global_frame + 32) % 95) in (0, 1, 2),
                                is_speaking=r_lip_speaking,
                                action=r_act,
                                action_progress=progress,
                                global_frame=global_frame,
                                flip_x=True,
                            )
                            base_scale = float(right_spec.get("scale", 1.0))
                            scale = max(0.62, min(1.25, base_scale)) * char_mult
                            sw, sh = int(r_sprite.width * scale), int(r_sprite.height * scale)
                            r_resized = r_sprite.resize((sw, sh), resample=Image.Resampling.LANCZOS)
                            paste_x = WIDTH - sw + (10 if shot == "medium" else -35)
                            paste_y = ground_foot_y - int(1210 * scale)
                            frame.paste(r_resized, (paste_x, paste_y), r_resized)
                            right_hand_screen = (paste_x + int(r_hand[0] * scale), paste_y + int(r_hand[1] * scale))

                            if right_name:
                                draw_character_name_tag(
                                    td,
                                    center_x=paste_x + sw // 2,
                                    top_y=paste_y + int(r_head_top * scale),
                                    name_text=right_name,
                                    is_speaking=r_active,
                                    is_ai=r_kind in ("robot", "ai"),
                                    font_tag=font_tag,
                                )

                            if third_id and third_id != "none" and third_id not in (left_id, right_id):
                                t_sprite, _, _ = render_full_body_character(
                                    char_spec=third_spec,
                                    emotion="happy",
                                    mouth_open=0.0,
                                    blink=((global_frame + 55) % 95) in (0, 1, 2),
                                    is_speaking=False,
                                    action="wave_hi",
                                    action_progress=progress,
                                    global_frame=global_frame + 9,
                                    flip_x=True,
                                )
                                t_scale = max(0.60, min(1.20, float(third_spec.get("scale", 0.80)))) * char_mult
                                tsw, tsh = int(t_sprite.width * t_scale), int(t_sprite.height * t_scale)
                                t_resized = t_sprite.resize((tsw, tsh), resample=Image.Resampling.LANCZOS)
                                frame.paste(t_resized, (WIDTH - tsw + 75, ground_foot_y - int(1210 * t_scale) - 10), t_resized)

                    frame = Image.alpha_composite(frame.convert("RGBA"), tag_layer).convert("RGB")

                    prop_name = str(prop_spec.get("name", "none")).lower().strip()
                    if prop_name and prop_name not in ("none", "null", "empty") and prop_state != "none":
                        prop_layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
                        pd = ImageDraw.Draw(prop_layer)
                        spk_hand = left_hand_screen if (speaker_id == left_id or effective_solo) else right_hand_screen
                        lst_hand = right_hand_screen if speaker_id == left_id else left_hand_screen
                        phase = global_frame / float(FPS)

                        if prop_state == "ground":
                            if active_action == "bend_pickup" and progress > 0.52:
                                draw_dynamic_prop(pd, prop_spec, spk_hand[0], spk_hand[1], scale=1.15, phase=phase)
                            else:
                                draw_dynamic_prop(pd, prop_spec, WIDTH // 2, ground_foot_y - 22, scale=1.15, phase=phase)
                        elif prop_state in ("speaker_hand", "pocket_to_hand"):
                            draw_dynamic_prop(pd, prop_spec, spk_hand[0], spk_hand[1], scale=1.2, phase=phase)
                        elif prop_state == "overhead":
                            draw_dynamic_prop(pd, prop_spec, spk_hand[0] - 40, 575, scale=1.3, phase=phase)
                        elif prop_state == "center_table":
                            ty = 1235 if active_framing == "bench_group" else (ground_foot_y - 340)
                            draw_dynamic_prop(pd, prop_spec, WIDTH // 2, ty, scale=1.35, phase=phase)
                        elif prop_state == "transfer":
                            t_x = int(spk_hand[0] * (1 - ease) + lst_hand[0] * ease)
                            t_y = int(spk_hand[1] * (1 - ease) + lst_hand[1] * ease) - int(math.sin(ease * math.pi) * 45)
                            draw_dynamic_prop(pd, prop_spec, t_x, t_y, scale=1.2, phase=phase)

                        frame = Image.alpha_composite(frame.convert("RGBA"), prop_layer).convert("RGB")

                frame = apply_ambient_effects(
                    frame,
                    global_frame=global_frame,
                    nostalgia=nostalgia,
                    rain=rain,
                    sparkles=sparkles,
                )

                if sc_idx == 0 and text_hook:
                    frame = draw_opening_text_hook(frame, text_hook, font_hook)

                if sc_idx == total_scenes - 1 and end_screen_text and progress > 0.45:
                    frame = draw_end_screen_overlay(frame, end_screen_text, font_end_title, font_end_sub)

                writer.write(frame.tobytes())
                global_frame += 1

        writer.close()
    except Exception:
        writer.abort()
        raise
