import os
import math
import wave
import textwrap
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, features

WIDTH = 1080
HEIGHT = 1920
FPS = 30
SUPERSAMPLE = 2

FONT_PATHS = [
    "/usr/share/fonts/truetype/noto/NotoSansMalayalam-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMalayalam-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def safe_rgb(val, default=(120, 140, 180)) -> tuple:
    """ഏത് RGB ലിസ്റ്റും സുരക്ഷിതമായി (R, G, B) ടപ്പിൾ ആക്കുന്നു"""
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
    for path in FONT_PATHS:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size, layout_engine=layout_engine)
            except Exception:
                return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def extract_lip_sync_envelope(wav_path: str, fps: int = FPS) -> list:
    with wave.open(wav_path, "rb") as w:
        sr = w.getframerate()
        frames = w.readframes(w.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    total_duration = len(samples) / float(sr)
    num_video_frames = max(1, int(math.ceil(total_duration * fps)))
    samples_per_frame = max(1, int(sr / fps))

    rms_vals = []
    for f in range(num_video_frames):
        start = f * samples_per_frame
        end = min(len(samples), start + samples_per_frame)
        if start >= len(samples):
            rms_vals.append(0.0)
        else:
            chunk = samples[start:end]
            rms_vals.append(float(np.sqrt(np.mean(chunk ** 2))))

    max_rms = max(rms_vals) if rms_vals else 1.0
    if max_rms < 1e-5:
        return [0.0] * num_video_frames

    norm = [min(1.0, (v / max_rms) * 1.35) for v in rms_vals]
    smoothed = []
    for i in range(len(norm)):
        prev_v = norm[i - 1] if i > 0 else norm[i]
        next_v = norm[i + 1] if i + 1 < len(norm) else norm[i]
        smoothed.append(0.25 * prev_v + 0.5 * norm[i] + 0.25 * next_v)
    return smoothed


def render_vector_primitives(
    draw: ImageDraw.ImageDraw,
    shapes: list,
    map_x,
    map_y,
    scale_val,
    default_outline=(28, 25, 36, 255),
    outline_width: int = 4,
):
    """
    Gemini നൽകുന്ന 2D Vector Shape Recipe (ellipse, rect, polygon, line, arc)
    സുരക്ഷിതമായി വരയ്ക്കുന്നു (കൃത്യമായ bounding box normalization-ഓടെ).
    """
    if not isinstance(shapes, list):
        return

    for sh in shapes[:18]:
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


def create_dynamic_background(bg_spec: dict) -> Image.Image:
    """
    ഏത് ലൊക്കേഷനും (കാട്, കടൽത്തീരം, ആശുപത്രി, പോലീസ് സ്റ്റേഷൻ, അമ്പലം, മാർക്കറ്റ്, വീട്, ബസ്...)
    Gemini നൽകുന്ന bg_spec അനുസരിച്ച് തത്സമയം 2D പശ്ചാത്തലം നിർമ്മിക്കുന്നു.
    """
    bw, bh = 1280, 2240
    if not isinstance(bg_spec, dict):
        bg_spec = {}

    top_c = safe_rgb(bg_spec.get("sky_top_rgb"), (116, 196, 248))
    mid_c = safe_rgb(bg_spec.get("sky_bottom_rgb"), (224, 242, 255))
    ground_c = safe_rgb(bg_spec.get("ground_rgb"), (96, 165, 86))
    floor_style = str(bg_spec.get("floor_style", "plain")).lower().strip()
    horizon_ratio = float(bg_spec.get("horizon_ratio", 0.62))
    horizon_ratio = max(0.50, min(0.72, horizon_ratio))

    img = Image.new("RGB", (bw, bh), top_c)
    draw = ImageDraw.Draw(img)

    horizon_y = int(bh * horizon_ratio)
    for y in range(horizon_y):
        t = y / float(max(1, horizon_y))
        r = int(top_c[0] * (1 - t) + mid_c[0] * t)
        g = int(top_c[1] * (1 - t) + mid_c[1] * t)
        b = int(top_c[2] * (1 - t) + mid_c[2] * t)
        draw.line([(0, y), (bw, y)], fill=(r, g, b))

    # തറ / നിലം (Ground / Floor)
    draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)
    draw.line([(0, horizon_y), (bw, horizon_y)], fill=(45, 55, 48), width=6)

    if floor_style == "road":
        draw.polygon([(400, horizon_y), (880, horizon_y), (1230, bh), (50, bh)], fill=(86, 92, 102))
        for ry in range(horizon_y + 70, bh, 190):
            draw.rectangle([bw // 2 - 12, ry, bw // 2 + 12, ry + 85], fill=(250, 204, 21))
    elif floor_style == "tiles":
        tile_line = blend_rgb(ground_c, (0, 0, 0), 0.14)[:3]
        for ty in range(horizon_y + 80, bh, 110):
            draw.line([(0, ty), (bw, ty)], fill=tile_line, width=4)
        for tx in range(0, bw, 160):
            draw.line([(tx, horizon_y), (tx, bh)], fill=tile_line, width=4)
    elif floor_style == "water_shore":
        # കടൽ / പുഴ തിരമാലകൾ
        water_c = (37, 150, 225)
        draw.rectangle([0, horizon_y, bw, horizon_y + 240], fill=water_c)
        for wy in range(horizon_y + 40, horizon_y + 230, 55):
            draw.line([(40, wy), (bw - 40, wy)], fill=(224, 242, 254), width=6)
    elif floor_style == "grass":
        tuft_c = blend_rgb(ground_c, (20, 80, 20), 0.22)[:3]
        rng = np.random.default_rng(19)
        for _ in range(36):
            gx = int(rng.integers(50, bw - 50))
            gy = int(rng.integers(horizon_y + 30, bh - 60))
            draw.line([(gx, gy), (gx - 12, gy - 22)], fill=tuft_c, width=5)
            draw.line([(gx, gy), (gx + 12, gy - 20)], fill=tuft_c, width=5)

    # Gemini നൽകിയ Scene Elements (0..100 normalized scene grid) വരയ്ക്കുന്നു
    bg_shapes = bg_spec.get("bg_shapes", [])
    if isinstance(bg_shapes, list) and len(bg_shapes) > 0:
        render_vector_primitives(
            draw=draw,
            shapes=bg_shapes,
            map_x=lambda v: int((max(-10.0, min(110.0, float(v))) / 100.0) * bw),
            map_y=lambda v: int((max(-10.0, min(110.0, float(v))) / 100.0) * bh),
            scale_val=lambda v: (float(v) / 100.0) * bw,
            default_outline=(38, 42, 52, 220),
            outline_width=5,
        )
    else:
        # Fallback soft hills & clouds if bg_shapes omitted
        for cx, cy, cw in [(220, 240, 240), (780, 310, 290)]:
            draw.ellipse([cx, cy, cx + cw, cy + 95], fill=(255, 255, 255))
        draw.ellipse([-180, horizon_y - 260, 680, horizon_y + 170], fill=blend_rgb(ground_c, (30, 90, 40), 0.25)[:3])
        draw.ellipse([480, horizon_y - 300, 1420, horizon_y + 170], fill=blend_rgb(ground_c, (20, 75, 35), 0.32)[:3])

    img = img.filter(ImageFilter.GaussianBlur(radius=1.6))
    return img


def draw_dynamic_prop(
    draw: ImageDraw.ImageDraw,
    prop_spec: dict,
    cx: int,
    cy: int,
    scale: float = 1.0,
    phase: float = 0.0,
):
    """
    കഥയിൽ വരുന്ന ഏത് വസ്തുവും (കുട, ബാറ്റ്, തേങ്ങ, സ്റ്റെതസ്കോപ്പ്, സൈക്കിൾ, മീൻ, കറിപ്പാത്രം,
    പണം, പുസ്തകം, കുപ്പി, സമ്മാനം...) Gemini നൽകുന്ന prop_shapes അനുസരിച്ച് വരയ്ക്കുന്നു.
    """
    if not isinstance(prop_spec, dict):
        return
    name = str(prop_spec.get("name", "none")).lower().strip()
    if not name or name == "none":
        return

    shapes = prop_spec.get("shapes", [])
    # തിളക്കം വേണമെങ്കിൽ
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
        # [-50..50] normalized grid centered at (cx, cy)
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

    # Built-in fallback shapes for common keywords if shapes list was empty
    outline = (28, 24, 34, 255)
    ow = max(2, int(4 * scale))
    r = int(28 * scale)
    if "phone" in name or "mobile" in name:
        w, h = int(42 * scale), int(76 * scale)
        draw.rounded_rectangle([cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2], radius=int(10 * scale), fill=(30, 41, 59, 255), outline=outline, width=ow)
        draw.rounded_rectangle([cx - w // 2 + 4, cy - h // 2 + 6, cx + w // 2 - 4, cy + h // 2 - 6], radius=int(6 * scale), fill=(56, 189, 248, 255))
    elif "umbrella" in name or "kuda" in name:
        draw.pieslice([cx - 52, cy - 48, cx + 52, cy + 32], start=180, end=360, fill=(220, 38, 38, 255), outline=outline, width=ow)
        draw.line([(cx, cy - 8), (cx, cy + 44)], fill=outline, width=ow)
    elif "book" in name or "paper" in name:
        w, h = int(66 * scale), int(50 * scale)
        draw.rounded_rectangle([cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2], radius=int(8 * scale), fill=(239, 68, 68, 255), outline=outline, width=ow)
        draw.line([(cx, cy - h // 2), (cx, cy + h // 2)], fill=outline, width=ow)
    elif "bag" in name or "suitcase" in name:
        w, h = int(64 * scale), int(56 * scale)
        draw.rounded_rectangle([cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2], radius=int(10 * scale), fill=(180, 83, 9, 255), outline=outline, width=ow)
        draw.arc([cx - 18, cy - h // 2 - 16, cx + 18, cy - h // 2 + 12], start=180, end=360, fill=outline, width=ow)
    else:
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(250, 204, 21, 255), outline=outline, width=ow)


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
    """ഹോളോഗ്രാം AI / റോബോട്ട് കഥാപാത്രത്തെ വരയ്ക്കുന്നു"""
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
        elif emotion == "angry":
            y1 = eye_y + 10 * s if side == -1 else eye_y - 10 * s
            y2 = eye_y - 10 * s if side == -1 else eye_y + 10 * s
            d.line([(ex - 22 * s, y1), (ex + 22 * s, y2)], fill=(248, 113, 113, 255), width=9 * s)
        else:
            d.ellipse([ex - 22 * s, eye_y - 24 * s, ex + 22 * s, eye_y + 24 * s], fill=cyan_glow)
            d.ellipse([ex - 8 * s, eye_y - 12 * s, ex + 6 * s, eye_y + 2 * s], fill=(255, 255, 255, 255))

    my = head_top + 185 * s
    if is_speaking and mouth_open > 0.14:
        mw = int((26 + mouth_open * 22) * s)
        mh = int((8 + mouth_open * 18) * s)
        d.rounded_rectangle([cx - mw, my - mh, cx + mw, my + mh], radius=10 * s, fill=cyan_glow)
    else:
        if emotion in ("happy", "laughing"):
            d.arc([cx - 32 * s, my - 14 * s, cx + 32 * s, my + 18 * s], start=15, end=165, fill=cyan_glow, width=7 * s)
        elif emotion in ("sad", "scared"):
            d.arc([cx - 28 * s, my + 4 * s, cx + 28 * s, my + 26 * s], start=195, end=345, fill=cyan_glow, width=7 * s)
        else:
            d.line([(cx - 26 * s, my), (cx + 26 * s, my)], fill=cyan_glow, width=7 * s)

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
    """
    ഏത് മൃഗത്തെയും പക്ഷിയെയും സാങ്കൽപ്പിക ജീവിയെയും (കോഴി, കാക്ക, നായ, പൂച്ച, പുലി, ആന,
    കുരങ്ങ്, പശു, ആട്, മുയൽ, പാമ്പ്, പ്രേതം, ഏലിയൻ...) char_spec അനുസരിച്ച് വരയ്ക്കുന്നു.
    """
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
    tail_style = str(char_spec.get("tail_style", "long")).lower().strip()
    pattern = str(char_spec.get("pattern", "none")).lower().strip()
    has_wings = bool(char_spec.get("has_wings", species in ("hen", "chicken", "crow", "bird", "duck", "eagle", "parrot")))
    has_horns = bool(char_spec.get("has_horns", species in ("cow", "goat", "bull", "deer")))
    is_ghost = species in ("ghost", "spirit")

    body_col = body_rgb + (215 if is_ghost else 255,)
    body_shadow = blend_rgb(body_rgb, (0, 0, 0), 0.18)
    accent_col = accent_rgb + (255,)

    cx = w // 2
    foot_y = 1210 * s
    bounce = int(abs(math.sin(global_frame * 0.35)) * 14 * s) if is_speaking else int(math.sin(global_frame * 0.12) * 5 * s)

    body_cy = 835 * s - bounce
    head_cx = cx + 18 * s
    head_cy = 565 * s - bounce

    # 1. നിലത്തുള്ള നിഴൽ
    d.ellipse([cx - 140 * s, foot_y - 18 * s, cx + 140 * s, foot_y + 26 * s], fill=(0, 0, 0, 60))

    # 2. വാൽ (Tail)
    wag = int(math.sin(global_frame * 0.35) * 26 * s)
    if not is_ghost and tail_style != "none":
        if tail_style == "feathers":
            for ang_off in (-25, 0, 25):
                d.ellipse([cx - 175 * s, body_cy - 55 * s + ang_off * s, cx - 75 * s, body_cy + 15 * s + ang_off * s], fill=accent_col, outline=outline, width=ow)
        elif tail_style == "fluffy":
            d.ellipse([cx - 165 * s, body_cy + 10 * s + wag // 2, cx - 85 * s, body_cy + 90 * s + wag // 2], fill=accent_col, outline=outline, width=ow)
        else:
            d.line([(cx - 95 * s, body_cy + 55 * s), (cx - 175 * s, body_cy - 35 * s + wag)], fill=outline, width=28 * s)
            d.line([(cx - 95 * s, body_cy + 55 * s), (cx - 175 * s, body_cy - 35 * s + wag)], fill=body_col, width=18 * s)

    # 3. കാലുകൾ (Legs / Claws)
    if is_ghost:
        d.polygon(
            [
                (cx - 125 * s, body_cy),
                (cx + 125 * s, body_cy),
                (cx + 115 * s, foot_y - 55 * s),
                (cx + 55 * s, foot_y - 85 * s),
                (cx, foot_y - 45 * s),
                (cx - 55 * s, foot_y - 85 * s),
                (cx - 115 * s, foot_y - 55 * s),
            ],
            fill=body_col,
            outline=outline,
        )
    else:
        leg_col = (245, 158, 11, 255) if has_wings else body_shadow
        for lx in (cx - 52 * s, cx + 52 * s):
            d.line([(lx, body_cy + 115 * s), (lx, foot_y - 22 * s)], fill=outline, width=36 * s if not has_wings else 20 * s)
            d.line([(lx, body_cy + 115 * s), (lx, foot_y - 22 * s)], fill=leg_col, width=26 * s if not has_wings else 12 * s)
            d.rounded_rectangle([lx - 26 * s, foot_y - 30 * s, lx + 38 * s, foot_y + 4 * s], radius=14 * s, fill=leg_col, outline=outline, width=ow)

    # 4. ഉടൽ (Torso)
    d.ellipse([cx - 122 * s, body_cy - 145 * s, cx + 122 * s, body_cy + 155 * s], fill=body_col, outline=outline, width=ow)
    # വയർ ഭാഗം (Belly patch)
    d.ellipse([cx - 68 * s, body_cy - 85 * s, cx + 82 * s, body_cy + 115 * s], fill=accent_col)

    # വരകൾ / പുള്ളികൾ (Tiger stripes / Leopard spots)
    if pattern == "stripes":
        for sy in (-60, -15, 30, 75):
            d.line([(cx - 112 * s, body_cy + sy * s), (cx - 55 * s, body_cy + (sy + 12) * s)], fill=outline, width=10 * s)
            d.line([(cx + 55 * s, body_cy + (sy + 12) * s), (cx + 112 * s, body_cy + sy * s)], fill=outline, width=10 * s)
    elif pattern == "spots":
        for sx, sy in [(-75, -45), (-65, 35), (75, -30), (68, 45)]:
            d.ellipse([cx + sx * s - 14 * s, body_cy + sy * s - 14 * s, cx + sx * s + 14 * s, body_cy + sy * s + 14 * s], fill=outline)

    # 5. ചെവികൾ / കൊമ്പുകൾ / പൂവ് (Ears / Horns / Comb)
    if has_horns:
        d.arc([head_cx - 125 * s, head_cy - 175 * s, head_cx - 35 * s, head_cy - 65 * s], start=90, end=250, fill=(245, 245, 240, 255), width=18 * s)
        d.arc([head_cx + 35 * s, head_cy - 175 * s, head_cx + 125 * s, head_cy - 65 * s], start=290, end=90, fill=(245, 245, 240, 255), width=18 * s)

    if species in ("hen", "chicken", "rooster"):
        # കോഴിയുടെ ചുവന്ന പൂവ് (Comb)
        for kx in (-24, 0, 24):
            d.ellipse([head_cx + kx * s - 16 * s, head_cy - 148 * s, head_cx + kx * s + 16 * s, head_cy - 102 * s], fill=(220, 38, 38, 255), outline=outline, width=4 * s)
    elif ear_style == "long":
        # മുയൽ / കഴുത നീണ്ട ചെവികൾ
        d.ellipse([head_cx - 78 * s, head_cy - 235 * s, head_cx - 26 * s, head_cy - 75 * s], fill=body_col, outline=outline, width=ow)
        d.ellipse([head_cx + 26 * s, head_cy - 235 * s, head_cx + 78 * s, head_cy - 75 * s], fill=body_col, outline=outline, width=ow)
    elif ear_style == "floppy":
        # നായ / ആന വലിയ ചെവികൾ
        ew = 78 * s if species == "elephant" else 42 * s
        d.ellipse([head_cx - 115 * s - ew // 2, head_cy - 65 * s, head_cx - 75 * s, head_cy + 75 * s], fill=body_shadow, outline=outline, width=ow)
        d.ellipse([head_cx + 75 * s, head_cy - 65 * s, head_cx + 115 * s + ew // 2, head_cy + 75 * s], fill=body_shadow, outline=outline, width=ow)
    elif ear_style == "round":
        d.ellipse([head_cx - 115 * s, head_cy - 135 * s, head_cx - 45 * s, head_cy - 65 * s], fill=body_col, outline=outline, width=ow)
        d.ellipse([head_cx + 45 * s, head_cy - 135 * s, head_cx + 115 * s, head_cy - 65 * s], fill=body_col, outline=outline, width=ow)
    elif ear_style == "pointed":
        d.polygon([(head_cx - 98 * s, head_cy - 55 * s), (head_cx - 75 * s, head_cy - 155 * s), (head_cx - 22 * s, head_cy - 85 * s)], fill=body_col, outline=outline)
        d.polygon([(head_cx + 22 * s, head_cy - 85 * s), (head_cx + 75 * s, head_cy - 155 * s), (head_cx + 98 * s, head_cy - 55 * s)], fill=body_col, outline=outline)

    # 6. തല (Animal Head)
    d.ellipse([head_cx - 112 * s, head_cy - 112 * s, head_cx + 112 * s, head_cy + 112 * s], fill=body_col, outline=outline, width=ow)

    # 7. കണ്ണുകൾ & പുരികങ്ങൾ
    eye_y = head_cy - 24 * s
    for side in (-1, 1):
        ex = head_cx + side * 42 * s
        if blink:
            d.arc([ex - 20 * s, eye_y - 8 * s, ex + 20 * s, eye_y + 10 * s], start=10, end=170, fill=outline, width=5 * s)
        else:
            d.ellipse([ex - 22 * s, eye_y - 24 * s, ex + 22 * s, eye_y + 24 * s], fill=(255, 255, 255, 255), outline=outline, width=4 * s)
            d.ellipse([ex - 10 * s, eye_y - 12 * s, ex + 12 * s, eye_y + 12 * s], fill=(22, 20, 30, 255))
            d.ellipse([ex - 4 * s, eye_y - 8 * s, ex + 3 * s, eye_y - 1 * s], fill=(255, 255, 255, 255))

    # 8. കൊക്ക് / തുമ്പിക്കൈ / മൂക്കും വായയും (Beak / Trunk / Snout + Lip Sync)
    my = head_cy + 42 * s
    if snout_style == "beak" or has_wings:
        beak_col = (245, 158, 11, 255)
        open_gap = int(mouth_open * 22 * s) if is_speaking else 0
        # മേൽക്കൊക്ക്
        d.polygon([(head_cx - 24 * s, my - 12 * s), (head_cx + 46 * s, my + 2 * s), (head_cx - 24 * s, my + 12 * s)], fill=beak_col, outline=outline)
        # കീഴ്ക്കൊക്ക്
        d.polygon([(head_cx - 20 * s, my + 10 * s), (head_cx + 38 * s, my + 14 * s + open_gap), (head_cx - 20 * s, my + 24 * s + open_gap)], fill=(217, 119, 6, 255), outline=outline)
    elif snout_style == "trunk" or species == "elephant":
        swing = int(math.sin(global_frame * 0.25) * 18 * s)
        d.line([(head_cx + 12 * s, my - 10 * s), (head_cx + 58 * s + swing, my + 85 * s), (head_cx + 28 * s + swing, my + 125 * s)], fill=outline, width=44 * s)
        d.line([(head_cx + 12 * s, my - 10 * s), (head_cx + 58 * s + swing, my + 85 * s), (head_cx + 28 * s + swing, my + 125 * s)], fill=body_col, width=32 * s)
    else:
        # Snout / Muzzle
        d.ellipse([head_cx - 52 * s, my - 22 * s, head_cx + 52 * s, my + 48 * s], fill=accent_col, outline=outline, width=4 * s)
        # മൂക്ക്
        d.ellipse([head_cx - 18 * s, my - 14 * s, head_cx + 18 * s, my + 8 * s], fill=(35, 28, 36, 255))
        if snout_style == "whiskers":
            for wy_off in (-4, 8):
                d.line([(head_cx - 88 * s, my + wy_off * s), (head_cx - 32 * s, my + wy_off * s)], fill=outline, width=4 * s)
                d.line([(head_cx + 32 * s, my + wy_off * s), (head_cx + 88 * s, my + wy_off * s)], fill=outline, width=4 * s)
        # വായ (Lip sync)
        if is_speaking and mouth_open > 0.14:
            oh = int((8 + mouth_open * 22) * s)
            ow_m = int((16 + mouth_open * 12) * s)
            d.ellipse([head_cx - ow_m, my + 12 * s, head_cx + ow_m, my + 12 * s + oh], fill=(153, 27, 45, 255), outline=outline, width=4 * s)
        else:
            d.arc([head_cx - 24 * s, my + 6 * s, head_cx + 24 * s, my + 28 * s], start=15, end=165, fill=outline, width=5 * s)

    # 9. ചിറകുകൾ / മുൻകൈകൾ (Wings or Front Paws)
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
    """
    Universal Character Router:
    - entity_kind == "robot" -> Floating AI Robot
    - entity_kind == "animal" -> Dynamic Animal / Bird / Creature
    - entity_kind == "human"  -> Full-Body Human with dynamic clothes, headgear, accessories & actions
    """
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

    # Human character with dynamic attributes from Gemini
    gender = str(char_spec.get("gender", "male")).lower().strip()
    age_group = str(char_spec.get("age_group", "adult")).lower().strip()
    hair_style = str(char_spec.get("hair_style", "long" if gender == "female" else "short")).lower().strip()
    garment = str(char_spec.get("bottom_type", "saree" if gender == "female" and age_group != "child" else "pants")).lower().strip()
    headgear = str(char_spec.get("headgear", "none")).lower().strip()
    accessory = str(char_spec.get("accessory", "none")).lower().strip()

    skin_rgb = safe_rgb(char_spec.get("skin_rgb"), (238, 186, 152))
    hair_default = (226, 230, 238) if age_group == "elderly" else (28, 25, 34)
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

    bend_factor = 0.0
    if action == "bend_pickup":
        bend_factor = math.sin(min(1.0, action_progress) * math.pi)

    hip_y = int((765 + bend_factor * 95) * s)
    shoulder_y = int((475 + bend_factor * 215) * s)
    torso_shift_x = int(bend_factor * 95 * s)
    head_cx = cx + int(bend_factor * 145 * s)
    head_cy = int((295 + bend_factor * 290) * s)

    # 1. നിലത്തുള്ള നിഴൽ
    d.ellipse([cx - 145 * s, foot_y - 18 * s, cx + 145 * s, foot_y + 28 * s], fill=(0, 0, 0, 62))

    # 2. കാലുകളും വസ്ത്രവും
    knee_bend_x = int(bend_factor * 28 * s)
    left_hip = (cx - 46 * s, hip_y)
    right_hip = (cx + 46 * s, hip_y)
    left_ankle = (cx - 54 * s, foot_y - 26 * s)
    right_ankle = (cx + 54 * s, foot_y - 26 * s)

    if garment in ("mundu", "saree", "robe"):
        d.polygon(
            [
                (cx - 86 * s, hip_y - 10 * s),
                (cx + 86 * s, hip_y - 10 * s),
                (cx + 96 * s, foot_y - 24 * s),
                (cx - 96 * s, foot_y - 24 * s),
            ],
            fill=pants,
            outline=outline,
        )
        d.line([(cx - 92 * s, foot_y - 46 * s), (cx + 92 * s, foot_y - 46 * s)], fill=collar, width=10 * s)
    elif garment == "skirt":
        for hx, ax in [(left_hip[0], left_ankle[0]), (right_hip[0], right_ankle[0])]:
            d.line([(hx, hip_y + 80 * s), (ax, foot_y - 20 * s)], fill=outline, width=34 * s)
            d.line([(hx, hip_y + 80 * s), (ax, foot_y - 20 * s)], fill=skin, width=24 * s)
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
        l_knee = (left_hip[0] - knee_bend_x, (hip_y + foot_y) // 2)
        r_knee = (right_hip[0] - knee_bend_x, (hip_y + foot_y) // 2)
        d.line([left_hip, l_knee, left_ankle], fill=outline, width=54 * s)
        d.line([left_hip, l_knee, left_ankle], fill=pants_shadow, width=42 * s)
        d.line([right_hip, r_knee, right_ankle], fill=outline, width=54 * s)
        d.line([right_hip, r_knee, right_ankle], fill=pants, width=42 * s)
        d.rounded_rectangle([cx - 84 * s, hip_y - 22 * s, cx + 84 * s, hip_y + 42 * s], radius=24 * s, fill=pants, outline=outline, width=ow)

    for ax in (left_ankle[0], right_ankle[0]):
        d.rounded_rectangle([ax - 28 * s, foot_y - 34 * s, ax + 46 * s, foot_y + 6 * s], radius=18 * s, fill=shoes, outline=outline, width=ow)

    # 3. പിൻഭാഗത്തെ കൈ
    back_shoulder = (cx - 88 * s + torso_shift_x, shoulder_y + 22 * s)
    sway = math.sin(global_frame * 0.12) * 8 * s
    back_elbow = (back_shoulder[0] - 28 * s, back_shoulder[1] + 125 * s)
    back_hand = (back_shoulder[0] - 18 * s + sway, back_shoulder[1] + 245 * s)
    if action in ("celebrate", "head_in_hands"):
        back_elbow = (back_shoulder[0] - 65 * s, back_shoulder[1] - 45 * s)
        back_hand = (head_cx - 75 * s, head_cy - 40 * s) if action == "head_in_hands" else (back_shoulder[0] - 85 * s, back_shoulder[1] - 145 * s)
    draw_arm(d, back_shoulder, back_elbow, back_hand, shirt_shadow, skin_shadow, outline, s)

    # 4. ഉടൽ / ഷർട്ട്
    torso_pts = [
        (cx - 96 * s + torso_shift_x, shoulder_y),
        (cx + 96 * s + torso_shift_x, shoulder_y),
        (cx + 84 * s, hip_y + 12 * s),
        (cx - 84 * s, hip_y + 12 * s),
    ]
    d.polygon(torso_pts, fill=shirt, outline=outline)
    d.line(torso_pts + [torso_pts[0]], fill=outline, width=ow)
    tcx = cx + torso_shift_x
    d.polygon([(tcx - 42 * s, shoulder_y), (tcx, shoulder_y + 56 * s), (tcx + 42 * s, shoulder_y)], fill=collar, outline=outline)

    # 5. കഴുത്ത് & തല
    d.rounded_rectangle([head_cx - 26 * s, head_cy + 92 * s, head_cx + 26 * s, shoulder_y + 18 * s], radius=14 * s, fill=skin_shadow, outline=outline, width=ow)

    if hair_style == "long":
        d.rounded_rectangle([head_cx - 116 * s, head_cy - 65 * s, head_cx + 116 * s, head_cy + 165 * s], radius=80 * s, fill=hair, outline=outline, width=ow)
    elif hair_style == "bun":
        d.ellipse([head_cx - 48 * s, head_cy - 175 * s, head_cx + 48 * s, head_cy - 95 * s], fill=hair, outline=outline, width=ow)

    d.ellipse([head_cx - 118 * s, head_cy - 12 * s, head_cx - 82 * s, head_cy + 44 * s], fill=skin_shadow, outline=outline, width=ow)
    d.ellipse([head_cx + 82 * s, head_cy - 12 * s, head_cx + 118 * s, head_cy + 44 * s], fill=skin_shadow, outline=outline, width=ow)

    d.rounded_rectangle([head_cx - 102 * s, head_cy - 112 * s, head_cx + 102 * s, head_cy + 118 * s], radius=94 * s, fill=skin, outline=outline, width=ow)
    cheek_rgb = (238, 108, 118) if emotion in ("happy", "laughing", "surprised") else (232, 128, 128)
    cheek_fill = blend_rgb(skin_rgb, cheek_rgb, 0.28)
    d.ellipse([head_cx - 78 * s, head_cy + 22 * s, head_cx - 38 * s, head_cy + 48 * s], fill=cheek_fill)
    d.ellipse([head_cx + 38 * s, head_cy + 22 * s, head_cx + 78 * s, head_cy + 48 * s], fill=cheek_fill)

    if hair_style != "bald":
        d.pieslice([head_cx - 108 * s, head_cy - 128 * s, head_cx + 108 * s, head_cy + 12 * s], start=180, end=360, fill=hair, outline=outline, width=ow)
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

    # Headgear (Police cap, Crown, Chef hat, Turban, Cap)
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
    elif headgear == "chef_hat":
        d.ellipse([head_cx - 95 * s, head_cy - 195 * s, head_cx + 95 * s, head_cy - 105 * s], fill=(255, 255, 255, 255), outline=outline, width=ow)
        d.rectangle([head_cx - 78 * s, head_cy - 135 * s, head_cx + 78 * s, head_cy - 88 * s], fill=(255, 255, 255, 255), outline=outline, width=ow)
    elif headgear in ("cap", "helmet"):
        d.pieslice([head_cx - 112 * s, head_cy - 148 * s, head_cx + 112 * s, head_cy - 55 * s], start=180, end=360, fill=(220, 38, 38, 255), outline=outline, width=ow)

    # കണ്ണുകൾ
    eye_y = head_cy - 10 * s
    for side in (-1, 1):
        ex = head_cx + side * 42 * s
        if blink:
            d.arc([ex - 22 * s, eye_y - 8 * s, ex + 22 * s, eye_y + 12 * s], start=10, end=170, fill=outline, width=5 * s)
        else:
            d.ellipse([ex - 22 * s, eye_y - 24 * s, ex + 22 * s, eye_y + 24 * s], fill=(255, 255, 255, 255), outline=outline, width=4 * s)
            look_x = 5 * s
            look_y = 6 * s if action in ("point_ground", "bend_pickup", "cook_stir") else 0
            d.ellipse([ex - 11 * s + look_x, eye_y - 12 * s + look_y, ex + 11 * s + look_x, eye_y + 12 * s + look_y], fill=(24, 22, 32, 255))
            d.ellipse([ex - 5 * s + look_x, eye_y - 8 * s + look_y, ex + 2 * s + look_x, eye_y - 1 * s + look_y], fill=(255, 255, 255, 255))

    # കണ്ണട (Glasses)
    if accessory == "glasses" or age_group == "elderly":
        d.ellipse([head_cx - 72 * s, eye_y - 30 * s, head_cx - 12 * s, eye_y + 30 * s], outline=(30, 30, 38, 255), width=5 * s)
        d.ellipse([head_cx + 12 * s, eye_y - 30 * s, head_cx + 72 * s, eye_y + 30 * s], outline=(30, 30, 38, 255), width=5 * s)
        d.line([(head_cx - 12 * s, eye_y), (head_cx + 12 * s, eye_y)], fill=(30, 30, 38, 255), width=5 * s)

    # പുരികങ്ങൾ
    brow_y = head_cy - 46 * s
    for side in (-1, 1):
        bx1 = head_cx + side * 20 * s
        bx2 = head_cx + side * 64 * s
        if emotion == "angry":
            y1, y2 = brow_y + 8 * s, brow_y - 8 * s
        elif emotion in ("sad", "scared"):
            y1, y2 = brow_y - 6 * s, brow_y + 8 * s
        elif emotion in ("surprised", "happy", "laughing"):
            y1, y2 = brow_y - 8 * s, brow_y - 10 * s
        else:
            y1, y2 = brow_y, brow_y - 2 * s
        d.line([(bx1, y1), (bx2, y2)], fill=hair, width=7 * s)

    d.arc([head_cx - 8 * s, head_cy + 4 * s, head_cx + 10 * s, head_cy + 28 * s], start=290, end=110, fill=outline, width=4 * s)

    # ചുണ്ടുകൾ & Lip Sync
    my = head_cy + 62 * s
    if is_speaking and mouth_open > 0.14:
        open_h = int((8 + mouth_open * 24) * s)
        open_w = int((18 + mouth_open * 14) * s)
        d.ellipse([head_cx - open_w, my - open_h // 2, head_cx + open_w, my + open_h], fill=(153, 27, 45, 255), outline=outline, width=4 * s)
        if mouth_open > 0.42:
            d.pieslice([head_cx - open_w + 5 * s, my, head_cx + open_w - 5 * s, my + open_h + 3 * s], start=180, end=360, fill=(244, 114, 132, 255))
    else:
        if emotion in ("happy", "laughing"):
            d.arc([head_cx - 26 * s, my - 12 * s, head_cx + 26 * s, my + 16 * s], start=15, end=165, fill=outline, width=5 * s)
        elif emotion in ("sad", "angry", "scared"):
            d.arc([head_cx - 24 * s, my + 4 * s, head_cx + 24 * s, my + 24 * s], start=195, end=345, fill=outline, width=5 * s)
        elif emotion == "surprised":
            d.ellipse([head_cx - 12 * s, my - 6 * s, head_cx + 12 * s, my + 14 * s], fill=(153, 27, 45, 255), outline=outline, width=4 * s)
        else:
            d.line([(head_cx - 20 * s, my + 3 * s), (head_cx + 20 * s, my + 3 * s)], fill=outline, width=5 * s)

    if accessory == "mustache" or (gender == "male" and age_group == "elderly"):
        d.arc([head_cx - 32 * s, head_cy + 38 * s, head_cx + 32 * s, head_cy + 62 * s], start=190, end=350, fill=hair, width=8 * s)

    if accessory == "stethoscope":
        d.arc([tcx - 52 * s, shoulder_y + 10 * s, tcx + 52 * s, shoulder_y + 125 * s], start=0, end=180, fill=(30, 41, 59, 255), width=8 * s)
        d.ellipse([tcx - 14 * s, shoulder_y + 115 * s, tcx + 14 * s, shoulder_y + 143 * s], fill=(148, 163, 184, 255), outline=outline, width=3 * s)

    # 6. മുൻവശത്തെ പ്രധാന കൈ
    front_shoulder = (cx + 76 * s + torso_shift_x, shoulder_y + 24 * s)
    pocket_pos = (cx + 58 * s, hip_y + 38 * s)

    if action in ("hold_item", "hold_phone"):
        front_elbow = (front_shoulder[0] + 72 * s, front_shoulder[1] + 75 * s)
        front_hand = (front_shoulder[0] + 115 * s, front_shoulder[1] - 10 * s)
    elif action == "head_in_hands":
        front_elbow = (front_shoulder[0] + 78 * s, front_shoulder[1] - 25 * s)
        front_hand = (head_cx + 75 * s, head_cy - 40 * s)
    elif action == "cook_stir":
        stir = int(math.sin(global_frame * 0.45) * 28 * s)
        front_elbow = (front_shoulder[0] + 85 * s, front_shoulder[1] + 55 * s)
        front_hand = (front_shoulder[0] + 155 * s + stir, front_shoulder[1] + 40 * s)
    elif action == "taste_spicy":
        front_elbow = (front_shoulder[0] + 72 * s, front_shoulder[1] + 25 * s)
        front_hand = (head_cx + 42 * s, head_cy + 75 * s)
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

    draw_arm(d, front_shoulder, front_elbow, front_hand, shirt, skin, outline, s)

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
    if not name_text:
        return
    clean_name = name_text.strip()[:16]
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


def draw_opening_text_hook(
    frame: Image.Image,
    hook_text: str,
    font_hook: ImageFont.FreeTypeFont,
) -> Image.Image:
    if not hook_text:
        return frame
    overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    wrapped = textwrap.fill(hook_text.strip(), width=28)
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
    overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    d.rounded_rectangle([70, 1480, WIDTH - 70, 1820], radius=34, fill=(15, 23, 42, 225), outline=(56, 189, 248, 255), width=5)
    wrapped = textwrap.fill(end_text.strip(), width=28)
    lines = wrapped.split("\n")[:2]
    yc = 1535
    for line in lines:
        d.text((WIDTH // 2, yc), line, font=font_title, fill=(255, 255, 255, 255), anchor="ma")
        yc += 62

    d.rounded_rectangle([WIDTH // 2 - 210, 1705, WIDTH // 2 + 210, 1785], radius=40, fill=(220, 38, 38, 255), outline=(255, 255, 255, 255), width=4)
    d.text((WIDTH // 2, 1745), "🔔 SUBSCRIBE FOR MORE!", font=font_sub, fill=(255, 255, 255, 255), anchor="mm")

    return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")


def generate_soft_bgm(total_seconds: float, bgm_wav_path: str):
    sr = 24000
    n_samples = int(total_seconds * sr)
    t = np.linspace(0, total_seconds, n_samples, endpoint=False)

    notes = [261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 392.00, 329.63]
    beat_dur = 0.65
    audio = np.zeros(n_samples, dtype=np.float32)

    num_beats = int(total_seconds / beat_dur) + 1
    for i in range(num_beats):
        start_idx = int(i * beat_dur * sr)
        end_idx = min(n_samples, int((i + 1.4) * beat_dur * sr))
        if start_idx >= n_samples:
            break
        seg_t = np.arange(end_idx - start_idx, dtype=np.float32) / sr
        freq = notes[i % len(notes)]
        env = np.exp(-3.2 * seg_t) * (1.0 - np.exp(-40.0 * seg_t))
        tone = (np.sin(2 * np.pi * freq * seg_t) + 0.25 * np.sin(4 * np.pi * freq * seg_t)) * env
        audio[start_idx:end_idx] += tone * 0.045

    audio += 0.015 * np.sin(2 * np.pi * 130.81 * t)
    pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)

    with wave.open(bgm_wav_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm16.tobytes())


def render_cartoon_video(
    scenes: list,
    temp_dir: str,
    output_mp4: str,
    character_cast: dict = None,
    end_screen_text: str = "",
    text_hook: str = "",
):
    if not isinstance(character_cast, dict):
        character_cast = {}

    font_tag = load_malayalam_font(28)
    font_hook = load_malayalam_font(38)
    font_end_title = load_malayalam_font(40)
    font_end_sub = load_malayalam_font(30)

    master_voice_wav = os.path.join(temp_dir, "master_voice.wav")
    sr = 24000
    pause_samples = np.zeros(int(sr * 0.20), dtype=np.int16)
    all_pcm = []
    timeline = []

    for sc in scenes:
        wav_path = sc["wav_path"]
        with wave.open(wav_path, "rb") as w:
            frames = w.readframes(w.getnframes())
        pcm = np.frombuffer(frames, dtype=np.int16)
        envelope = extract_lip_sync_envelope(wav_path, fps=FPS)
        extra_frames = int(round(0.20 * FPS))
        full_env = envelope + [0.0] * extra_frames
        timeline.append((sc, full_env))
        all_pcm.append(pcm)
        all_pcm.append(pause_samples)

    combined_pcm = np.concatenate(all_pcm)
    with wave.open(master_voice_wav, "wb") as w_out:
        w_out.setnchannels(1)
        w_out.setsampwidth(2)
        w_out.setframerate(sr)
        w_out.writeframes(combined_pcm.tobytes())

    total_duration = len(combined_pcm) / float(sr)
    bgm_wav = os.path.join(temp_dir, "bgm.wav")
    generate_soft_bgm(total_duration + 0.5, bgm_wav)

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-pix_fmt", "rgb24",
        "-r", str(FPS),
        "-i", "-",
        "-i", master_voice_wav,
        "-i", bgm_wav,
        "-filter_complex", "[1:a]volume=1.0[v];[2:a]volume=0.22[b];[v][b]amix=inputs=2:duration=first:dropout_transition=2[aout]",
        "-map", "0:v",
        "-map", "[aout]",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        output_mp4,
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    bg_cache = {}
    global_frame = 0
    total_scenes = len(timeline)

    try:
        for sc_idx, (sc, envelope) in enumerate(timeline):
            bg_spec = sc.get("bg_spec") or {}
            bg_key = str(bg_spec.get("setting_name", f"scene_{sc_idx}")).lower().strip()
            if bg_key not in bg_cache:
                bg_cache[bg_key] = create_dynamic_background(bg_spec)
            bg_full = bg_cache[bg_key]

            left_id = str(sc.get("left_char_id", "char1")).strip()
            right_id = str(sc.get("right_char_id", "char2")).strip()
            speaker_id = str(sc.get("speaker_id", left_id)).strip()

            left_spec = character_cast.get(left_id, {"entity_kind": "human", "name": left_id})
            right_spec = character_cast.get(right_id, {"entity_kind": "human", "name": right_id})

            left_name = str(sc.get("left_name") or left_spec.get("name", "")).strip()
            right_name = str(sc.get("right_name") or right_spec.get("name", "")).strip()

            emotion = sc.get("emotion", "neutral")
            action = sc.get("action", "talk_gesture")
            prop_spec = sc.get("prop_spec") or {"name": "none"}
            prop_state = str(sc.get("prop_state", "none")).lower().strip()
            shot = str(sc.get("shot", "full_body")).lower().strip()

            n_frames = len(envelope)
            for f_idx in range(n_frames):
                progress = f_idx / float(max(1, n_frames - 1))
                ease = progress * progress * (3 - 2 * progress)

                base_zoom = 1.24 if shot == "medium" else 1.0
                zoom = base_zoom + 0.05 * ease
                crop_w = int(WIDTH / zoom)
                crop_h = int(HEIGHT / zoom)

                pan_shift = -30 if speaker_id == left_id else (30 if speaker_id == right_id else 0)
                cx_bg = (bg_full.width // 2) + int(pan_shift * ease)
                cy_bg = (bg_full.height // 2) - (130 if shot == "medium" else 0)
                x1 = max(0, min(bg_full.width - crop_w, cx_bg - crop_w // 2))
                y1 = max(0, min(bg_full.height - crop_h, cy_bg - crop_h // 2))

                frame = bg_full.crop((x1, y1, x1 + crop_w, y1 + crop_h)).resize(
                    (WIDTH, HEIGHT), resample=Image.Resampling.BILINEAR
                )

                char_mult = 1.22 if shot == "medium" else 0.96
                ground_foot_y = 2050 if shot == "medium" else 1715

                blink = (global_frame % 95) in (0, 1, 2)
                mouth_val = envelope[f_idx]

                left_hand_screen = (360, 1180)
                right_hand_screen = (720, 1180)
                tag_layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
                td = ImageDraw.Draw(tag_layer)

                # ഇടതുവശത്തെ കഥാപാത്രം / ജീവി / റോബോട്ട്
                if left_id and left_id != "none":
                    l_speaking = speaker_id == left_id
                    l_emo = emotion if l_speaking else "neutral"
                    l_kind = str(left_spec.get("entity_kind", "human")).lower()
                    l_act = action if l_speaking else ("glitch" if l_kind in ("robot", "ai") and action == "glitch" else "idle")
                    l_sprite, l_hand, l_head_top = render_full_body_character(
                        char_spec=left_spec,
                        emotion=l_emo,
                        mouth_open=mouth_val if l_speaking else 0.0,
                        blink=blink,
                        is_speaking=l_speaking,
                        action=l_act,
                        action_progress=progress,
                        global_frame=global_frame,
                        flip_x=False,
                    )
                    base_scale = float(left_spec.get("scale", 1.0))
                    scale = max(0.65, min(1.25, base_scale)) * char_mult
                    sw, sh = int(l_sprite.width * scale), int(l_sprite.height * scale)
                    l_resized = l_sprite.resize((sw, sh), resample=Image.Resampling.LANCZOS)
                    paste_x = -20 if shot == "medium" else 10
                    paste_y = ground_foot_y - int(1210 * scale)
                    frame.paste(l_resized, (paste_x, paste_y), l_resized)
                    left_hand_screen = (paste_x + int(l_hand[0] * scale), paste_y + int(l_hand[1] * scale))

                    if left_name:
                        draw_character_name_tag(
                            td,
                            center_x=paste_x + sw // 2,
                            top_y=paste_y + int(l_head_top * scale),
                            name_text=left_name,
                            is_speaking=l_speaking,
                            is_ai=l_kind in ("robot", "ai"),
                            font_tag=font_tag,
                        )

                # വലതുവശത്തെ കഥാപാത്രം / ജീവി / റോബോട്ട്
                if right_id and right_id != "none" and right_id != left_id:
                    r_speaking = speaker_id == right_id
                    r_emo = emotion if r_speaking else "neutral"
                    r_kind = str(right_spec.get("entity_kind", "human")).lower()
                    r_act = action if r_speaking else ("glitch" if r_kind in ("robot", "ai") and action == "glitch" else "idle")
                    r_sprite, r_hand, r_head_top = render_full_body_character(
                        char_spec=right_spec,
                        emotion=r_emo,
                        mouth_open=mouth_val if r_speaking else 0.0,
                        blink=((global_frame + 32) % 95) in (0, 1, 2),
                        is_speaking=r_speaking,
                        action=r_act,
                        action_progress=progress,
                        global_frame=global_frame,
                        flip_x=True,
                    )
                    base_scale = float(right_spec.get("scale", 1.0))
                    scale = max(0.65, min(1.25, base_scale)) * char_mult
                    sw, sh = int(r_sprite.width * scale), int(r_sprite.height * scale)
                    r_resized = r_sprite.resize((sw, sh), resample=Image.Resampling.LANCZOS)
                    paste_x = WIDTH - sw + (20 if shot == "medium" else -10)
                    paste_y = ground_foot_y - int(1210 * scale)
                    frame.paste(r_resized, (paste_x, paste_y), r_resized)
                    right_hand_screen = (paste_x + int(r_hand[0] * scale), paste_y + int(r_hand[1] * scale))

                    if right_name:
                        draw_character_name_tag(
                            td,
                            center_x=paste_x + sw // 2,
                            top_y=paste_y + int(r_head_top * scale),
                            name_text=right_name,
                            is_speaking=r_speaking,
                            is_ai=r_kind in ("robot", "ai"),
                            font_tag=font_tag,
                        )

                frame = Image.alpha_composite(frame.convert("RGBA"), tag_layer).convert("RGB")

                # Dynamic Story Object / Prop (ഏത് വസ്തുവും തത്സമയം വരയ്ക്കുന്നു)
                prop_name = str(prop_spec.get("name", "none")).lower().strip()
                if prop_name and prop_name != "none" and prop_state != "none":
                    prop_layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
                    pd = ImageDraw.Draw(prop_layer)
                    spk_hand = left_hand_screen if speaker_id == left_id else right_hand_screen
                    lst_hand = right_hand_screen if speaker_id == left_id else left_hand_screen
                    phase = global_frame / float(FPS)

                    if prop_state == "ground":
                        if action == "bend_pickup" and progress > 0.52:
                            draw_dynamic_prop(pd, prop_spec, spk_hand[0], spk_hand[1], scale=1.15, phase=phase)
                        else:
                            gx = WIDTH // 2
                            gy = ground_foot_y - 22
                            pd.ellipse([gx - 38, gy + 16, gx + 38, gy + 32], fill=(0, 0, 0, 90))
                            draw_dynamic_prop(pd, prop_spec, gx, gy, scale=1.15, phase=phase)
                    elif prop_state in ("speaker_hand", "pocket_to_hand"):
                        draw_dynamic_prop(pd, prop_spec, spk_hand[0], spk_hand[1], scale=1.2, phase=phase)
                    elif prop_state == "center_table":
                        draw_dynamic_prop(pd, prop_spec, WIDTH // 2, ground_foot_y - 340, scale=1.35, phase=phase)
                    elif prop_state == "transfer":
                        t_x = int(spk_hand[0] * (1 - ease) + lst_hand[0] * ease)
                        t_y = int(spk_hand[1] * (1 - ease) + lst_hand[1] * ease) - int(math.sin(ease * math.pi) * 45)
                        draw_dynamic_prop(pd, prop_spec, t_x, t_y, scale=1.2, phase=phase)

                    frame = Image.alpha_composite(frame.convert("RGBA"), prop_layer).convert("RGB")

                # ആദ്യ സീനിൽ (3-5 സെക്കൻഡ്) മുകളിൽ Text Hook കാണിക്കുന്നു
                if sc_idx == 0 and text_hook:
                    frame = draw_opening_text_hook(frame, text_hook, font_hook)

                # അവസാന സീനിൽ Subscribe & Twist End Screen Card
                if sc_idx == total_scenes - 1 and end_screen_text and progress > 0.45:
                    frame = draw_end_screen_overlay(frame, end_screen_text, font_end_title, font_end_sub)

                proc.stdin.write(frame.tobytes())
                global_frame += 1

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encoding failed with exit code {ret}")
    except Exception:
        proc.kill()
        raise
