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

ROLE_THEMES = {
    "boy": {
        "skin": (244, 194, 160),
        "hair": (26, 24, 32),
        "shirt": (46, 125, 238),
        "pants": (36, 52, 84),
        "shoes": (32, 34, 42),
        "collar": (255, 255, 255),
        "scale": 0.94,
        "garment": "pants",
    },
    "girl": {
        "skin": (247, 202, 170),
        "hair": (24, 22, 30),
        "shirt": (232, 68, 148),
        "pants": (91, 33, 182),
        "shoes": (190, 24, 93),
        "collar": (255, 241, 242),
        "scale": 0.92,
        "garment": "skirt",
    },
    "teacher": {
        "skin": (235, 183, 148),
        "hair": (32, 28, 36),
        "shirt": (15, 138, 110),
        "pants": (13, 110, 88),
        "shoes": (55, 48, 46),
        "collar": (251, 191, 36),
        "scale": 1.05,
        "garment": "saree",
    },
    "mother": {
        "skin": (239, 188, 154),
        "hair": (28, 24, 32),
        "shirt": (147, 51, 234),
        "pants": (126, 34, 206),
        "shoes": (76, 29, 149),
        "collar": (250, 204, 21),
        "scale": 1.03,
        "garment": "saree",
    },
    "father": {
        "skin": (224, 170, 136),
        "hair": (34, 34, 42),
        "shirt": (234, 88, 12),
        "pants": (41, 48, 64),
        "shoes": (48, 36, 28),
        "collar": (255, 237, 213),
        "scale": 1.07,
        "garment": "pants",
    },
    "grandpa": {
        "skin": (220, 172, 140),
        "hair": (226, 230, 238),
        "shirt": (246, 244, 236),
        "pants": (252, 250, 242),
        "shoes": (92, 64, 44),
        "collar": (217, 119, 6),
        "scale": 1.02,
        "garment": "mundu",
    },
    "friend": {
        "skin": (232, 180, 146),
        "hair": (30, 26, 34),
        "shirt": (234, 174, 12),
        "pants": (48, 62, 78),
        "shoes": (35, 38, 46),
        "collar": (255, 255, 255),
        "scale": 0.95,
        "garment": "pants",
    },
    "narrator": {
        "skin": (235, 188, 154),
        "hair": (30, 30, 38),
        "shirt": (79, 70, 229),
        "pants": (49, 46, 129),
        "shoes": (30, 27, 75),
        "collar": (224, 231, 255),
        "scale": 1.0,
        "garment": "pants",
    },
}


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


def create_scene_background(setting: str) -> Image.Image:
    bw, bh = 1280, 2240
    img = Image.new("RGB", (bw, bh), (135, 206, 235))
    draw = ImageDraw.Draw(img)

    palettes = {
        "classroom": ((248, 244, 228), (226, 216, 190), (176, 132, 88)),
        "home_living": ((254, 243, 226), (238, 214, 184), (164, 110, 74)),
        "village_road": ((108, 194, 248), (218, 242, 255), (92, 162, 78)),
        "bus_rain": ((82, 108, 138), (148, 172, 196), (62, 78, 98)),
        "night_sky": ((18, 24, 58), (48, 62, 118), (24, 44, 38)),
        "tea_shop": ((253, 230, 195), (235, 198, 152), (144, 96, 58)),
    }
    top_c, mid_c, ground_c = palettes.get(setting, palettes["village_road"])

    horizon_y = int(bh * 0.62)
    for y in range(horizon_y):
        t = y / float(horizon_y)
        r = int(top_c[0] * (1 - t) + mid_c[0] * t)
        g = int(top_c[1] * (1 - t) + mid_c[1] * t)
        b = int(top_c[2] * (1 - t) + mid_c[2] * t)
        draw.line([(0, y), (bw, y)], fill=(r, g, b))

    if setting == "classroom":
        draw.rounded_rectangle([150, 280, 1130, 860], radius=28, fill=(34, 76, 58), outline=(120, 74, 42), width=22)
        draw.line([230, 400, 690, 400], fill=(235, 245, 240), width=6)
        draw.line([230, 480, 900, 480], fill=(235, 245, 240), width=6)
        draw.line([230, 560, 560, 560], fill=(253, 224, 71), width=6)
    elif setting in ("home_living", "tea_shop"):
        draw.rounded_rectangle([170, 270, 570, 740], radius=20, fill=(186, 230, 253), outline=(120, 72, 40), width=18)
        draw.line([370, 270, 370, 740], fill=(120, 72, 40), width=14)
        draw.line([170, 505, 570, 505], fill=(120, 72, 40), width=14)
        draw.rounded_rectangle([740, 320, 1080, 620], radius=16, fill=(254, 249, 195), outline=(146, 64, 14), width=14)
    elif setting == "night_sky":
        draw.ellipse([840, 200, 1020, 380], fill=(254, 249, 195))
        draw.ellipse([805, 180, 975, 350], fill=top_c)
        rng = np.random.default_rng(42)
        for _ in range(45):
            sx = int(rng.integers(60, bw - 60))
            sy = int(rng.integers(80, horizon_y - 120))
            sr = int(rng.integers(3, 7))
            draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(255, 255, 230))
        draw.ellipse([-120, horizon_y - 260, 540, horizon_y + 120], fill=(18, 36, 32))
        draw.ellipse([700, horizon_y - 220, 1340, horizon_y + 120], fill=(15, 30, 28))
    else:
        for cx, cy, cw in [(220, 240, 240), (780, 310, 290), (500, 170, 200)]:
            draw.ellipse([cx, cy, cx + cw, cy + 95], fill=(255, 255, 255))
            draw.ellipse([cx + 40, cy - 35, cx + cw - 30, cy + 75], fill=(255, 255, 255))
        draw.ellipse([-180, horizon_y - 270, 680, horizon_y + 170], fill=(74, 148, 86))
        draw.ellipse([480, horizon_y - 310, 1420, horizon_y + 170], fill=(60, 132, 74))

    draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)
    draw.line([(0, horizon_y), (bw, horizon_y)], fill=(45, 55, 48), width=6)

    if setting == "village_road":
        draw.polygon([(410, horizon_y), (870, horizon_y), (1220, bh), (60, bh)], fill=(92, 98, 108))
        for ry in range(horizon_y + 70, bh, 190):
            draw.rectangle([bw // 2 - 12, ry, bw // 2 + 12, ry + 85], fill=(250, 204, 21))

    img = img.filter(ImageFilter.GaussianBlur(radius=1.8))
    return img


def draw_prop(
    draw: ImageDraw.ImageDraw,
    prop_type: str,
    cx: int,
    cy: int,
    scale: float = 1.0,
    phase: float = 0.0,
):
    """കഥയിലെ വസ്തുക്കൾ (നാണയം, പുസ്തകം, പലഹാരം, സമ്മാനം) വരയ്ക്കുന്നു"""
    if not prop_type or prop_type == "none":
        return

    outline = (30, 26, 36, 255)
    ow = max(2, int(4 * scale))

    if prop_type == "coin":
        r = int(28 * scale)
        # തിളക്കം (Sparkle rays)
        pulse = 0.75 + 0.25 * math.sin(phase * 8.0)
        ray_len = int(r * 1.65 * pulse)
        for ang_deg in range(0, 360, 45):
            rad = math.radians(ang_deg + phase * 35)
            x2 = cx + int(math.cos(rad) * ray_len)
            y2 = cy + int(math.sin(rad) * ray_len)
            draw.line([(cx, cy), (x2, y2)], fill=(254, 240, 138, 230), width=max(2, int(3 * scale)))

        # സ്വർണ്ണ/വെള്ളി നാണയം (₹1 Coin)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(250, 204, 21, 255), outline=outline, width=ow)
        inner_r = int(r * 0.74)
        draw.ellipse([cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r], fill=(253, 224, 71, 255), outline=(180, 120, 10, 255), width=max(1, int(2 * scale)))
        # '1' ചിഹ്നം
        bw = max(2, int(4 * scale))
        draw.line([(cx, cy - int(r * 0.42)), (cx, cy + int(r * 0.42))], fill=(146, 64, 14, 255), width=bw)
        draw.line([(cx - int(r * 0.2), cy - int(r * 0.25)), (cx, cy - int(r * 0.42))], fill=(146, 64, 14, 255), width=bw)

    elif prop_type == "book":
        w, h = int(68 * scale), int(52 * scale)
        draw.rounded_rectangle([cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2], radius=int(8 * scale), fill=(220, 38, 38, 255), outline=outline, width=ow)
        draw.rectangle([cx - w // 2 + int(8 * scale), cy - h // 2 + int(6 * scale), cx + w // 2 - int(4 * scale), cy + h // 2 - int(6 * scale)], fill=(255, 255, 255, 255))
        draw.line([(cx, cy - h // 2), (cx, cy + h // 2)], fill=outline, width=ow)

    elif prop_type == "snack":
        r = int(30 * scale)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(245, 158, 11, 255), outline=outline, width=ow)
        draw.ellipse([cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2], fill=(251, 191, 36, 255))

    elif prop_type == "gift":
        w, h = int(62 * scale), int(58 * scale)
        draw.rounded_rectangle([cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2], radius=int(8 * scale), fill=(59, 130, 246, 255), outline=outline, width=ow)
        draw.rectangle([cx - int(6 * scale), cy - h // 2, cx + int(6 * scale), cy + h // 2], fill=(250, 204, 21, 255))
        draw.rectangle([cx - w // 2, cy - int(6 * scale), cx + w // 2, cy + int(6 * scale)], fill=(250, 204, 21, 255))

    elif prop_type == "flower":
        r = int(14 * scale)
        for ang in range(0, 360, 72):
            px = cx + int(math.cos(math.radians(ang)) * r * 1.2)
            py = cy + int(math.sin(math.radians(ang)) * r * 1.2)
            draw.ellipse([px - r, py - r, px + r, py + r], fill=(244, 63, 94, 255), outline=outline, width=max(1, int(2 * scale)))
        draw.ellipse([cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2], fill=(250, 204, 21, 255))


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
    """കൈമുട്ടും വിരലുകളും ഉള്ള പൂർണ്ണമായ കൈ വരയ്ക്കുന്നു"""
    # ഷർട്ട് സ്ലീവ് (Shoulder -> Elbow)
    draw.line([shoulder, elbow], fill=outline, width=38 * s)
    draw.line([shoulder, elbow], fill=sleeve_color, width=28 * s)
    draw.ellipse([shoulder[0] - 16 * s, shoulder[1] - 16 * s, shoulder[0] + 16 * s, shoulder[1] + 16 * s], fill=sleeve_color)

    # കൈത്തണ്ട (Elbow -> Hand)
    draw.line([elbow, hand], fill=outline, width=30 * s)
    draw.line([elbow, hand], fill=skin_color, width=20 * s)
    draw.ellipse([elbow[0] - 12 * s, elbow[1] - 12 * s, elbow[0] + 12 * s, elbow[1] + 12 * s], fill=skin_color)

    # കൈപ്പത്തി (Hand)
    hr = 18 * s
    draw.ellipse([hand[0] - hr, hand[1] - hr, hand[0] + hr, hand[1] + hr], fill=skin_color, outline=outline, width=4 * s)


def render_full_body_character(
    role: str,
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
    തല മുതൽ കാൽപ്പാദം വരെയുള്ള (Full-Body) 2D കാർട്ടൂൺ കഥാപാത്രത്തെ വരയ്ക്കുന്നു.
    Returns: (PIL.Image sprite, (hand_x, hand_y) in sprite 1x coordinates, (pocket_x, pocket_y))
    """
    theme = ROLE_THEMES.get(role, ROLE_THEMES["boy"])
    w, h = 640 * SUPERSAMPLE, 1280 * SUPERSAMPLE
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)

    s = SUPERSAMPLE
    outline = (26, 24, 34, 255)
    ow = 5 * s

    skin_rgb = theme["skin"]
    skin = skin_rgb + (255,)
    skin_shadow = blend_rgb(skin_rgb, (90, 50, 35), 0.16)
    hair = theme["hair"] + (255,)
    shirt_rgb = theme["shirt"]
    shirt = shirt_rgb + (255,)
    shirt_shadow = blend_rgb(shirt_rgb, (0, 0, 0), 0.16)
    pants = theme["pants"] + (255,)
    pants_shadow = blend_rgb(theme["pants"], (0, 0, 0), 0.18)
    shoes = theme["shoes"] + (255,)
    collar = theme["collar"] + (255,)
    garment = theme.get("garment", "pants")

    cx = w // 2
    foot_y = 1210 * s

    # കുനിഞ്ഞ് എടുക്കുന്ന ആക്ഷൻ (bend_pickup) കണക്കാക്കുന്നു
    bend_factor = 0.0
    if action == "bend_pickup":
        bend_factor = math.sin(min(1.0, action_progress) * math.pi)

    hip_y = int((765 + bend_factor * 95) * s)
    shoulder_y = int((475 + bend_factor * 215) * s)
    torso_shift_x = int(bend_factor * 95 * s)
    head_cx = cx + int(bend_factor * 145 * s)
    head_cy = int((295 + bend_factor * 290) * s)

    # 1. നിലത്തുള്ള നിഴൽ (Ground Shadow)
    d.ellipse([cx - 145 * s, foot_y - 18 * s, cx + 145 * s, foot_y + 28 * s], fill=(0, 0, 0, 62))

    # 2. കാലുകളും വസ്ത്രവും (Legs, Pants / Mundu / Saree / Skirt + Shoes)
    knee_bend_x = int(bend_factor * 28 * s)
    left_hip = (cx - 46 * s, hip_y)
    right_hip = (cx + 46 * s, hip_y)
    left_ankle = (cx - 54 * s, foot_y - 26 * s)
    right_ankle = (cx + 54 * s, foot_y - 26 * s)

    if garment in ("mundu", "saree"):
        # മുണ്ട് / സാരി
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
        # ബോർഡർ വര
        d.line([(cx - 92 * s, foot_y - 46 * s), (cx + 92 * s, foot_y - 46 * s)], fill=collar, width=10 * s)
    elif garment == "skirt":
        # കാലുകൾ + സ്കർട്ട്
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
        # പാന്റ്സ് (Left & Right Legs)
        l_knee = (left_hip[0] - knee_bend_x, (hip_y + foot_y) // 2)
        r_knee = (right_hip[0] - knee_bend_x, (hip_y + foot_y) // 2)
        d.line([left_hip, l_knee, left_ankle], fill=outline, width=54 * s)
        d.line([left_hip, l_knee, left_ankle], fill=pants_shadow, width=42 * s)
        d.line([right_hip, r_knee, right_ankle], fill=outline, width=54 * s)
        d.line([right_hip, r_knee, right_ankle], fill=pants, width=42 * s)
        # ഇടുപ്പ് ഭാഗം (Pelvis join)
        d.rounded_rectangle([cx - 84 * s, hip_y - 22 * s, cx + 84 * s, hip_y + 42 * s], radius=24 * s, fill=pants, outline=outline, width=ow)
        # പോക്കറ്റ് (Pocket) - പോക്കറ്റിൽ നിന്ന് എടുക്കുന്ന സീനിൽ വ്യക്തമായി കാണാൻ
        d.arc([cx + 22 * s, hip_y + 6 * s, cx + 76 * s, hip_y + 58 * s], start=10, end=140, fill=outline, width=5 * s)

    # ഷൂസ് / ചെരിപ്പ് (Shoes)
    for ax in (left_ankle[0], right_ankle[0]):
        d.rounded_rectangle([ax - 28 * s, foot_y - 34 * s, ax + 46 * s, foot_y + 6 * s], radius=18 * s, fill=shoes, outline=outline, width=ow)
        d.line([(ax - 22 * s, foot_y - 2 * s), (ax + 40 * s, foot_y - 2 * s)], fill=(255, 255, 255, 220), width=5 * s)

    # 3. പിൻഭാഗത്തെ കൈ (Back Arm)
    back_shoulder = (cx - 88 * s + torso_shift_x, shoulder_y + 22 * s)
    sway = math.sin(global_frame * 0.12) * 8 * s
    back_elbow = (back_shoulder[0] - 28 * s, back_shoulder[1] + 125 * s)
    back_hand = (back_shoulder[0] - 18 * s + sway, back_shoulder[1] + 245 * s)
    if action == "celebrate":
        back_elbow = (back_shoulder[0] - 65 * s, back_shoulder[1] - 45 * s)
        back_hand = (back_shoulder[0] - 85 * s, back_shoulder[1] - 145 * s)
    draw_arm(d, back_shoulder, back_elbow, back_hand, shirt_shadow, skin_shadow, outline, s)

    # 4. ഉടൽ / ഷർട്ട് (Torso)
    torso_pts = [
        (cx - 96 * s + torso_shift_x, shoulder_y),
        (cx + 96 * s + torso_shift_x, shoulder_y),
        (cx + 84 * s, hip_y + 12 * s),
        (cx - 84 * s, hip_y + 12 * s),
    ]
    d.polygon(torso_pts, fill=shirt, outline=outline)
    # ഔട്ട്‌ലൈൻ കട്ടിയാക്കുന്നു
    d.line(torso_pts + [torso_pts[0]], fill=outline, width=ow)
    # കോളർ
    tcx = cx + torso_shift_x
    d.polygon([(tcx - 42 * s, shoulder_y), (tcx, shoulder_y + 56 * s), (tcx + 42 * s, shoulder_y)], fill=collar, outline=outline)
    # ഷർട്ട് പോക്കറ്റ്
    d.rounded_rectangle([tcx + 24 * s, shoulder_y + 74 * s, tcx + 66 * s, shoulder_y + 122 * s], radius=8 * s, fill=shirt_shadow, outline=outline, width=3 * s)

    # 5. കഴുത്ത് & തല (Neck & Head)
    d.rounded_rectangle([head_cx - 26 * s, head_cy + 92 * s, head_cx + 26 * s, shoulder_y + 18 * s], radius=14 * s, fill=skin_shadow, outline=outline, width=ow)

    if role in ("girl", "teacher", "mother"):
        d.rounded_rectangle([head_cx - 116 * s, head_cy - 65 * s, head_cx + 116 * s, head_cy + 165 * s], radius=80 * s, fill=hair, outline=outline, width=ow)

    # ചെവികൾ
    d.ellipse([head_cx - 118 * s, head_cy - 12 * s, head_cx - 82 * s, head_cy + 44 * s], fill=skin_shadow, outline=outline, width=ow)
    d.ellipse([head_cx + 82 * s, head_cy - 12 * s, head_cx + 118 * s, head_cy + 44 * s], fill=skin_shadow, outline=outline, width=ow)

    # മുഖം (Opaque blended blush - no alpha transparency hole!)
    d.rounded_rectangle([head_cx - 102 * s, head_cy - 112 * s, head_cx + 102 * s, head_cy + 118 * s], radius=94 * s, fill=skin, outline=outline, width=ow)
    cheek_rgb = (238, 108, 118) if emotion in ("happy", "laughing", "surprised") else (232, 128, 128)
    cheek_fill = blend_rgb(skin_rgb, cheek_rgb, 0.28)
    d.ellipse([head_cx - 78 * s, head_cy + 22 * s, head_cx - 38 * s, head_cy + 48 * s], fill=cheek_fill)
    d.ellipse([head_cx + 38 * s, head_cy + 22 * s, head_cx + 78 * s, head_cy + 48 * s], fill=cheek_fill)

    # മുൻവശത്തെ മുടി (Front Hair)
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

    # കണ്ണുകൾ (Eyes)
    eye_y = head_cy - 10 * s
    for side in (-1, 1):
        ex = head_cx + side * 42 * s
        if blink:
            d.arc([ex - 22 * s, eye_y - 8 * s, ex + 22 * s, eye_y + 12 * s], start=10, end=170, fill=outline, width=5 * s)
        else:
            d.ellipse([ex - 22 * s, eye_y - 24 * s, ex + 22 * s, eye_y + 24 * s], fill=(255, 255, 255, 255), outline=outline, width=4 * s)
            look_x = 5 * s
            look_y = 6 * s if action in ("point_ground", "bend_pickup") else 0
            d.ellipse([ex - 11 * s + look_x, eye_y - 12 * s + look_y, ex + 11 * s + look_x, eye_y + 12 * s + look_y], fill=(24, 22, 32, 255))
            d.ellipse([ex - 5 * s + look_x, eye_y - 8 * s + look_y, ex + 2 * s + look_x, eye_y - 1 * s + look_y], fill=(255, 255, 255, 255))

    # പുരികങ്ങൾ (Eyebrows)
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

    # മൂക്ക്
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

    if role in ("father", "grandpa"):
        d.arc([head_cx - 32 * s, head_cy + 38 * s, head_cx + 32 * s, head_cy + 62 * s], start=190, end=350, fill=hair, width=8 * s)

    # 6. മുൻവശത്തെ പ്രധാന കൈ (Front Action Arm)
    front_shoulder = (cx + 76 * s + torso_shift_x, shoulder_y + 24 * s)
    pocket_pos = (cx + 58 * s, hip_y + 38 * s)

    if action == "bend_pickup":
        # കുനിഞ്ഞ് നിലത്ത് നിന്ന് നാണയം/വസ്തു എടുക്കുന്നു
        reach_y = int((shoulder_y + 245 + bend_factor * 265) * s)
        reach_x = int((front_shoulder[0] + 65 + bend_factor * 85) * s)
        front_elbow = ((front_shoulder[0] + reach_x) // 2 + 18 * s, (front_shoulder[1] + reach_y) // 2)
        front_hand = (reach_x, reach_y)
    elif action == "point_ground":
        # താഴെ നിലത്തേക്ക് വിരൽ ചൂണ്ടി കാണിക്കുന്നു
        front_elbow = (front_shoulder[0] + 75 * s, front_shoulder[1] + 95 * s)
        front_hand = (front_shoulder[0] + 155 * s, front_shoulder[1] + 185 * s)
    elif action == "show_item":
        # കയ്യിലുള്ള നാണയം/വസ്തു ഉയർത്തി കാണിക്കുന്നു
        bob = int(math.sin(global_frame * 0.25) * 8 * s)
        front_elbow = (front_shoulder[0] + 78 * s, front_shoulder[1] + 75 * s)
        front_hand = (front_shoulder[0] + 135 * s, front_shoulder[1] - 18 * s + bob)
    elif action == "give_item":
        # മറ്റേ കഥാപാത്രത്തിന് നേരെ കൈ നീട്ടി നൽകുന്നു
        ext = int(min(1.0, action_progress * 1.4) * 55 * s)
        front_elbow = (front_shoulder[0] + 95 * s, front_shoulder[1] + 45 * s)
        front_hand = (front_shoulder[0] + 175 * s + ext, front_shoulder[1] + 25 * s)
    elif action == "pocket_pull":
        # പോക്കറ്റിൽ നിന്ന് എടുത്ത് ഉയർത്തി കാണിക്കുന്നു
        t_pull = min(1.0, action_progress * 1.35)
        start_hx, start_hy = pocket_pos
        end_hx, end_hy = front_shoulder[0] + 135 * s, front_shoulder[1] - 15 * s
        hx = int(start_hx * (1 - t_pull) + end_hx * t_pull)
        hy = int(start_hy * (1 - t_pull) + end_hy * t_pull)
        front_elbow = (front_shoulder[0] + 85 * s, max(front_shoulder[1] + 55 * s, hy + 45 * s))
        front_hand = (hx, hy)
    elif action == "think":
        # താടിയിൽ കൈ വെച്ച് ആലോചിക്കുന്നു
        front_elbow = (front_shoulder[0] + 68 * s, front_shoulder[1] + 35 * s)
        front_hand = (head_cx + 35 * s, head_cy + 95 * s)
    elif action == "celebrate":
        front_elbow = (front_shoulder[0] + 75 * s, front_shoulder[1] - 45 * s)
        front_hand = (front_shoulder[0] + 95 * s, front_shoulder[1] - 145 * s)
    elif action == "talk_gesture" or is_speaking:
        # സംസാരിക്കുമ്പോൾ സ്വാഭാവികമായി കൈ അനക്കുന്നു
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
    px_1x = pocket_pos[0] // s
    py_1x = pocket_pos[1] // s

    if flip_x:
        final_sprite = final_sprite.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        hx_1x = 640 - hx_1x
        px_1x = 640 - px_1x

    return final_sprite, (hx_1x, hy_1x), (px_1x, py_1x)


def draw_optional_top_caption(
    frame: Image.Image,
    malayalam_text: str,
    font_body: ImageFont.FreeTypeFont,
) -> Image.Image:
    """SHOW_SUBTITLES=true ആണെങ്കിൽ മാത്രം മുകളിൽ ചെറിയ, കാഴ്ച മറയ്ക്കാത്ത സബ്‌ടൈറ്റിൽ കാണിക്കുന്നു"""
    overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    wrapped = textwrap.fill(malayalam_text.strip(), width=34)
    lines = wrapped.split("\n")[:2]
    y_cursor = 88
    for line in lines:
        d.text(
            (WIDTH // 2, y_cursor),
            line,
            font=font_body,
            fill=(255, 255, 255, 245),
            stroke_width=4,
            stroke_fill=(15, 23, 42, 235),
            anchor="ma",
        )
        y_cursor += 52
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


def render_cartoon_video(scenes: list, temp_dir: str, output_mp4: str):
    """Full-Body കഥാപാത്രങ്ങൾ, ആക്ഷനുകൾ, നാണയം/വസ്തുക്കൾ, ലിപ്-സിങ്ക് എന്നിവ ചേർത്ത് വീഡിയോ നിർമ്മിക്കുന്നു"""
    show_subtitles = os.getenv("SHOW_SUBTITLES", "false").strip().lower() in ("1", "true", "yes")
    font_body = load_malayalam_font(38) if show_subtitles else None

    master_voice_wav = os.path.join(temp_dir, "master_voice.wav")
    sr = 24000
    pause_samples = np.zeros(int(sr * 0.22), dtype=np.int16)
    all_pcm = []
    timeline = []

    for sc in scenes:
        wav_path = sc["wav_path"]
        with wave.open(wav_path, "rb") as w:
            frames = w.readframes(w.getnframes())
        pcm = np.frombuffer(frames, dtype=np.int16)
        envelope = extract_lip_sync_envelope(wav_path, fps=FPS)
        extra_frames = int(round(0.22 * FPS))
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

    try:
        for sc, envelope in timeline:
            setting = sc.get("setting", "village_road")
            if setting not in bg_cache:
                bg_cache[setting] = create_scene_background(setting)
            bg_full = bg_cache[setting]

            left_char = sc.get("left_character", "boy")
            right_char = sc.get("right_character", "friend")
            speaker = sc.get("speaker", left_char)
            emotion = sc.get("emotion", "neutral")
            action = sc.get("action", "talk_gesture")
            prop = sc.get("prop", "none")
            prop_state = sc.get("prop_state", "none")
            shot = sc.get("shot", "full_body")
            line_text = sc.get("text", "")

            n_frames = len(envelope)
            for f_idx in range(n_frames):
                progress = f_idx / float(max(1, n_frames - 1))
                ease = progress * progress * (3 - 2 * progress)

                # ക്യാമറ ഫ്രെയിമിംഗ് (Full-body vs Medium shot)
                base_zoom = 1.24 if shot == "medium" else 1.0
                zoom = base_zoom + 0.05 * ease
                crop_w = int(WIDTH / zoom)
                crop_h = int(HEIGHT / zoom)

                pan_shift = -30 if speaker == left_char else (30 if speaker == right_char else 0)
                cx_bg = (bg_full.width // 2) + int(pan_shift * ease)
                cy_bg = (bg_full.height // 2) - (130 if shot == "medium" else 0)
                x1 = max(0, min(bg_full.width - crop_w, cx_bg - crop_w // 2))
                y1 = max(0, min(bg_full.height - crop_h, cy_bg - crop_h // 2))

                frame = bg_full.crop((x1, y1, x1 + crop_w, y1 + crop_h)).resize(
                    (WIDTH, HEIGHT), resample=Image.Resampling.BILINEAR
                )

                # കഥാപാത്രങ്ങളുടെ സ്ഥാനവും വലുപ്പവും
                char_mult = 1.22 if shot == "medium" else 0.96
                ground_foot_y = 2050 if shot == "medium" else 1715

                blink = (global_frame % 95) in (0, 1, 2)
                mouth_val = envelope[f_idx]

                left_hand_screen = (360, 1180)
                right_hand_screen = (720, 1180)

                # ഇടതുവശത്തെ കഥാപാത്രം
                if left_char and left_char != "narrator":
                    l_speaking = speaker == left_char
                    l_emo = emotion if l_speaking else "neutral"
                    l_act = action if l_speaking else "idle"
                    l_sprite, l_hand, l_pocket = render_full_body_character(
                        role=left_char,
                        emotion=l_emo,
                        mouth_open=mouth_val if l_speaking else 0.0,
                        blink=blink,
                        is_speaking=l_speaking,
                        action=l_act,
                        action_progress=progress,
                        global_frame=global_frame,
                        flip_x=False,
                    )
                    scale = ROLE_THEMES.get(left_char, {}).get("scale", 1.0) * char_mult
                    sw, sh = int(l_sprite.width * scale), int(l_sprite.height * scale)
                    l_resized = l_sprite.resize((sw, sh), resample=Image.Resampling.LANCZOS)
                    paste_x = -20 if shot == "medium" else 10
                    paste_y = ground_foot_y - int(1210 * scale)
                    frame.paste(l_resized, (paste_x, paste_y), l_resized)
                    left_hand_screen = (paste_x + int(l_hand[0] * scale), paste_y + int(l_hand[1] * scale))

                # വലതുവശത്തെ കഥാപാത്രം
                if right_char and right_char != "narrator" and right_char != left_char:
                    r_speaking = speaker == right_char
                    r_emo = emotion if r_speaking else "neutral"
                    r_act = action if r_speaking else "idle"
                    r_sprite, r_hand, r_pocket = render_full_body_character(
                        role=right_char,
                        emotion=r_emo,
                        mouth_open=mouth_val if r_speaking else 0.0,
                        blink=((global_frame + 32) % 95) in (0, 1, 2),
                        is_speaking=r_speaking,
                        action=r_act,
                        action_progress=progress,
                        global_frame=global_frame,
                        flip_x=True,
                    )
                    scale = ROLE_THEMES.get(right_char, {}).get("scale", 1.0) * char_mult
                    sw, sh = int(r_sprite.width * scale), int(r_sprite.height * scale)
                    r_resized = r_sprite.resize((sw, sh), resample=Image.Resampling.LANCZOS)
                    paste_x = WIDTH - sw + (20 if shot == "medium" else -10)
                    paste_y = ground_foot_y - int(1210 * scale)
                    frame.paste(r_resized, (paste_x, paste_y), r_resized)
                    right_hand_screen = (paste_x + int(r_hand[0] * scale), paste_y + int(r_hand[1] * scale))

                # നാണയം / വസ്തുക്കൾ (Props) കൃത്യമായ സ്ഥാനത്ത് വരയ്ക്കുന്നു
                if prop and prop != "none":
                    prop_layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
                    pd = ImageDraw.Draw(prop_layer)
                    spk_hand = left_hand_screen if speaker == left_char else right_hand_screen
                    lst_hand = right_hand_screen if speaker == left_char else left_hand_screen
                    phase = global_frame / float(FPS)

                    if prop_state == "ground":
                        if action == "bend_pickup" and progress > 0.52:
                            # കുനിഞ്ഞ് എടുത്ത ശേഷം കയ്യിൽ ഇരിക്കുന്നു
                            draw_prop(pd, prop, spk_hand[0], spk_hand[1], scale=1.15, phase=phase)
                        else:
                            # റോഡിൽ/നിലത്ത് കിടക്കുന്നു
                            gx = WIDTH // 2
                            gy = ground_foot_y - 18
                            pd.ellipse([gx - 34, gy + 14, gx + 34, gy + 28], fill=(0, 0, 0, 90))
                            draw_prop(pd, prop, gx, gy, scale=1.1, phase=phase)
                    elif prop_state in ("speaker_hand", "pocket_to_hand"):
                        draw_prop(pd, prop, spk_hand[0], spk_hand[1], scale=1.2, phase=phase)
                    elif prop_state == "transfer":
                        t_x = int(spk_hand[0] * (1 - ease) + lst_hand[0] * ease)
                        t_y = int(spk_hand[1] * (1 - ease) + lst_hand[1] * ease) - int(math.sin(ease * math.pi) * 45)
                        draw_prop(pd, prop, t_x, t_y, scale=1.2, phase=phase)

                    frame = Image.alpha_composite(frame.convert("RGBA"), prop_layer).convert("RGB")

                # SHOW_SUBTITLES=true ആണെങ്കിൽ മാത്രം മുകളിൽ ചെറിയ സബ്‌ടൈറ്റിൽ
                if show_subtitles and font_body is not None:
                    frame = draw_optional_top_caption(frame, line_text, font_body)

                proc.stdin.write(frame.tobytes())
                global_frame += 1

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encoding failed with exit code {ret}")
    except Exception:
        proc.kill()
        raise
