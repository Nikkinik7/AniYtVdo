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
SUPERSAMPLE = 2  # 2x റെസല്യൂഷനിൽ വരച്ച് സ്മൂത്ത് ആക്കുന്നു (Anti-Aliasing)

FONT_PATHS = [
    "/usr/share/fonts/truetype/noto/NotoSansMalayalam-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMalayalam-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]

ROLE_LABELS_ML = {
    "narrator": "കഥാകാരൻ",
    "boy": "അപ്പു",
    "girl": "അമ്മു",
    "teacher": "ടീച്ചർ",
    "mother": "അമ്മ",
    "father": "അച്ഛൻ",
    "grandpa": "മുത്തച്ഛൻ",
    "friend": "ചങ്ങാതി",
}

ROLE_THEMES = {
    "boy": {
        "skin": (245, 198, 165),
        "hair": (28, 26, 33),
        "shirt": (52, 132, 240),
        "collar": (255, 255, 255),
        "badge": (37, 99, 235),
        "scale": 0.94,
    },
    "girl": {
        "skin": (248, 205, 174),
        "hair": (25, 22, 30),
        "shirt": (236, 72, 153),
        "collar": (255, 241, 242),
        "badge": (219, 39, 119),
        "scale": 0.92,
    },
    "teacher": {
        "skin": (236, 185, 150),
        "hair": (35, 30, 38),
        "shirt": (16, 145, 115),
        "collar": (251, 191, 36),
        "badge": (5, 150, 105),
        "scale": 1.06,
    },
    "mother": {
        "skin": (240, 190, 156),
        "hair": (30, 26, 34),
        "shirt": (168, 85, 247),
        "collar": (250, 204, 21),
        "badge": (147, 51, 234),
        "scale": 1.04,
    },
    "father": {
        "skin": (225, 172, 138),
        "hair": (34, 34, 42),
        "shirt": (234, 88, 12),
        "collar": (255, 237, 213),
        "badge": (194, 65, 12),
        "scale": 1.08,
    },
    "grandpa": {
        "skin": (222, 174, 142),
        "hair": (225, 228, 235),
        "shirt": (245, 245, 240),
        "collar": (217, 119, 6),
        "badge": (180, 83, 9),
        "scale": 1.03,
    },
    "friend": {
        "skin": (232, 182, 148),
        "hair": (32, 28, 36),
        "shirt": (234, 179, 8),
        "collar": (255, 255, 255),
        "badge": (202, 138, 4),
        "scale": 0.95,
    },
    "narrator": {
        "skin": (235, 188, 154),
        "hair": (30, 30, 38),
        "shirt": (79, 70, 229),
        "collar": (224, 231, 255),
        "badge": (67, 56, 202),
        "scale": 1.0,
    },
}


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
    """ഓരോ വീഡിയോ ഫ്രെയിമിനും അനുസരിച്ചുള്ള വായയുടെ ചലന അളവ് (0.0 - 1.0) കണ്ടെത്തുന്നു"""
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
    """മനോഹരമായ 2D കാർട്ടൂൺ പശ്ചാത്തലം നിർമ്മിക്കുന്നു (വലുപ്പം 1240x2160 ക്യാമറ പാനിങ്ങിനായി)"""
    bw, bh = 1240, 2160
    img = Image.new("RGB", (bw, bh), (135, 206, 235))
    draw = ImageDraw.Draw(img)

    palettes = {
        "classroom": ((248, 244, 228), (226, 216, 190), (168, 124, 82)),
        "home_living": ((254, 243, 226), (238, 214, 184), (156, 102, 68)),
        "village_road": ((110, 196, 248), (218, 242, 255), (96, 165, 82)),
        "bus_rain": ((82, 108, 138), (148, 172, 196), (62, 78, 98)),
        "night_sky": ((18, 24, 58), (48, 62, 118), (24, 44, 38)),
        "tea_shop": ((253, 230, 195), (235, 198, 152), (138, 90, 54)),
    }
    top_c, mid_c, ground_c = palettes.get(setting, palettes["village_road"])

    horizon_y = int(bh * 0.68)
    for y in range(horizon_y):
        t = y / float(horizon_y)
        r = int(top_c[0] * (1 - t) + mid_c[0] * t)
        g = int(top_c[1] * (1 - t) + mid_c[1] * t)
        b = int(top_c[2] * (1 - t) + mid_c[2] * t)
        draw.line([(0, y), (bw, y)], fill=(r, g, b))

    if setting == "classroom":
        draw.rounded_rectangle([140, 320, 1100, 920], radius=28, fill=(34, 76, 58), outline=(120, 74, 42), width=22)
        draw.line([220, 440, 680, 440], fill=(235, 245, 240, 180), width=6)
        draw.line([220, 520, 880, 520], fill=(235, 245, 240, 150), width=6)
        draw.line([220, 600, 540, 600], fill=(253, 224, 71), width=6)
    elif setting in ("home_living", "tea_shop"):
        draw.rounded_rectangle([160, 310, 560, 780], radius=20, fill=(186, 230, 253), outline=(120, 72, 40), width=18)
        draw.line([360, 310, 360, 780], fill=(120, 72, 40), width=14)
        draw.line([160, 545, 560, 545], fill=(120, 72, 40), width=14)
        draw.rounded_rectangle([720, 360, 1060, 660], radius=16, fill=(254, 249, 195), outline=(146, 64, 14), width=14)
    elif setting == "night_sky":
        draw.ellipse([820, 220, 1000, 400], fill=(254, 249, 195))
        draw.ellipse([785, 200, 955, 370], fill=top_c)
        rng = np.random.default_rng(42)
        for _ in range(45):
            sx = int(rng.integers(60, bw - 60))
            sy = int(rng.integers(80, horizon_y - 120))
            sr = int(rng.integers(3, 7))
            draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(255, 255, 230))
        draw.ellipse([-120, horizon_y - 260, 540, horizon_y + 120], fill=(18, 36, 32))
        draw.ellipse([700, horizon_y - 220, 1340, horizon_y + 120], fill=(15, 30, 28))
    else:
        for cx, cy, cw in [(220, 260, 240), (760, 340, 290), (500, 190, 200)]:
            draw.ellipse([cx, cy, cx + cw, cy + 95], fill=(255, 255, 255))
            draw.ellipse([cx + 40, cy - 35, cx + cw - 30, cy + 75], fill=(255, 255, 255))
        draw.ellipse([-180, horizon_y - 280, 680, horizon_y + 180], fill=(74, 148, 86))
        draw.ellipse([480, horizon_y - 320, 1420, horizon_y + 180], fill=(60, 132, 74))

    draw.rectangle([0, horizon_y, bw, bh], fill=ground_c)
    draw.line([(0, horizon_y), (bw, horizon_y)], fill=(45, 55, 48), width=6)

    if setting == "village_road":
        draw.polygon([(380, horizon_y), (860, horizon_y), (1160, bh), (80, bh)], fill=(95, 102, 112))
        for ry in range(horizon_y + 60, bh, 170):
            draw.rectangle([bw // 2 - 12, ry, bw // 2 + 12, ry + 80], fill=(250, 204, 21))

    img = img.filter(ImageFilter.GaussianBlur(radius=2.2))
    return img


def render_character_sprite(
    role: str,
    emotion: str,
    mouth_open: float,
    blink: bool,
    is_speaking: bool,
    flip_x: bool = False,
) -> Image.Image:
    """2x സൂപ്പർസാംപ്ലിംഗ് ഉപയോഗിച്ച് വൃത്തിയുള്ള 2D കാർട്ടൂൺ കഥാപാത്രത്തെ വരയ്ക്കുന്നു"""
    theme = ROLE_THEMES.get(role, ROLE_THEMES["boy"])
    w, h = 520 * SUPERSAMPLE, 780 * SUPERSAMPLE
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)

    s = SUPERSAMPLE
    outline = (28, 25, 34, 255)
    ow = 6 * s

    skin = theme["skin"] + (255,)
    skin_shadow = tuple(max(0, c - 26) for c in theme["skin"]) + (255,)
    hair = theme["hair"] + (255,)
    shirt = theme["shirt"] + (255,)
    shirt_shadow = tuple(max(0, c - 32) for c in theme["shirt"]) + (255,)
    collar = theme["collar"] + (255,)

    cx = w // 2

    # 1. നിലത്തുള്ള നിഴൽ
    d.ellipse([cx - 150 * s, 705 * s, cx + 150 * s, 755 * s], fill=(0, 0, 0, 55))

    # 2. മുടിയുടെ പിൻഭാഗം
    if role in ("girl", "teacher", "mother"):
        d.rounded_rectangle([cx - 138 * s, 165 * s, cx + 138 * s, 430 * s], radius=95 * s, fill=hair, outline=outline, width=ow)

    # 3. ശരീരവും വസ്ത്രവും
    d.pieslice([cx - 165 * s, 415 * s, cx + 165 * s, 820 * s], start=180, end=360, fill=shirt, outline=outline, width=ow)
    d.pieslice([cx - 10 * s, 422 * s, cx + 160 * s, 815 * s], start=270, end=360, fill=shirt_shadow)
    d.polygon(
        [(cx - 58 * s, 422 * s), (cx, 505 * s), (cx + 58 * s, 422 * s)],
        fill=collar,
        outline=outline,
    )

    # 4. കഴുത്ത്
    d.rounded_rectangle([cx - 34 * s, 365 * s, cx + 34 * s, 445 * s], radius=16 * s, fill=skin_shadow, outline=outline, width=ow)

    # 5. ചെവികൾ
    d.ellipse([cx - 142 * s, 235 * s, cx - 98 * s, 305 * s], fill=skin_shadow, outline=outline, width=ow)
    d.ellipse([cx + 98 * s, 235 * s, cx + 142 * s, 305 * s], fill=skin_shadow, outline=outline, width=ow)

    # 6. മുഖം
    d.rounded_rectangle([cx - 122 * s, 115 * s, cx + 122 * s, 392 * s], radius=112 * s, fill=skin, outline=outline, width=ow)
    cheek_color = (244, 114, 128, 85) if emotion in ("happy", "laughing", "surprised") else (235, 130, 130, 45)
    d.ellipse([cx - 95 * s, 275 * s, cx - 48 * s, 308 * s], fill=cheek_color)
    d.ellipse([cx + 48 * s, 275 * s, cx + 95 * s, 308 * s], fill=cheek_color)

    # 7. മുടി (Front Hair)
    d.pieslice([cx - 128 * s, 96 * s, cx + 128 * s, 265 * s], start=180, end=360, fill=hair, outline=outline, width=ow)
    d.polygon(
        [(cx - 115 * s, 180 * s), (cx - 45 * s, 145 * s), (cx + 15 * s, 188 * s), (cx + 75 * s, 142 * s), (cx + 115 * s, 180 * s)],
        fill=hair,
    )

    # 8. കണ്ണുകൾ
    eye_y = 236 * s
    for side in (-1, 1):
        ex = cx + side * 52 * s
        if blink:
            d.arc([ex - 26 * s, eye_y - 10 * s, ex + 26 * s, eye_y + 14 * s], start=10, end=170, fill=outline, width=6 * s)
        else:
            d.ellipse([ex - 26 * s, eye_y - 28 * s, ex + 26 * s, eye_y + 28 * s], fill=(255, 255, 255, 255), outline=outline, width=5 * s)
            px_offset = 5 * s if not flip_x else -5 * s
            d.ellipse([ex - 13 * s + px_offset, eye_y - 14 * s, ex + 13 * s + px_offset, eye_y + 14 * s], fill=(26, 24, 34, 255))
            d.ellipse([ex - 6 * s + px_offset, eye_y - 10 * s, ex + 2 * s + px_offset, eye_y - 2 * s], fill=(255, 255, 255, 255))

    # 9. പുരികങ്ങൾ
    brow_y = 192 * s
    for side in (-1, 1):
        bx1 = cx + side * 24 * s
        bx2 = cx + side * 78 * s
        if emotion == "angry":
            y1, y2 = brow_y + 10 * s, brow_y - 10 * s
        elif emotion in ("sad", "scared"):
            y1, y2 = brow_y - 8 * s, brow_y + 10 * s
        elif emotion in ("surprised", "happy", "laughing"):
            y1, y2 = brow_y - 10 * s, brow_y - 12 * s
        else:
            y1, y2 = brow_y, brow_y - 2 * s
        d.line([(bx1, y1), (bx2, y2)], fill=hair, width=8 * s)

    # 10. മൂക്ക്
    d.arc([cx - 10 * s, 252 * s, cx + 12 * s, 282 * s], start=290, end=110, fill=outline, width=4 * s)

    # 11. ചുണ്ടുകളും സംസാര ചലനവും
    my = 324 * s
    if is_speaking and mouth_open > 0.14:
        open_h = int((10 + mouth_open * 28) * s)
        open_w = int((22 + mouth_open * 16) * s)
        d.ellipse([cx - open_w, my - open_h // 2, cx + open_w, my + open_h], fill=(153, 27, 45, 255), outline=outline, width=5 * s)
        if mouth_open > 0.42:
            d.pieslice([cx - open_w + 6 * s, my, cx + open_w - 6 * s, my + open_h + 4 * s], start=180, end=360, fill=(244, 114, 132, 255))
    else:
        if emotion in ("happy", "laughing"):
            d.arc([cx - 32 * s, my - 14 * s, cx + 32 * s, my + 20 * s], start=15, end=165, fill=outline, width=6 * s)
        elif emotion in ("sad", "angry", "scared"):
            d.arc([cx - 28 * s, my + 4 * s, cx + 28 * s, my + 28 * s], start=195, end=345, fill=outline, width=6 * s)
        elif emotion == "surprised":
            d.ellipse([cx - 14 * s, my - 8 * s, cx + 14 * s, my + 18 * s], fill=(153, 27, 45, 255), outline=outline, width=5 * s)
        else:
            d.line([(cx - 24 * s, my + 4 * s), (cx + 24 * s, my + 4 * s)], fill=outline, width=6 * s)

    if role in ("father", "grandpa"):
        d.arc([cx - 38 * s, 294 * s, cx + 38 * s, 322 * s], start=190, end=350, fill=hair, width=9 * s)

    final_sprite = canvas.resize((520, 780), resample=Image.Resampling.LANCZOS)
    if flip_x:
        final_sprite = final_sprite.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return final_sprite


def draw_dialogue_card(
    frame: Image.Image,
    speaker_role: str,
    malayalam_text: str,
    font_name: ImageFont.FreeTypeFont,
    font_body: ImageFont.FreeTypeFont,
):
    """വൃത്തിയുള്ള മലയാളം സംഭാഷണ കാർഡും കഥാപാത്രത്തിന്റെ പേരും വരയ്ക്കുന്നു"""
    overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    theme = ROLE_THEMES.get(speaker_role, ROLE_THEMES["narrator"])
    badge_color = theme["badge"] + (245,)
    label = ROLE_LABELS_ML.get(speaker_role, "കഥാപാത്രം")

    box_x1, box_y1 = 64, 1430
    box_x2, box_y2 = WIDTH - 64, 1810

    d.rounded_rectangle([box_x1 + 6, box_y1 + 10, box_x2 + 6, box_y2 + 10], radius=36, fill=(15, 23, 42, 110))
    d.rounded_rectangle([box_x1, box_y1, box_x2, box_y2], radius=36, fill=(255, 255, 255, 242), outline=(30, 41, 59, 255), width=5)

    d.rounded_rectangle([box_x1 + 36, box_y1 - 30, box_x1 + 330, box_y1 + 34], radius=24, fill=badge_color, outline=(255, 255, 255, 255), width=4)
    d.text((box_x1 + 183, box_y1 + 2), label, font=font_name, fill=(255, 255, 255, 255), anchor="mm")

    wrapped = textwrap.fill(malayalam_text.strip(), width=28)
    lines = wrapped.split("\n")[:4]
    y_cursor = box_y1 + 78
    for line in lines:
        d.text((WIDTH // 2, y_cursor), line, font=font_body, fill=(15, 23, 42, 255), anchor="ma")
        y_cursor += 72

    combined = Image.alpha_composite(frame.convert("RGBA"), overlay)
    return combined.convert("RGB")


def generate_soft_bgm(total_seconds: float, bgm_wav_path: str):
    """കോപ്പിറൈറ്റ് പ്രശ്നങ്ങളില്ലാത്ത മൃദുവായ പശ്ചാത്തല സംഗീതം നിർമ്മിക്കുന്നു"""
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
    """എല്ലാ സീനുകളും ഓഡിയോയും സിങ്ക് ചെയ്ത് 1080x1920 30fps MP4 വീഡിയോ നിർമ്മിക്കുന്നു"""
    font_name = load_malayalam_font(36)
    font_body = load_malayalam_font(48)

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
            right_char = sc.get("right_character", "girl")
            speaker = sc.get("speaker", left_char)
            emotion = sc.get("emotion", "neutral")
            line_text = sc.get("text", "")

            n_frames = len(envelope)
            for f_idx in range(n_frames):
                progress = f_idx / float(max(1, n_frames - 1))
                ease = progress * progress * (3 - 2 * progress)
                zoom = 1.0 + 0.06 * ease
                crop_w = int(WIDTH / zoom)
                crop_h = int(HEIGHT / zoom)

                pan_shift = -35 if speaker == left_char else (35 if speaker == right_char else 0)
                cx_bg = (bg_full.width // 2) + int(pan_shift * ease)
                cy_bg = bg_full.height // 2
                x1 = max(0, min(bg_full.width - crop_w, cx_bg - crop_w // 2))
                y1 = max(0, min(bg_full.height - crop_h, cy_bg - crop_h // 2))

                frame = bg_full.crop((x1, y1, x1 + crop_w, y1 + crop_h)).resize(
                    (WIDTH, HEIGHT), resample=Image.Resampling.BILINEAR
                )

                blink = (global_frame % 95) in (0, 1, 2)
                mouth_val = envelope[f_idx]

                if left_char and left_char != "narrator":
                    l_speaking = speaker == left_char
                    l_emo = emotion if l_speaking else "neutral"
                    l_sprite = render_character_sprite(
                        role=left_char,
                        emotion=l_emo,
                        mouth_open=mouth_val if l_speaking else 0.0,
                        blink=blink,
                        is_speaking=l_speaking,
                        flip_x=False,
                    )
                    scale = ROLE_THEMES.get(left_char, {}).get("scale", 1.0)
                    bounce = int(abs(math.sin(global_frame * 0.45)) * 10 * mouth_val) if l_speaking else int(math.sin(global_frame * 0.08) * 3)
                    sw, sh = int(l_sprite.width * scale), int(l_sprite.height * scale)
                    l_resized = l_sprite.resize((sw, sh), resample=Image.Resampling.LANCZOS)
                    frame.paste(l_resized, (45, 725 - (sh - 780) - bounce), l_resized)

                if right_char and right_char != "narrator" and right_char != left_char:
                    r_speaking = speaker == right_char
                    r_emo = emotion if r_speaking else "neutral"
                    r_sprite = render_character_sprite(
                        role=right_char,
                        emotion=r_emo,
                        mouth_open=mouth_val if r_speaking else 0.0,
                        blink=((global_frame + 32) % 95) in (0, 1, 2),
                        is_speaking=r_speaking,
                        flip_x=True,
                    )
                    scale = ROLE_THEMES.get(right_char, {}).get("scale", 1.0)
                    bounce = int(abs(math.sin(global_frame * 0.45)) * 10 * mouth_val) if r_speaking else int(math.cos(global_frame * 0.08) * 3)
                    sw, sh = int(r_sprite.width * scale), int(r_sprite.height * scale)
                    r_resized = r_sprite.resize((sw, sh), resample=Image.Resampling.LANCZOS)
                    frame.paste(r_resized, (WIDTH - sw - 45, 725 - (sh - 780) - bounce), r_resized)

                frame = draw_dialogue_card(frame, speaker, line_text, font_name, font_body)

                proc.stdin.write(frame.tobytes())
                global_frame += 1

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encoding failed with exit code {ret}")
    except Exception:
        proc.kill()
        raise
