"""
Mood-matched background music.

Each scene gets a mood (calm, happy, sad, tense, adventure, warm, curious, playful).
The music changes with the scene, with a short crossfade.

Two sources, chosen per mood:
  1. assets/music/<mood>.mp3|wav|ogg  - your own royalty-free track (used if present).
  2. Otherwise a procedural track: tempo, key, chords and instrument follow the mood.

Set MUSIC_DIR to use another folder. Use only music you have the right to use on YouTube.
"""
import os
import subprocess

import numpy as np

SR = 24000
FPS = 30
CROSSFADE_SEC = 0.9

MOODS = {
    "calm":      dict(bpm=66,  root=220.00, scale="pent",  prog=[0, 3, 4, 2], steps=1, pad=0.55, pluck=0.22, hat=0.0),
    "happy":     dict(bpm=116, root=261.63, scale="major", prog=[0, 4, 5, 3], steps=2, pad=0.30, pluck=0.30, hat=0.035),
    "sad":       dict(bpm=68,  root=220.00, scale="minor", prog=[0, 5, 3, 4], steps=1, pad=0.50, pluck=0.20, hat=0.0),
    "tense":     dict(bpm=96,  root=164.81, scale="minor", prog=[0, 0, 5, 4], steps=2, pad=0.40, pluck=0.12, hat=0.025),
    "adventure": dict(bpm=124, root=293.66, scale="major", prog=[0, 2, 4, 0], steps=2, pad=0.28, pluck=0.32, hat=0.04),
    "warm":      dict(bpm=84,  root=196.00, scale="major", prog=[0, 5, 3, 4], steps=1, pad=0.50, pluck=0.22, hat=0.0),
    "curious":   dict(bpm=102, root=174.61, scale="pent",  prog=[0, 1, 2, 4], steps=2, pad=0.30, pluck=0.28, hat=0.02),
    "playful":   dict(bpm=118, root=392.00, scale="pent",  prog=[0, 2, 3, 0], steps=2, pad=0.25, pluck=0.34, hat=0.03),
}
MOOD_NAMES = tuple(MOODS.keys())

# how loud each mood sits in the mix (energetic moods push forward, emotional ones stay close)
MOOD_LEVEL = {
    "calm": 0.55, "happy": 0.90, "sad": 0.60, "tense": 0.80,
    "adventure": 1.00, "warm": 0.65, "curious": 0.75, "playful": 0.92,
}
# how much the music drops under speech (the voice always stays on top)
DUCK_DEPTH = 0.60

_SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "pent":  [0, 2, 4, 7, 9],
}

# Fallback when the model gives no usable mood: infer from the scene's emotion.
_EMOTION_TO_MOOD = {
    "happy": "happy", "laughing": "playful", "surprised": "adventure", "sad": "sad",
    "angry": "tense", "scared": "tense", "neutral": "calm",
}


def normalize_mood(value, emotion: str = "neutral", default: str = "calm") -> str:
    v = str(value or "").strip().lower()
    if v in MOODS:
        return v
    return _EMOTION_TO_MOOD.get(str(emotion or "").lower().strip(), default)


def _scale_freq(cfg, degree: int) -> float:
    scale = _SCALES[cfg["scale"]]
    octave, idx = divmod(degree, len(scale))
    return cfg["root"] * 2.0 ** ((scale[idx] + 12 * octave) / 12.0)


def _add_pluck(out, start, freq, dur, amp, decay):
    i0 = int(start * SR)
    n = min(int(dur * SR), len(out) - i0)
    if n <= 0 or i0 >= len(out):
        return
    t = np.arange(n, dtype=np.float32) / SR
    env = np.minimum(1.0, t / 0.004)
    wave = (np.sin(2 * np.pi * freq * t) * np.exp(-decay * t)
            + 0.45 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-2.2 * decay * t)
            + 0.18 * np.sin(2 * np.pi * 3 * freq * t) * np.exp(-3.5 * decay * t))
    out[i0:i0 + n] += (wave * env * amp).astype(np.float32)


def _add_kick(out, start, amp):
    i0 = int(start * SR)
    n = min(int(0.22 * SR), len(out) - i0)
    if n <= 0:
        return
    t = np.arange(n, dtype=np.float32) / SR
    f = 48.0 + 70.0 * np.exp(-t * 28.0)  # pitch drop gives the thump
    phase = 2 * np.pi * np.cumsum(f) / SR
    out[i0:i0 + n] += (np.sin(phase) * np.exp(-t * 14.0) * amp).astype(np.float32)


def _add_tone(out, start, freq, dur, amp, kind="sine", decay=None):
    i0 = int(start * SR)
    n = int(dur * SR)
    if n <= 0 or i0 >= len(out):
        return
    n = min(n, len(out) - i0)
    t = np.arange(n, dtype=np.float32) / SR
    if kind == "triangle":
        wave = 2 / np.pi * np.arcsin(np.sin(2 * np.pi * freq * t))
    else:
        wave = np.sin(2 * np.pi * freq * t)
    if decay is None:
        env = np.minimum(1.0, t / 0.02) * np.exp(-2.5 * t / max(dur, 1e-3))
    else:
        env = np.minimum(1.0, t / 0.005) * np.exp(-decay * t)
    out[i0:i0 + n] += (wave * env * amp).astype(np.float32)


def _add_hat(out, start, amp):
    i0 = int(start * SR)
    n = int(0.04 * SR)
    if i0 + n > len(out) or n <= 0:
        return
    noise = np.random.default_rng(i0 % 9973).normal(0, 1, n).astype(np.float32)
    env = np.exp(-np.arange(n, dtype=np.float32) / (0.008 * SR))
    out[i0:i0 + n] += noise * env * amp


def _render_procedural(mood: str, n_samples: int) -> np.ndarray:
    cfg = MOODS[mood]
    out = np.zeros(n_samples, dtype=np.float32)
    total = n_samples / float(SR)
    beat = 60.0 / cfg["bpm"]
    chord_len = 2 * beat if cfg["bpm"] > 100 else 4 * beat
    step = beat / cfg["steps"] if cfg["steps"] > 1 else beat
    t, ci = 0.0, 0
    while t < total:
        base = cfg["prog"][ci % len(cfg["prog"])]
        tones = [_scale_freq(cfg, base + k) for k in (0, 2, 4)]
        # soft pad under the chord
        for f in tones:
            low = f / 2.0
            # bass pads: keep them but quieter, and add the octave above so they still
            # read on laptop and phone speakers (the reference's low-end rule)
            pad_amp = cfg["pad"] * (0.35 if low >= 130.8 else 0.30)
            _add_tone(out, t, low, chord_len + 0.6, pad_amp, kind="triangle", decay=0.9)
            if low < 130.8:
                _add_tone(out, t, low * 2, chord_len + 0.6, pad_amp * 0.8, kind="triangle", decay=0.9)
        # plucked arpeggio over the chord
        k = 0
        s = 0.0
        while s < chord_len - 1e-6 and t + s < total:
            f = tones[k % 3] * (2.0 if (k // 3) % 2 == 1 and cfg["bpm"] > 100 else 1.0)
            _add_pluck(out, t + s, f, 0.9, cfg["pluck"] * 0.7, decay=4.5)
            if cfg["hat"] > 0:
                _add_hat(out, t + s, cfg["hat"] * 2.2)
            if cfg["hat"] > 0 and k % cfg["steps"] == 0 and cfg["bpm"] >= 100:
                _add_kick(out, t + s, 0.16)
            s += step
            k += 1
        t += chord_len
        ci += 1
    return out


def _load_asset(path: str, n_samples: int):
    """Decode a licensed track with ffmpeg, loop it to length, and fade the ends."""
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
        capture_output=True, check=True,
    ).stdout
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if len(pcm) == 0:
        raise ValueError(f"empty music file: {path}")
    reps = int(np.ceil(n_samples / float(len(pcm))))
    looped = np.tile(pcm, reps)[:n_samples]
    fade = min(int(0.5 * SR), n_samples // 4)
    if fade > 1:
        looped[:fade] *= np.linspace(0, 1, fade)
        looped[-fade:] *= np.linspace(1, 0, fade)
    return looped


def find_asset(mood: str):
    folder = os.getenv("MUSIC_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "music"))
    for ext in (".mp3", ".wav", ".ogg", ".m4a"):
        p = os.path.join(folder, mood + ext)
        if os.path.exists(p):
            return p
    return None


def _smooth_mask(mask: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return mask
    cs = np.concatenate(([0.0], np.cumsum(mask, dtype=np.float64)))
    n = len(mask)
    idx = np.arange(n)
    lo = np.clip(idx - width // 2, 0, n)
    hi = np.clip(idx + width // 2 + 1, 0, n)
    return ((cs[hi] - cs[lo]) / np.maximum(1, hi - lo)).astype(np.float32)


def _duck_curve(voice, n):
    """0..1 per sample: 1 while the voice speaks, smoothed so the music moves gently."""
    if voice is None or len(voice) == 0:
        return np.zeros(n, dtype=np.float32)
    v = np.zeros(n, dtype=np.float32)
    m = min(n, len(voice))
    v[:m] = np.abs(voice[:m].astype(np.float32)) / 32768.0
    win = int(0.05 * SR)
    env = _smooth_mask(v, win)  # running average (np.convolve would be far too slow for 2 minutes)
    active = np.clip(env / 0.02, 0.0, 1.0)
    return _smooth_mask(active, int(0.30 * SR))


def render_bgm(scene_spans: list, total_sec: float, out_path: str, voice=None):
    """
    scene_spans: list of dicts {"start": sec, "dur": sec, "mood": str, "sfx": str}
    Writes a mono 24 kHz WAV: mood music + scene sound effects, crossfaded between moods.
    """
    n = int(total_sec * SR)
    if n <= 0:
        raise ValueError("cannot render music for zero length")
    moods_used = sorted({s["mood"] for s in scene_spans})
    mix = np.zeros(n, dtype=np.float32)
    width = int(CROSSFADE_SEC * SR)

    for mood in moods_used:
        asset = find_asset(mood)
        track = _load_asset(asset, n) if asset else _render_procedural(mood, n)
        mask = np.zeros(n, dtype=np.float32)
        for s in scene_spans:
            if s["mood"] != mood:
                continue
            i0 = max(0, int(s["start"] * SR))
            i1 = min(n, int((s["start"] + s["dur"]) * SR))
            mask[i0:i1] = 1.0
        gain = _smooth_mask(mask, width) * MOOD_LEVEL.get(mood, 0.7)
        mix += track[:n] * gain * 0.9

    # the score drops under speech and swells in the pauses (the reference's dynamic shape)
    speech = _duck_curve(voice, n)
    mix *= (1.0 - DUCK_DEPTH * speech)

    # scene sound effects at each scene start
    for s in scene_spans:
        sfx = str(s.get("sfx", "none")).lower().strip()
        i0 = int(s["start"] * SR)
        if sfx in ("bell", "alarm", "chime"):
            d = min(n - i0, int(0.8 * SR))
            if d > 0:
                st = np.arange(d, dtype=np.float32) / SR
                mix[i0:i0 + d] += ((np.sin(2 * np.pi * 880 * st) + 0.5 * np.sin(2 * np.pi * 1760 * st))
                                   * np.exp(-4.5 * st) * 0.09)
        elif sfx == "pop":
            d = min(n - i0, int(0.18 * SR))
            if d > 0:
                st = np.arange(d, dtype=np.float32) / SR
                mix[i0:i0 + d] += np.sin(2 * np.pi * (320 + 900 * st) * st) * np.exp(-18 * st) * 0.11
        elif sfx == "splash":
            d = min(n - i0, int(0.65 * SR))
            if d > 0:
                st = np.arange(d, dtype=np.float32) / SR
                noise = np.random.default_rng(7).normal(0, 1, d).astype(np.float32)
                mix[i0:i0 + d] += noise * np.exp(-5 * st) * 0.06

    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.8:
        mix = mix * (0.8 / peak)
    pcm16 = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
    import wave
    with wave.open(out_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm16.tobytes())
    return sorted(moods_used)
