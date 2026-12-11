"""
Per-line voice prosody: gives each TTS line the emotion and the character's voice colour.

Gemini TTS already receives the emotion in its prompt, but the model does not always follow
it. This module adds a deterministic layer on top, so a sad line is audibly lower and slower,
and a surprised line is higher and quicker, even when the model does not change its delivery.

Method (ffmpeg, both steps keep the audio length consistent):
  pitch factor p = 2^(semitones/12), tempo factor s
  asetrate  -> pitch p, speed p
  aresample -> back to 24 kHz
  atempo    -> s / p   (restores timing; total pitch p, total speed s)
"""
import os
import subprocess

SR = 24000

# semitones: pitch shift; tempo: speaking speed (1.0 = unchanged)
EMOTION_PROSODY = {
    "happy":     {"semitones": 1.0,  "tempo": 1.04},
    "laughing":  {"semitones": 1.5,  "tempo": 1.08},
    "surprised": {"semitones": 2.0,  "tempo": 1.10},
    "sad":       {"semitones": -1.5, "tempo": 0.90},
    "angry":     {"semitones": -0.5, "tempo": 1.10},
    "scared":    {"semitones": 1.0,  "tempo": 1.14},
    "neutral":   {"semitones": 0.0,  "tempo": 1.0},
}

# fixed colour per character role (small, so every voice stays natural)
ROLE_PITCH = {
    "narrator": 0.0, "boy": 1.0, "girl": 1.5, "teacher": -0.5, "mother": 0.0,
    "father": -1.0, "grandpa": -2.0, "friend": 0.5, "man": -1.0,
}


def prosody_for(emotion: str, role: str) -> dict:
    e = EMOTION_PROSODY.get(str(emotion or "neutral").lower().strip(), EMOTION_PROSODY["neutral"])
    semitones = e["semitones"] + ROLE_PITCH.get(str(role or "").lower().strip(), 0.0)
    # keep the pitch shift small: large shifts sound robotic
    semitones = max(-3.0, min(3.0, semitones))
    tempo = max(0.85, min(1.2, e["tempo"]))
    return {"semitones": semitones, "tempo": tempo}


def build_filter(semitones: float, tempo: float, sr: int = SR) -> str:
    p = 2.0 ** (semitones / 12.0)
    x = tempo / p  # atempo factor that restores the requested speed
    # atempo accepts 0.5..2.0 per stage; our range is well inside it
    return f"asetrate={sr * p:.4f},aresample={sr},atempo={x:.5f}"


def apply_prosody(wav_path: str, emotion: str, role: str) -> dict:
    """Rewrites wav_path in place. Returns the settings used (no-op for neutral narrator)."""
    settings = prosody_for(emotion, role)
    if abs(settings["semitones"]) < 1e-6 and abs(settings["tempo"] - 1.0) < 1e-6:
        return settings
    tmp = wav_path + ".prosody.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", wav_path,
         "-filter:a", build_filter(settings["semitones"], settings["tempo"]),
         "-ar", str(SR), "-ac", "1", tmp],
        check=True,
    )
    os.replace(tmp, wav_path)
    return settings
