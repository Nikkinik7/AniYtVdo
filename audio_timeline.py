"""
Frame-exact audio timeline shared by the story renderer (animator_2d) and the
explainer renderer (explainer_diagram).

Why this exists: the old code padded each scene's audio with 0.08 s of silence
but padded the video by a rounded number of frames, so audio and picture drifted
apart over a multi-scene video. Here every scene's audio is padded to a whole
number of video frames (24000 Hz / 30 fps = exactly 800 samples per frame), so
the audio, the lip-sync envelope and the BGM all share one clock.
"""
import math
import os
import subprocess
import wave

import numpy as np

from music import render_bgm

SR = 24000
FPS = 30
SAMPLES_PER_FRAME = SR // FPS  # 800 samples = exactly 1/30 s
assert SAMPLES_PER_FRAME * FPS == SR
SCENE_TAIL_FRAMES = 3  # ~0.1 s breathing room after each line


def read_wav_mono_int16(path: str, target_sr: int = SR) -> np.ndarray:
    with wave.open(path, "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit PCM, got {sw * 8}-bit")
    pcm = np.frombuffer(raw, dtype=np.int16)
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1).astype(np.int16)
    if sr != target_sr and len(pcm) > 0:
        x_old = np.arange(len(pcm)) / float(sr)
        n_new = int(round(len(pcm) * target_sr / float(sr)))
        x_new = np.arange(n_new) / float(target_sr)
        pcm = np.interp(x_new, x_old, pcm).astype(np.int16)
    return pcm


def pad_scene_audio(pcm: np.ndarray):
    content_frames = max(1, int(math.ceil(len(pcm) / SAMPLES_PER_FRAME)))
    n_frames = content_frames + SCENE_TAIL_FRAMES
    out = np.zeros(n_frames * SAMPLES_PER_FRAME, dtype=np.int16)
    out[: len(pcm)] = pcm
    return out, n_frames


def lip_envelope(padded: np.ndarray) -> list:
    """One mouth-openness value (0..1) per video frame."""
    frames = padded.astype(np.float32).reshape(-1, SAMPLES_PER_FRAME) / 32768.0
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    peak = float(rms.max()) if rms.size else 0.0
    if peak < 1e-5:
        return [0.0] * len(rms)
    norm = np.minimum(1.0, rms / peak * 1.35)
    prev_v = np.concatenate(([norm[0]], norm[:-1]))
    next_v = np.concatenate((norm[1:], [norm[-1]]))
    return (0.25 * prev_v + 0.5 * norm + 0.25 * next_v).tolist()


def write_wav(path: str, pcm: np.ndarray, sr: int = SR):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.asarray(pcm, dtype=np.int16).tobytes())


def build_timeline(scenes: list, temp_dir: str):
    """
    Returns (entries, master_voice_wav, bgm_wav, total_seconds).
    Each entry: {"scene": sc, "env": [mouth per frame], "n": frames, "start": frame index}
    """
    entries, chunks, cursor = [], [], 0
    for sc in scenes:
        pcm = read_wav_mono_int16(sc["wav_path"])
        padded, n = pad_scene_audio(pcm)
        entries.append({"scene": sc, "env": lip_envelope(padded), "n": n, "start": cursor})
        chunks.append(padded)
        cursor += n

    voice = np.concatenate(chunks) if chunks else np.zeros(SAMPLES_PER_FRAME, dtype=np.int16)
    master_voice = os.path.join(temp_dir, "master_voice.wav")
    write_wav(master_voice, voice)

    total_sec = cursor / float(FPS)
    bgm = os.path.join(temp_dir, "bgm.wav")
    spans = [
        {"start": e["start"] / float(FPS), "dur": e["n"] / float(FPS),
         "mood": e["scene"].get("mood", "calm"), "sfx": e["scene"].get("sfx", "none")}
        for e in entries
    ]
    render_bgm(spans, total_sec + 0.5, bgm, voice=voice)
    return entries, master_voice, bgm, total_sec


class FrameWriter:
    """Streams raw RGB frames into ffmpeg together with the voice and BGM tracks."""

    def __init__(self, output_mp4: str, voice_wav: str, bgm_wav: str, width: int = 1080, height: int = 1920):
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(FPS),
            "-i", "-",
            "-i", voice_wav,
            "-i", bgm_wav,
            "-filter_complex",
            # voice: gentle compression (TTS has high peaks), music ~13 dB under it, then a
            # loudness normalisation to -15 LUFS with a -3 dBTP ceiling (leaves room for AAC encoding overshoot)
            "[1:a]acompressor=threshold=0.25:ratio=2:attack=10:release=150:makeup=1[v];"
            "[2:a]volume=0.22[b];"
            "[v][b]amix=inputs=2:duration=first:dropout_transition=2,"
            "loudnorm=I=-15:TP=-3:LRA=11[aout]",
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart",
            "-shortest",
            output_mp4,
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.frames_written = 0

    def write(self, frame_rgb_bytes: bytes):
        self.proc.stdin.write(frame_rgb_bytes)
        self.frames_written += 1

    def close(self):
        try:
            self.proc.stdin.close()
        finally:
            ret = self.proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encoding failed with exit code {ret}")

    def abort(self):
        try:
            self.proc.kill()
        except Exception:
            pass
