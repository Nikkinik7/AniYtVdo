import io
import os
import re
import json
import time
import wave
import base64
import numpy as np
from google import genai
from google.genai import types

# Names checked against Google's published model list (Dec 2026). A name that no
# longer exists is skipped at runtime (404 -> next model), so the pipeline keeps working.
TTS_MODELS = [
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-pro-preview-tts",
    "gemini-2.5-flash-preview-tts",
]

TEXT_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

VOICE_CAST = {
    "narrator": "Zubenelgenubi",
    "boy": "Puck",
    "girl": "Leda",
    "teacher": "Kore",
    "mother": "Aoede",
    "father": "Charon",
    "grandpa": "Orus",
    "friend": "Fenrir",
    "man": "Charon",
}

def clean_tts_text(text: str) -> str:
    """Only the words a character says. Removes stage directions in [] () {} and collapses spaces."""
    t = str(text or "")
    t = re.sub(r"\[[^\]]*\]|\([^\)]*\)|\{[^\}]*\}", " ", t)
    # a leading instruction such as "Say the following in a calm tone: ..." is never spoken
    t = re.sub(r"^\s*(say|speak|read|narrate)\b[^:\n]{0,160}:\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+", " ", t).strip()
    return t

MAX_KEYS = 10
TRANSIENT_MARKERS = ("500", "502", "503", "504", "overloaded", "unavailable", "deadline", "timeout", "internal")
HARD_MARKERS = ("429", "quota", "resource_exhausted", "rate limit", "404", "not found", "not supported",
                "permission", "403")
DEAD_KEY_MARKERS = ("api key not valid", "api_key_invalid", "api key expired", "invalid api key")


class GeminiMultiRouter:
    def __init__(self):
        self.api_keys = self._load_api_keys()
        if not self.api_keys:
            raise RuntimeError("No GEMINI_API_KEY_1..10 / GEMINI_API_KEY found in environment variables.")
        self.exhausted = set()   # (key_idx, model) that hit quota or does not exist
        self.dead_keys = set()   # key_idx whose key is rejected outright
        self.stats = {"tts_used": set(), "text_used": set()}

    def _load_api_keys(self):
        keys = []
        for i in range(1, MAX_KEYS + 1):
            val = os.getenv(f"GEMINI_API_KEY_{i}", "").strip()
            if val and val not in keys:
                keys.append(val)
        fallback = os.getenv("GEMINI_API_KEY", "").strip()
        if fallback and fallback not in keys:
            keys.append(fallback)
        return keys

    def _make_client(self, api_key: str):
        return genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1beta"))

    @staticmethod
    def _has(msg_lower: str, markers) -> bool:
        return any(m in msg_lower for m in markers)

    def _call_model(self, key_idx, model_name, call, label):
        """
        One API call against one (key, model) pair.
        Returns (True, result) on success, or (False, error) when this pair should be abandoned.
        Transient errors are retried on the same pair first, so a single 503 does not
        disable a model for the rest of the run (the old behaviour).
        """
        last = None
        for attempt in range(3):
            try:
                return True, call()
            except Exception as e:
                last = e
                low = str(e).lower()
                if self._has(low, DEAD_KEY_MARKERS):
                    self.dead_keys.add(key_idx)
                    print(f"[{label}] Key #{key_idx} rejected; skipping this key.")
                    return False, e
                if self._has(low, HARD_MARKERS):
                    self.exhausted.add((key_idx, model_name))
                    print(f"[{label}] Key #{key_idx} / {model_name} unavailable: {str(e)[:160]}")
                    return False, e
                if self._has(low, TRANSIENT_MARKERS) and attempt < 2:
                    wait = 2 ** (attempt + 1)
                    print(f"[{label}] transient error on {model_name}, retrying in {wait}s")
                    time.sleep(wait)
                    continue
                print(f"[{label}] Failed Key #{key_idx} / {model_name}: {str(e)[:160]}")
                return False, e
        return False, last

    # ------------------------------------------------------------------ text
    @staticmethod
    def _extract_json(raw_text: str) -> dict:
        raw = (raw_text or "").strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end > start:
            raw = raw[start:end + 1]
        return json.loads(raw)

    def generate_json(self, prompt: str, system_instruction: str = "") -> dict:
        last_error = None
        for key_idx, api_key in enumerate(self.api_keys, start=1):
            if key_idx in self.dead_keys:
                continue
            client = self._make_client(api_key)
            for model_name in TEXT_MODELS:
                if (key_idx, model_name) in self.exhausted:
                    continue

                def call(model_name=model_name, client=client):
                    cfg = types.GenerateContentConfig(
                        system_instruction=system_instruction or None,
                        temperature=0.65,
                        response_mime_type="application/json",
                    )
                    resp = client.models.generate_content(model=model_name, contents=prompt, config=cfg)
                    return self._extract_json(resp.text or "")

                print(f"[Text Router] Trying Key #{key_idx} -> {model_name}")
                ok, result = self._call_model(key_idx, model_name, call, "Text Router")
                if ok:
                    self.stats["text_used"].add(f"Key#{key_idx}:{model_name}")
                    return result
                last_error = result
        raise RuntimeError(f"All Gemini API keys and text models exhausted. Last error: {last_error}")

    # ------------------------------------------------------------------ audio
    def _decode_audio_to_wav(self, raw_bytes: bytes, output_wav_path: str):
        if raw_bytes[:4] == b"RIFF":
            with wave.open(io.BytesIO(raw_bytes), "rb") as w_in:
                channels = w_in.getnchannels()
                framerate = w_in.getframerate()
                frames = w_in.readframes(w_in.getnframes())
            pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
            if channels > 1:
                pcm = pcm.reshape(-1, channels).mean(axis=1)
        else:
            framerate = 24000
            pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)

        if len(pcm) == 0:
            raise ValueError("Empty PCM audio received from TTS.")

        # Trim leading/trailing silence but keep a short pad so consonants are not clipped.
        abs_p = np.abs(pcm)
        thresh = max(120.0, float(np.max(abs_p)) * 0.025)
        non_silent = np.where(abs_p > thresh)[0]
        if len(non_silent) > 0:
            pad = int(framerate * 0.05)
            s_idx = max(0, int(non_silent[0]) - pad)
            e_idx = min(len(pcm), int(non_silent[-1]) + pad)
            pcm = pcm[s_idx:e_idx]

        pcm = pcm - np.mean(pcm)
        peak = np.max(np.abs(pcm))
        if peak > 0:
            pcm = pcm * ((32767.0 * 0.90) / peak)

        fade_len = min(int(framerate * 0.012), len(pcm) // 4)
        if fade_len > 1:
            pcm[:fade_len] *= np.linspace(0.0, 1.0, fade_len)
            pcm[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

        pcm_int16 = np.clip(pcm, -32768, 32767).astype(np.int16)
        with wave.open(output_wav_path, "wb") as w_out:
            w_out.setnchannels(1)
            w_out.setsampwidth(2)
            w_out.setframerate(framerate)
            w_out.writeframes(pcm_int16.tobytes())

    def synthesize_line(self, text: str, role: str, emotion: str, output_wav_path: str) -> float:
        text = (text or "").strip()
        if not text:
            raise ValueError("Empty scene text cannot be synthesized.")
        voice_name = VOICE_CAST.get(str(role).lower(), "Puck")
        # Send ONLY the spoken words. Any instruction in the prompt is read aloud by the TTS model
        # (that was the bug). Emotion and character colour are applied afterwards by prosody.py.
        prompt = clean_tts_text(text)
        if not prompt:
            raise ValueError("Nothing left to speak after removing stage directions.")
        last_error = None

        for key_idx, api_key in enumerate(self.api_keys, start=1):
            if key_idx in self.dead_keys:
                continue
            client = self._make_client(api_key)
            for model_name in TTS_MODELS:
                if (key_idx, model_name) in self.exhausted:
                    continue

                def call(model_name=model_name, client=client):
                    cfg = types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=types.SpeechConfig(
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                            )
                        ),
                    )
                    resp = client.models.generate_content(model=model_name, contents=prompt, config=cfg)
                    audio_bytes = None
                    for cand in getattr(resp, "candidates", None) or []:
                        content = getattr(cand, "content", None)
                        for part in getattr(content, "parts", None) or []:
                            inline = getattr(part, "inline_data", None)
                            if inline and getattr(inline, "data", None):
                                data = inline.data
                                audio_bytes = base64.b64decode(data) if isinstance(data, str) else data
                                break
                        if audio_bytes:
                            break
                    if not audio_bytes:
                        raise ValueError("No inline audio returned in response.")
                    self._decode_audio_to_wav(audio_bytes, output_wav_path)
                    with wave.open(output_wav_path, "rb") as w:
                        return w.getnframes() / float(w.getframerate())

                print(f"[TTS Router] Trying Key #{key_idx} -> {model_name} (Voice: {voice_name})")
                ok, result = self._call_model(key_idx, model_name, call, "TTS Router")
                if ok:
                    self.stats["tts_used"].add(f"Key#{key_idx}:{model_name}")
                    return result
                last_error = result

        raise RuntimeError(f"All Gemini API keys and TTS models exhausted! Last error: {last_error}")
