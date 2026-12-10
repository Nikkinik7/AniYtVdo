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

# ഒരേ API കീയിൽ പരീക്ഷിക്കേണ്ട TTS മോഡലുകളുടെ ക്രമം
TTS_MODELS = [
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts",
    "gemini-2.5-pro-preview-tts",
]

# സ്ക്രിപ്റ്റും YouTube SEO-യും തയ്യാറാക്കാനുള്ള ടെക്സ്റ്റ് മോഡലുകളുടെ ക്രമം
TEXT_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

# വ്യത്യസ്ത കഥാപാത്രങ്ങൾക്കുള്ള സ്വാഭാവിക Gemini ശബ്ദങ്ങൾ
VOICE_CAST = {
    "narrator": "Zubenelgenubi",
    "boy": "Puck",
    "girl": "Leda",
    "teacher": "Kore",
    "mother": "Aoede",
    "father": "Charon",
    "grandpa": "Orus",
    "friend": "Fenrir",
}


class GeminiMultiRouter:
    def __init__(self):
        self.api_keys = self._load_api_keys()
        if not self.api_keys:
            raise RuntimeError("No GEMINI_API_KEY_1 / GEMINI_API_KEY found in environment variables.")
        self.exhausted_tts = set()
        self.exhausted_text = set()
        self.stats = {"tts_used": set(), "text_used": set()}

    def _load_api_keys(self):
        keys = []
        for i in range(1, 15):
            val = os.getenv(f"GEMINI_API_KEY_{i}", "").strip()
            if val and val not in keys:
                keys.append(val)
        fallback = os.getenv("GEMINI_API_KEY", "").strip()
        if fallback and fallback not in keys:
            keys.append(fallback)
        return keys

    def _make_client(self, api_key: str):
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1beta"),
        )

    def _is_quota_or_unavailable(self, err_msg: str) -> bool:
        low = err_msg.lower()
        markers = [
            "429",
            "quota",
            "resource_exhausted",
            "rate limit",
            "404",
            "not found",
            "not supported",
            "permission",
            "403",
            "503",
            "overloaded",
            "unavailable",
        ]
        return any(m in low for m in markers)

    def generate_json(self, prompt: str, system_instruction: str = "") -> dict:
        """Outer loop: API Keys | Inner loop: Text Models"""
        last_error = None
        for key_idx, api_key in enumerate(self.api_keys, start=1):
            client = self._make_client(api_key)
            for model_name in TEXT_MODELS:
                if (key_idx, model_name) in self.exhausted_text:
                    continue
                try:
                    print(f"[Text Router] Trying Key #{key_idx} -> {model_name}")
                    cfg = types.GenerateContentConfig(
                        system_instruction=system_instruction or None,
                        temperature=0.7,
                        response_mime_type="application/json",
                    )
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=cfg,
                    )
                    raw_text = (resp.text or "").strip()
                    raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.DOTALL)
                    data = json.loads(raw_text)
                    self.stats["text_used"].add(f"Key#{key_idx}:{model_name}")
                    return data
                except Exception as e:
                    last_error = e
                    msg = str(e)
                    print(f"[Text Router] Failed Key #{key_idx} / {model_name}: {msg[:180]}")
                    if self._is_quota_or_unavailable(msg):
                        self.exhausted_text.add((key_idx, model_name))
                    time.sleep(0.5)

        raise RuntimeError(f"All Gemini API keys and text models exhausted. Last error: {last_error}")

    def _decode_audio_to_wav(self, raw_bytes: bytes, output_wav_path: str):
        """WAV ഹെഡറുള്ളതോ Headerless PCM ആയോ വരുന്ന ഓഡിയോ ശബ്ദതടസ്സമില്ലാതെ WAV ആക്കുന്നു"""
        if raw_bytes[:4] == b"RIFF":
            with wave.open(io.BytesIO(raw_bytes), "rb") as w_in:
                channels = w_in.getnchannels()
                sampwidth = w_in.getsampwidth()
                framerate = w_in.getframerate()
                frames = w_in.readframes(w_in.getnframes())
            pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
            if channels > 1:
                pcm = pcm.reshape(-1, channels).mean(axis=1)
        else:
            framerate = 24000
            sampwidth = 2
            pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)

        if len(pcm) == 0:
            raise ValueError("Empty PCM audio received from TTS.")

        # DC offset നീക്കം ചെയ്ത് വോളിയം ക്രമീകരിക്കുന്നു
        pcm = pcm - np.mean(pcm)
        peak = np.max(np.abs(pcm))
        if peak > 0:
            target_peak = 32767.0 * 0.88
            pcm = pcm * (target_peak / peak)

        # തുടക്കത്തിലും അവസാനത്തിലും 15ms സ്മൂത്ത് ഫേഡ് (ക്ലിക്ക് ശബ്ദം ഒഴിവാക്കാൻ)
        fade_len = min(int(framerate * 0.015), len(pcm) // 4)
        if fade_len > 1:
            pcm[:fade_len] *= np.linspace(0.0, 1.0, fade_len)
            pcm[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

        pcm_int16 = np.clip(pcm, -32768, 32767).astype(np.int16)
        with wave.open(output_wav_path, "wb") as w_out:
            w_out.setnchannels(1)
            w_out.setsampwidth(sampwidth)
            w_out.setframerate(framerate)
            w_out.writeframes(pcm_int16.tobytes())

    def synthesize_line(
        self,
        text: str,
        role: str,
        emotion: str,
        output_wav_path: str,
    ) -> float:
        """
        Outer loop: API Keys (Key 1 -> Key 2 -> Key 3...)
        Inner loop: Every TTS model inside that key before switching key.
        Returns exact duration in seconds.
        """
        voice_name = VOICE_CAST.get(role.lower(), "Puck")
        style_desc = (
            f"Speak naturally in expressive Malayalam with a {emotion} tone, "
            f"clear pronunciation, and lively storytelling pacing."
        )
        last_error = None

        for key_idx, api_key in enumerate(self.api_keys, start=1):
            client = self._make_client(api_key)
            for model_name in TTS_MODELS:
                if (key_idx, model_name) in self.exhausted_tts:
                    continue
                try:
                    print(f"[TTS Router] Trying Key #{key_idx} -> {model_name} (Voice: {voice_name})")
                    speech_meta_cls = getattr(types, "SpeechMetadata", None)
                    if speech_meta_cls is not None and "3.8" in model_name:
                        contents = [
                            types.Part(
                                text=text,
                                speech_metadata=speech_meta_cls(style=style_desc),
                            )
                        ]
                    else:
                        contents = text

                    cfg = types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=types.SpeechConfig(
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                    voice_name=voice_name
                                )
                            )
                        ),
                    )
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=cfg,
                    )

                    audio_bytes = None
                    for cand in getattr(resp, "candidates", []) or []:
                        content = getattr(cand, "content", None)
                        for part in getattr(content, "parts", []) or []:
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
                    self.stats["tts_used"].add(f"Key#{key_idx}:{model_name}")

                    with wave.open(output_wav_path, "rb") as w:
                        duration = w.getnframes() / float(w.getframerate())
                    return duration

                except Exception as e:
                    last_error = e
                    msg = str(e)
                    print(f"[TTS Router] Failed Key #{key_idx} / {model_name}: {msg[:180]}")
                    if self._is_quota_or_unavailable(msg):
                        self.exhausted_tts.add((key_idx, model_name))
                    time.sleep(0.5)

        raise RuntimeError(
            f"All Gemini API keys and TTS models exhausted! Last error: {last_error}"
        )
