"""
Run once with your real Gemini key to hear every character voice in Malayalam.
  GEMINI_API_KEY_1=... python tests/voice_check.py
Writes tests/out/voices/<role>.wav so you can listen before a full video.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from gemini_router import GeminiMultiRouter, VOICE_CAST  # noqa: E402

SAMPLE = "ഹലോ, സുഖമാണോ? ഇന്ന് നമുക്ക് ഒരു പുതിയ കഥ തുടങ്ങാം."
out = os.path.join(os.path.dirname(__file__), "out", "voices")
os.makedirs(out, exist_ok=True)

router = GeminiMultiRouter()
for role in VOICE_CAST:
    path = os.path.join(out, f"{role}.wav")
    dur = router.synthesize_line(SAMPLE, role, "happy", path)
    print(f"{role:10s} voice={VOICE_CAST[role]:15s} {dur:.2f}s -> {path}")
print("models used:", sorted(router.stats["tts_used"]))
