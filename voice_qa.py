"""
Dialogue QA: checks that each TTS line says what the script says.

Why: a TTS model can skip a word, add one, or read a name wrongly. The line still sounds
fine, so only a listen or a transcript catches it. This module transcribes each line with
faster-whisper (Whisper understands Malayalam, language code "ml"), compares the transcript
with the script, and gives back word timestamps that can drive lip sync and subtitles.

Use:
  - WHISPER_MODEL   model name or local folder (default "small"; "medium" is more accurate, slower)
  - VOICE_QA_THRESHOLD  minimum word match 0..1 (default 0.95)
  - a scene may carry "asr": "<exact transcription>" to override the expected text
    (names, English words, numbers Whisper writes differently)

If faster-whisper is not installed, QA reports "skipped" and the pipeline continues.
"""
import difflib
import os
import re
import unicodedata

DEFAULT_THRESHOLD = 0.95  # one missing word in a 14-word line (0.93) fails
DEFAULT_MODEL = "small"


def normalize(text: str) -> str:
    """Lowercase, remove punctuation and symbols, collapse spaces. Malayalam letters are kept."""
    out = []
    for ch in str(text or ""):
        cat = unicodedata.category(ch)
        if cat.startswith("P") or cat.startswith("S") or ch in "“”‘’":
            out.append(" ")
        else:
            out.append(ch.lower())
    return re.sub(r"\s+", " ", "".join(out)).strip()


def similarity(expected: str, heard: str) -> float:
    """
    Word-level match with a fuzzy tolerance for spelling variants (Malayalam vowel signs and
    chillu letters are often written differently by ASR). Score = min(recall, precision), so a
    dropped word, an extra word, or a wrong word all lower it. Spelling variants do not.
    """
    A = normalize(expected).split()
    B = normalize(heard).split()
    if not A and not B:
        return 1.0
    if not A or not B:
        return 0.0
    used, matched = set(), 0
    for a in A:
        best_j, best_r = None, 0.0
        for j, b in enumerate(B):
            if j in used:
                continue
            r = difflib.SequenceMatcher(None, a, b).ratio()
            if r > best_r:
                best_j, best_r = j, r
        if best_j is not None and best_r >= 0.75:
            used.add(best_j)
            matched += 1
    recall = matched / len(A)
    precision = matched / len(B)
    return min(recall, precision)


class Transcriber:
    """Lazy-loads faster-whisper once. Construction never fails; use .available to check."""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or os.getenv("WHISPER_MODEL", DEFAULT_MODEL)
        self._model = None
        self.available = False
        self.reason = ""
        try:
            import faster_whisper  # noqa: F401
            self.available = True
        except Exception as e:  # not installed
            self.reason = f"faster-whisper not installed ({e})"

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
        return self._model

    def transcribe(self, wav_path: str, language: str = "ml"):
        """Returns (text, words) where words = [{"start", "end", "word"}]."""
        model = self._load()
        segments, _info = model.transcribe(
            wav_path, language=language, word_timestamps=True, vad_filter=False, beam_size=5,
        )
        text_parts, words = [], []
        for seg in segments:
            text_parts.append(seg.text)
            for w in (seg.words or []):
                words.append({"start": round(float(w.start), 3), "end": round(float(w.end), 3),
                              "word": w.word.strip()})
        return " ".join(text_parts).strip(), words


def check_line(wav_path: str, expected: str, transcriber: Transcriber = None,
               threshold: float = None, language: str = "ml") -> dict:
    """
    Returns {"status": "pass"|"fail"|"skipped", "score", "heard", "words"}.
    """
    threshold = float(os.getenv("VOICE_QA_THRESHOLD", threshold or DEFAULT_THRESHOLD))
    if transcriber is None or not transcriber.available:
        return {"status": "skipped", "score": None, "heard": "", "words": [],
                "reason": getattr(transcriber, "reason", "no transcriber")}
    heard, words = transcriber.transcribe(wav_path, language=language)
    score = similarity(expected, heard)
    return {"status": "pass" if score >= threshold else "fail", "score": round(score, 3),
            "heard": heard, "words": words}
