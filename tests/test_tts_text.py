"""
Guards the bug where the TTS model read its own style instruction aloud.
Run: python tests/test_tts_text.py   (no API key needed)
"""
import os
import sys
import types
import wave
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
os.environ.setdefault("GEMINI_API_KEY_1", "test-key")

import gemini_router as G  # noqa: E402
import main as pipe  # noqa: E402


class FakeModels:
    def __init__(self, sink):
        self.sink = sink

    def generate_content(self, model, contents, config=None):
        self.sink.append(contents)
        pcm = (b"\x00\x10" * 24000)  # one second of quiet audio, 24 kHz 16-bit
        part = types.SimpleNamespace(inline_data=types.SimpleNamespace(data=pcm))
        cand = types.SimpleNamespace(content=types.SimpleNamespace(parts=[part]))
        return types.SimpleNamespace(candidates=[cand])


class FakeClient:
    def __init__(self, sink):
        self.models = FakeModels(sink)


def test_only_the_spoken_words_are_sent():
    sent = []
    router = G.GeminiMultiRouter()
    router._make_client = lambda key: FakeClient(sent)
    out = os.path.join(tempfile.mkdtemp(), "line.wav")
    line = "അവൻ പരീക്ഷാഫലം അറിഞ്ഞ ദിവസം വീട്ടിലേക്ക് ഓടി വന്നു."
    router.synthesize_line(text=line, role="boy", emotion="sad", output_wav_path=out)
    assert sent, "no TTS call made"
    assert sent[0] == line, f"TTS received extra text: {sent[0]!r}"
    assert "Say the following" not in sent[0] and "tone" not in sent[0]
    with wave.open(out) as w:
        assert w.getnframes() > 0
    print("ok: TTS receives only the spoken line")


def test_stage_directions_never_spoken():
    sent = []
    router = G.GeminiMultiRouter()
    router._make_client = lambda key: FakeClient(sent)
    out = os.path.join(tempfile.mkdtemp(), "line.wav")
    router.synthesize_line(text="വേഗം വരൂ (whispers) [pause] മോനെ.", role="mother", emotion="happy",
                           output_wav_path=out)
    assert sent[0] == "വേഗം വരൂ മോനെ.", sent[0]
    print("ok: stage directions removed before TTS")


def test_description_text_is_caught():
    for bad in ["Say the following in a calm tone", "Close-up on the father, camera zooms in",
                "Scene 3: the boy runs", "", "The boy runs to school in the rain"]:
        assert pipe.looks_like_direction(bad), bad
    for good in ["അമ്മ പറഞ്ഞു: വേഗം വരൂ", "അവൻ ഓടി വന്നു. വീട്ടിൽ എത്തി."]:
        assert not pipe.looks_like_direction(good), good
    print("ok: production notes detected, narration accepted")


def test_direction_scene_dropped_when_not_rewritten():
    story = {"character_cast": {"char_1": {"name": "a", "entity_kind": "human"}},
             "scenes": [
                 {"text": "അവൻ ഓടി വന്നു.", "left_char_id": "char_1", "speaker_id": "char_1",
                  "framing": "solo_center", "action": "run", "bg_spec": {"setting_name": "village_road"}},
                 {"text": "Close-up on the boy, camera zooms in", "left_char_id": "char_1", "speaker_id": "char_1",
                  "framing": "solo_center", "action": "idle", "bg_spec": {"setting_name": "village_road"}},
             ]}

    class NoFixRouter:
        def generate_json(self, prompt, system_instruction=""):
            return {"scenes": {}}  # the model did not rewrite it

    msgs = []
    pipe.fix_storyboard(NoFixRouter(), story, msgs.append)
    texts = [sc["text"] for sc in story["scenes"]]
    assert all(not pipe.looks_like_direction(t) for t in texts), texts
    assert any("ഒഴിവാക്കി" in m for m in msgs), msgs
    print("ok: a production-note scene is never read out")


if __name__ == "__main__":
    test_only_the_spoken_words_are_sent()
    test_stage_directions_never_spoken()
    test_description_text_is_caught()
    test_direction_scene_dropped_when_not_rewritten()
    print("ALL TTS TEXT TESTS PASSED")
