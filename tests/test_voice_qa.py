"""
Run: python tests/test_voice_qa.py   (no API keys, no Whisper model needed)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)

import main as pipe  # noqa: E402
import voice_qa  # noqa: E402
from fixtures import MockRouter  # noqa: E402


class ScriptedTranscriber:
    """Returns the given transcripts in order, like a Whisper model that mishears twice then gets it right."""

    def __init__(self, heard_list):
        self.available = True
        self.reason = ""
        self._heard = list(heard_list)
        self.calls = 0

    def transcribe(self, wav_path, language="ml"):
        self.calls += 1
        text = self._heard.pop(0) if self._heard else self._last
        self._last = text
        return text, []


def test_similarity():
    exact = "പരീക്ഷാഫലം വന്ന ദിവസം അവൻ ഓടി വീട്ടിലേക്ക് വന്നു."
    assert voice_qa.similarity(exact, exact) == 1.0
    assert voice_qa.similarity(exact, exact.replace(".", "")) == 1.0  # punctuation ignored
    near = "പരീക്ഷാഫലം വന്ന ദിവസം അവൻ ഓടി വീട്ടിലേക്ക് വന്നു"  # trailing dot only
    assert voice_qa.similarity(exact, near) == 1.0
    dropped = "പരീക്ഷാഫലം വന്ന ദിവസം അവൻ ഓടി വീട്ടിലേക്ക്"  # last word(s) missing
    assert voice_qa.similarity(exact, dropped) < voice_qa.DEFAULT_THRESHOLD
    spelling = exact.replace("വീട്ടിലേക്ക്", "വീട്ടിലേക്")  # ASR variant, still the same word
    assert voice_qa.similarity(exact, spelling) >= voice_qa.DEFAULT_THRESHOLD
    wrong = "നാളെ മഴ പെയ്യും എന്ന് തോന്നുന്നു"
    assert voice_qa.similarity(exact, wrong) < 0.6
    assert voice_qa.similarity("", "") == 1.0 and voice_qa.similarity("abc", "") == 0.0
    print("ok similarity")


def test_skipped_when_no_transcriber():
    t = voice_qa.Transcriber.__new__(voice_qa.Transcriber)
    t.available, t.reason = False, "not installed (test)"
    r = voice_qa.check_line("nofile.wav", "abc", t)
    assert r["status"] == "skipped" and r["reason"]
    print("ok skipped path")


def _run_case(name, heard_list, expected, expect_status, expect_takes):
    import tempfile
    tmp = tempfile.mkdtemp(prefix="qa_")
    sc = {"text": expected, "emotion": "sad"}
    router = MockRouter({})
    tr = ScriptedTranscriber(heard_list)
    out = os.path.join(tmp, "line_00.wav")
    res = pipe.synthesize_checked(router, sc, "boy", out, tr)
    assert res["qa"]["status"] == expect_status, (name, res["qa"])
    assert res["attempts"] == expect_takes, (name, res["attempts"])
    assert os.path.exists(out) and res["duration"] > 0
    leftovers = [f for f in os.listdir(tmp) if ".take" in f]
    assert not leftovers, leftovers
    print(f"ok {name}: status={res['qa']['status']} takes={res['attempts']} score={res['qa']['score']}")


def test_retry_until_pass():
    line = "ഇന്ന് നമുക്ക് ഒരു പുതിയ കഥ തുടങ്ങാം"
    _run_case("pass first take", [line], line, "pass", 1)
    _run_case("fail twice then pass", ["ഒന്നും മനസ്സിലായില്ല", "വേറെ വാക്ക്", line], line, "pass", 3)


def test_keeps_best_when_never_passes():
    line = "ഇന്ന് നമുക്ക് ഒരു പുതിയ കഥ തുടങ്ങാം"
    bad1 = "നാളെ മഴ"
    bad2 = "ഇന്ന് നമുക്ക് ഒരു പുതിയ കഥ"  # last word dropped: closest take, still a fail
    bad3 = "തെറ്റായ വാക്കുകൾ"
    import tempfile
    tmp = tempfile.mkdtemp(prefix="qa_")
    out = os.path.join(tmp, "line_00.wav")
    tr = ScriptedTranscriber([bad1, bad2, bad3])
    res = pipe.synthesize_checked(MockRouter({}), {"text": line, "emotion": "neutral"}, "narrator", out, tr)
    assert res["qa"]["status"] == "fail" and res["attempts"] == 3
    assert res["qa"]["heard"] == bad2, res["qa"]["heard"]
    print(f"ok keeps best take (score {res['qa']['score']})")


if __name__ == "__main__":
    test_similarity()
    test_skipped_when_no_transcriber()
    test_retry_until_pass()
    test_keeps_best_when_never_passes()
    print("ALL VOICE QA TESTS PASSED")
