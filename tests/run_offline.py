"""
Runs the full pipeline offline:
  mock Gemini (fixture JSON + synthetic speech) -> length control -> real render (ffmpeg) -> stub upload.
Usage: python tests/run_offline.py explainer|dialogue
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)

import main as pipeline  # noqa: E402
from fixtures import MockRouter, petrol_pump_story, family_story  # noqa: E402

CASES = {
    "explainer": ("#explain petrol pump working", petrol_pump_story),
    "dialogue": ("#dialogue family story", family_story),
}


def stub_upload(video_path, title, description, tags, privacy_status="public"):
    print(f"[STUB UPLOAD] {video_path} title={title!r} privacy={privacy_status}")
    return "https://youtube.com/shorts/TEST_ID"


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "explainer"
    raw, fixture_fn = CASES[name]
    base = os.path.join(HERE, "out", name)
    out_dir = os.path.join(base, "output")
    temp_dir = os.path.join(base, "build_temp")
    os.makedirs(base, exist_ok=True)

    t0 = time.time()
    result = pipeline.run_pipeline(
        raw,
        router=MockRouter(fixture_fn()),
        out_dir=out_dir,
        temp_dir=temp_dir,
        upload=stub_upload,
        notify=lambda m: print("[TG]", m.replace("\n", " | ")[:200]),
        keep_files=True,
    )
    print("RESULT", result)
    print(f"WALL {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
