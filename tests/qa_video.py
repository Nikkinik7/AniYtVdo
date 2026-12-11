"""
Final-file checks (the reference's review loop, automated):
  python tests/qa_video.py out.mp4 [--min-lufs -16 --max-lufs -12]
Checks: duration (under the 3-minute Shorts limit; no minimum is forced), video/audio length match (A/V sync), loudness (LUFS) and true peak,
and blank frames at the start or end. Exit code 1 when a check fails.
"""
import json
import re
import subprocess
import sys


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format",
                          "-show_streams", path], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def loudness(path):
    r = subprocess.run(["ffmpeg", "-nostats", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True)
    lufs = re.findall(r"I:\s+(-?[\d.]+) LUFS", r.stderr)
    peaks = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", r.stderr)
    return (float(lufs[-1]) if lufs else None), (max(float(p) for p in peaks) if peaks else None)


def blank_edges(path):
    r = subprocess.run(["ffmpeg", "-nostats", "-i", path, "-vf", "blackdetect=d=0.5:pix_th=0.05",
                        "-an", "-f", "null", "-"], capture_output=True, text=True)
    return re.findall(r"black_start:(\d+\.?\d*)\s+black_end:(\d+\.?\d*)", r.stderr)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = sys.argv[1]
    lo = float(sys.argv[sys.argv.index("--min-lufs") + 1]) if "--min-lufs" in sys.argv else -16.0
    hi = float(sys.argv[sys.argv.index("--max-lufs") + 1]) if "--max-lufs" in sys.argv else -12.0
    info = probe(path)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    dur = float(info["format"]["duration"])
    vdur = float(v.get("duration", dur))
    adur = float(a.get("duration", dur)) if a else 0.0
    lufs, peak = loudness(path)
    blacks = blank_edges(path)
    checks = {
        "resolution 1080x1920": (v["width"], v["height"]) == (1080, 1920),
        f"duration {dur:.1f}s is within YouTube Shorts max 180s": 0 < dur <= 180,
        f"A/V sync: video {vdur:.2f}s vs audio {adur:.2f}s": abs(vdur - adur) <= 0.1,
        f"loudness {lufs} LUFS within [{lo}, {hi}]": lufs is not None and lo <= lufs <= hi,
        f"true peak {peak} dBFS <= -1.0": peak is not None and peak <= -1.0,
        f"no blank frames at start or end": not any(float(s) < 0.05 or float(e) > dur - 0.05 for s, e in blacks),
    }
    ok = True
    for name, passed in checks.items():
        print(("PASS " if passed else "FAIL ") + name)
        ok = ok and passed
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
