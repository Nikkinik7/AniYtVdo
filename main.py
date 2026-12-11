import math
import os
import re
import sys
import json
import shutil
import requests

from gemini_router import GeminiMultiRouter
from animator_2d import render_cartoon_video
from explainer_diagram import render_explainer_video, sanitize_elements, DEFAULT_CAM
from audio_timeline import FPS
from music import normalize_mood
from youtube_uploader import upload_to_youtube

# Length is decided by the script, never forced. These values only drive informational messages.
SHORTS_SOFT_MIN_SEC = 30.0     # below this the video is very short (still rendered)
YOUTUBE_SHORTS_MAX_SEC = 180.0  # YouTube Shorts accepts vertical videos up to 3 minutes

STORY_MODES = ("NARRATION", "DIALOGUE")
ALL_MODES = ("NARRATION", "DIALOGUE", "EXPLAINER")

MODE_PATTERNS = {
    "NARRATION": r"^(?:[/#](?:narration|story|narrate)|narration\s*:|story\s*:)\s*",
    "DIALOGUE": r"^(?:[/#](?:dialogue|dialog|chat|conversation)|dialogue\s*:|dialog\s*:)\s*",
    "EXPLAINER": r"^(?:[/#](?:explain|explainer|fact|facts|how|learn)|explain\s*:|explainer\s*:|fact\s*:|how\s*:)\s*",
}


def send_telegram(text: str):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text[:4000], "disable_web_page_preview": False},
            timeout=20,
        )
    except Exception as e:
        print(f"[Telegram Warning] {e}")


def parse_mode_command(raw_text: str) -> tuple:
    """
    Returns (MODE, cleaned_text). MODE is NARRATION, DIALOGUE, EXPLAINER or AUTO.
    Examples:
      "#narration <story>"    -> NARRATION
      "#dialogue <script>"    -> DIALOGUE
      "#explain petrol pump working" -> EXPLAINER (topic)
      anything else           -> AUTO (the model picks the best mode)
    """
    text = raw_text.strip()
    for mode in ("NARRATION", "DIALOGUE", "EXPLAINER"):
        pat = MODE_PATTERNS[mode]
        if re.match(pat, text, flags=re.IGNORECASE):
            cleaned = re.sub(pat, "", text, count=1, flags=re.IGNORECASE).strip()
            return mode, cleaned
    return "AUTO", text


# ---------------------------------------------------------------- story-mode integrity checks
def validate_general_scene_integrity(story_data: dict) -> dict:
    """
    Works for any topic:
    1. no duplicate characters in one scene,
    2. no happy/waving action in a sad, ill or angry scene,
    3. no unneeded props.
    """
    cast = story_data.setdefault("character_cast", {})
    for sc in story_data.get("scenes", []):
        if not isinstance(sc, dict):
            continue
        left_id = str(sc.get("left_char_id", "char_1")).strip()
        right_id = str(sc.get("right_char_id", "none")).strip()
        third_id = str(sc.get("third_char_id", "none")).strip()

        if right_id == left_id:
            sc["right_char_id"] = right_id = "none"
        if third_id in (left_id, right_id):
            sc["third_char_id"] = third_id = "none"

        distinct = [c for c in (left_id, right_id, third_id) if c and c != "none" and c in cast]
        if len(distinct) <= 1 and sc.get("framing") in ("two_shot", "group_walk"):
            sc["framing"] = "solo_center"

        emo = str(sc.get("emotion", "neutral")).lower().strip()
        act = str(sc.get("action", "talk_gesture")).lower().strip()
        txt = str(sc.get("text", ""))

        if emo in ("sad", "scared", "angry") or any(w in txt for w in ("രോഗ", "പനി", "അവശ", "കരഞ്ഞ", "മാപ്പ്", "വിഷമ")):
            if act in ("wave_hi", "celebrate"):
                sc["action"] = "sick_bed" if any(w in txt for w in ("രോഗ", "പനി", "അവശ")) else "crying"
            if emo in ("happy", "laughing"):
                sc["emotion"] = "sad"
        elif act in ("wave_hi", "pat_head", "namaste", "celebrate") and emo == "neutral":
            sc["emotion"] = "happy"

        ins = sc.get("insert_spec")
        if sc.get("framing") == "closeup_insert" and isinstance(ins, dict):
            if any(w in txt for w in ("കോൾ", "വിളി", "ഫോൺ")):
                if str(ins.get("insert_type", "")).lower() == "alarm_phone":
                    ins["insert_type"] = "incoming_call"
                    if not ins.get("sub_text"):
                        ins["sub_text"] = "ഫോൺ കോൾ വരുന്നു"

        pspec = sc.get("prop_spec")
        if not isinstance(pspec, dict) or str(pspec.get("name", "none")).lower() in ("", "none", "null"):
            sc["prop_spec"] = {"name": "none", "shapes": []}
            sc["prop_state"] = "none"
    return story_data


def sanitize_story(story_data: dict, mode: str) -> dict:
    scenes = []
    for sc in story_data.get("scenes", []) or []:
        if not isinstance(sc, dict):
            continue
        text = str(sc.get("text", "")).strip()
        if not text:
            continue  # empty text would break TTS, so drop the scene
        sc["text"] = text
        sc.setdefault("emotion", "neutral")
        sc.setdefault("sfx", "none")
        emo = str(sc.get("emotion", "neutral")).lower().strip()
        # explainer scenes default to "curious" music unless the model chose a mood
        mood_src = sc.get("mood") or ("curious" if (mode == "EXPLAINER" and emo in ("", "neutral")) else emo)
        sc["mood"] = normalize_mood(mood_src, emo, "calm")
        if mode == "EXPLAINER":
            cam = sc.get("camera") if isinstance(sc.get("camera"), dict) else dict(DEFAULT_CAM)
            sc["camera"] = cam
            sc["elements"] = sanitize_elements(sc.get("elements", []))
            sc["framing"] = "diagram"
        scenes.append(sc)
    story_data["scenes"] = scenes[:40]
    if mode in STORY_MODES:
        validate_general_scene_integrity(story_data)
    return story_data


# ---------------------------------------------------------------- length
def estimate_video_seconds(scenes: list) -> float:
    total = 0.0
    for sc in scenes:
        frames = max(1, int(math.ceil(sc["duration"] * FPS - 1e-6))) + 3  # matches audio_timeline
        total += frames / float(FPS)
    return total


def report_length(scenes: list, notify) -> float:
    """Length follows the script. We only tell the user when it is unusual."""
    est = estimate_video_seconds(scenes)
    if est < SHORTS_SOFT_MIN_SEC:
        notify(f"ℹ️ വീഡിയോ {est:.0f} സെക്കൻഡ് ആണ് (സാധാരണ ഷോർട്ട്സ് 30 സെക്കൻഡ് മുതൽ). തുടരുന്നു.")
    elif est > YOUTUBE_SHORTS_MAX_SEC:
        notify(f"⚠️ വീഡിയോ {est:.0f} സെക്കൻഡ് ആണ്. 3 മിനിറ്റിൽ കൂടുതലായതിനാൽ Shorts ആയി കാണിക്കില്ല; "
               "സാധാരണ വീഡിയോ ആയി അപ്‌ലോഡ് ചെയ്യും.")
    return est


# ---------------------------------------------------------------- prompts
SCRIPT_SYSTEM_PROMPT = """
You are a Malayalam YouTube Shorts writer and 2D animation director. You produce one JSON object for an
animated vertical video (1080x1920). The viewer must understand the video in the first 3 seconds.

GENERAL RULES (all modes)
- Output STRICT JSON only, no markdown, no commentary.
- Never open with a spoken title or heading. Start straight into the first action or the question.
- LENGTH FOLLOWS THE SCRIPT. Do not pad and do not cut to hit a number. A story with little content stays
  short (30 seconds is fine). A rich story or a detailed explanation can run up to about 120 seconds. Use about
  one scene per 6 to 10 seconds of narration. Report your estimate in "estimated_seconds".
- Scene texts are spoken Malayalam. Keep Malayalam sentences short and natural.
- text_hook: at most 8 words, no emojis. verbal_hook: under 12 words.
- End with a clear subscribe/comment call in the final scene. No emojis in end_screen_text.

MODE CHOICE
- requested_mode is NARRATION, DIALOGUE, EXPLAINER, or AUTO.
- NARRATION: a story told by a narrator, with characters on screen (about 8 to 18 Malayalam words per scene).
- DIALOGUE: characters talk to each other. Each scene has a speaker_id (about 8 to 18 Malayalam words per scene).
- EXPLAINER: a fact or a how-it-works explanation of any topic (for example "how a petrol pump works").
  The visuals are a labelled animated diagram, not characters. About 12 to 20 Malayalam words per scene.
  Teach in order: what it is, the parts, what moves, how the parts connect, a clear result, a safety or fun
  fact, then a recap and the call to subscribe. Each scene must show exactly what its narration says.
- AUTO: pick NARRATION for stories with feelings, DIALOGUE for conversations, EXPLAINER for facts and processes.

BACKGROUND MUSIC (every scene)
- Each scene has "mood", one of: calm, happy, sad, tense, adventure, warm, curious, playful.
  Choose the mood of the moment: sad or emotional scenes sad/warm, a fight tense, a joke playful,
  a fact or process curious, a journey adventure, a family moment warm, a normal scene calm.

STORY MODES (NARRATION and DIALOGUE): this is the schema
- character_cast: each id has name, entity_kind (human | robot | animal), gender, age_group (child | adult | elderly),
  voice_role (boy, girl, teacher, mother, father, grandpa, friend, man), skin_rgb, hair_rgb, hair_style,
  shirt_rgb, bottom_type, bottom_rgb, scale.
- Each scene: framing (solo_center | two_shot | bench_group | group_walk | closeup_insert | split_3), left_char_id,
  right_char_id, third_char_id, speaker_id, emotion (happy | laughing | surprised | sad | angry | scared | neutral),
  shot (full_body | medium | close), action, sfx (none | bell | pop | splash), prop_state, prop_spec, bg_spec, text.
- Use shot "close" for emotional beats (tears, shock, a whispered secret). Use "medium" for talking, "full_body" for walks.
- action choices: idle, wave_hi, pat_head, namaste, crying, sick_bed, walk, run, sit_bench, write_board,
  raise_hand, whisper_cover, eat_food, wake_up_bed, bathe_pond, apply_tilak, cook_stir, taste_spicy, bend_pickup,
  point_ground, show_item, hold_item, give_item, pocket_pull, head_in_hands, think, celebrate, talk_gesture.
- Sad, scared or ill scenes must not use wave_hi or celebrate. Use crying, sick_bed or head_in_hands.
- bg_spec.setting_name must match the location exactly. Preset names: office, house_verandah, bedroom_home,
  bedroom_dawn, classroom, school_ground, dawn_path, temple_pond, kerala_temple, tea_shop, village_road, kitchen,
  fish_market, hospital, beach, forest, bus_rain, night_sky. Change it whenever the place changes.
  classroom may take bg_spec.board_text (a short Malayalam word for the chalkboard, optional).
- closeup_insert needs insert_spec: insert_type (incoming_call | alarm_phone | notebook_write | chat_screen),
  main_text, sub_text, and for chat_screen: header and incoming_text.

EXPLAINER MODE: this is the schema
- Coordinate system: x runs 0 (left) to 100 (right). y runs 0 (top) to 100 (bottom). The screen is tall.
  The narration caption covers the bottom of the screen, so keep every important part above y 72 in the
  wide shot (camera zoom 0.85 to 1.0 to show everything). With a zoom, the camera centre appears in the
  middle of the free area. Labels: short Malayalam words, size 2.6 to 3.6.
- Each scene has: text (narration), emotion, camera {x, y, zoom} (zoom 0.8..2.2; use zoom > 1.4 for a detail zoom),
  and elements (up to 14 per scene, drawn in order, later items cover earlier ones).
- Element types and their fields:
  box:       x, y, w, h, radius, fill, outline, label, label_size (2..6), label_pos (center | top | below), t
  circle:    x, y, r (width fraction), fill, outline, label, t
  pipe:      points [[x,y],...], width (about 0.8..1.6), color, flow {color, count, speed}, t   (flow shows motion)
  arrow:     points [[x,y],...], color, width, t   (an arrowhead is drawn at the end)
  text:      x, y, text, size (2..8), color, align (center | left), w, bg (optional pill colour), t
  callout:   x, y (point on the object), to_x, to_y (where the label box sits), text, size, w, t
  highlight: x, y, r, color, t   (a pulsing ring to draw attention)
  tank:      x, y, w, h, level_from (0..1), level_to (0..1), liquid, container, label, t   (the liquid level moves)
  spinner:   x, y, r, teeth, speed (turns per second, can be negative), color, label, t   (a rotating part)
  display:   x, y, w, h, text (for example "20.00"), color, label, t
  car:       x, y, w, color, label, t   (a simple vehicle, x,y = top-left)
  polygon:   points, fill, outline, t
- t (0..1) is when the element appears inside its scene. Spread t across the narration so each element appears
  just as its sentence is spoken. Use t 0.0 for things shown from the start.
- Show the process in order. Use a pipe with flow for anything that moves. Use a tank level change for filling.
  Use a spinner for pumps and motors. Use highlight and callout to name a part at the moment it is explained.
- Labels inside the diagram are short Malayalam words (1 to 3 words). Put English in brackets only if it helps.
- Only use the element types listed. Do not invent others.

Return STRICT JSON with this shape for every mode:
{
  "story_mode": "NARRATION | DIALOGUE | EXPLAINER",
  "hook_audit": {"hook_type_used": "...", "verbal_hook": "...", "text_hook": "...", "visual_hook": "...", "modification_note": "..."},
  "yt_title": "Malayalam + English SEO title with #shorts (max 90 chars)",
  "yt_description": "Malayalam summary, a comment question, and hashtags (#MalayalamShorts #Malayalam #Shorts)",
  "yt_tags": ["malayalam shorts", "..."],
  "end_screen_text": "Short Malayalam closing question (max 50 chars, no emojis)",
  "estimated_seconds": 0,
  "character_cast": {},
  "scenes": []
}
For EXPLAINER, character_cast may be {}.
"""


def build_user_prompt(requested_mode: str, cleaned_script: str) -> str:
    return (
        f"requested_mode = {requested_mode}\n"
        "Plan the full video now. Let the script decide the length (30 to 120 seconds).\n"
        "If the requested mode is AUTO, pick the best mode and set story_mode to it.\n\n"
        f"INPUT:\n{cleaned_script}"
    )


def resolve_mode(requested: str, story_data: dict) -> str:
    if requested in ALL_MODES:
        return requested
    model_mode = str(story_data.get("story_mode", "NARRATION")).upper().strip()
    return model_mode if model_mode in ALL_MODES else "NARRATION"


# ---------------------------------------------------------------- pipeline
def run_pipeline(
    raw_input: str,
    *,
    router=None,
    out_dir: str = "output",
    temp_dir: str = "build_temp",
    render_story=render_cartoon_video,
    render_explainer=render_explainer_video,
    upload=upload_to_youtube,
    notify=send_telegram,
    privacy_status: str = None,
    keep_files: bool = False,
) -> dict:
    if not raw_input or not raw_input.strip():
        notify("❌ സ്ക്രിപ്റ്റ് ലഭിച്ചില്ല. ദയവായി `#narration`, `#dialogue` അല്ലെങ്കിൽ `#explain` ചേർത്ത് അയക്കുക.")
        raise ValueError("Empty script")

    requested_mode, cleaned_script = parse_mode_command(raw_input)
    if not cleaned_script:
        notify("❌ മോഡിന് ശേഷം വിഷയമോ കഥയോ ചേർക്കുക.")
        raise ValueError("Mode given without content")

    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    final_video = os.path.join(out_dir, "cartoon_short.mp4")

    try:
        router = router or GeminiMultiRouter()
        notify(f"🔍 മോഡ്: {requested_mode} | സ്ക്രിപ്റ്റ്, സീനുകൾ, ചിത്രീകരണം തയ്യാറാക്കുന്നു...")

        story_data = router.generate_json(
            prompt=build_user_prompt(requested_mode, cleaned_script),
            system_instruction=SCRIPT_SYSTEM_PROMPT,
        )
        final_mode = resolve_mode(requested_mode, story_data)
        story_data = sanitize_story(story_data, final_mode)

        scenes = story_data.get("scenes", [])
        if not scenes:
            raise RuntimeError("Gemini returned an empty or unusable scenes list.")

        cast = story_data.get("character_cast", {}) or {}
        audit = story_data.get("hook_audit", {}) or {}
        text_hook = str(audit.get("text_hook", "")).strip()
        verbal_hook = str(audit.get("verbal_hook", scenes[0].get("text", ""))).strip()
        notify(
            f"✅ Mode: {final_mode} | സീനുകൾ: {len(scenes)} | കഥാപാത്രങ്ങൾ: {len(cast)}\n"
            f"🎯 Hook: {verbal_hook}\n"
            f"📺 Top Banner: {text_hook}"
        )
        print(f"[Pipeline] Mode={final_mode} | Scenes={len(scenes)} | Cast={list(cast.keys())}")

        # 1) Voice: one WAV per scene
        for idx, sc in enumerate(scenes):
            wav_path = os.path.join(temp_dir, f"line_{idx:02d}.wav")
            if final_mode in ("NARRATION", "EXPLAINER"):
                voice_role = "narrator"
            else:
                spk_spec = cast.get(sc.get("speaker_id", "char_1"), {})
                voice_role = spk_spec.get("voice_role", "boy")
            sc["wav_path"] = wav_path
            sc["duration"] = router.synthesize_line(
                text=sc["text"], role=voice_role, emotion=sc.get("emotion", "neutral"), output_wav_path=wav_path,
            )
            print(f"[Scene {idx + 1}/{len(scenes)}] {final_mode} | {sc['duration']:.2f}s | {sc['text'][:40]}")

        # 2) Length follows the script; music moods come from each scene
        est_sec = report_length(scenes, notify)
        moods = sorted({sc["mood"] for sc in scenes})
        notify(f"🎵 സംഗീതം: {', '.join(moods)}\n🎨 ശബ്ദം റെഡിയായി (ദൈർഘ്യം: {est_sec:.1f} സെക്കൻഡ്)! 2D ആനിമേഷൻ റെൻഡർ ചെയ്യുന്നു...")

        # 3) Render
        end_text = story_data.get("end_screen_text", "അടുത്ത വീഡിയോയ്ക്കായി സബ്സ്ക്രൈബ് ചെയ്യൂ!")
        if final_mode == "EXPLAINER":
            render_explainer(
                scenes=scenes, temp_dir=temp_dir, output_mp4=final_video,
                end_screen_text=end_text, text_hook=text_hook,
            )
        else:
            render_story(
                scenes=scenes, temp_dir=temp_dir, output_mp4=final_video, character_cast=cast,
                story_mode=final_mode, end_screen_text=end_text, text_hook=text_hook,
            )

        # 4) Upload
        privacy = privacy_status or os.getenv("YT_PRIVACY_STATUS", "public").strip() or "public"
        notify("📤 വീഡിയോ YouTube ചാനലിലേക്ക് അപ്‌ലോഡ് ചെയ്യുന്നു...")
        yt_url = upload(
            video_path=final_video,
            title=story_data.get("yt_title", "Malayalam 2D Animation #shorts"),
            description=story_data.get("yt_description", "#MalayalamShorts #Animation"),
            tags=story_data.get("yt_tags", ["malayalam shorts", "malayalam animation"]),
            privacy_status=privacy,
        )

        tts_info = ", ".join(sorted(router.stats["tts_used"]))
        notify(
            f"🚀 വീഡിയോ YouTube-ൽ അപ്‌ലോഡ് ചെയ്തു!\n\n"
            f"🔗 ലിങ്ക്: {yt_url}\n"
            f"⏱️ ദൈർഘ്യം: {est_sec:.1f} സെക്കൻഡ്\n"
            f"📌 ടൈറ്റിൽ: {story_data.get('yt_title')}\n"
            f"🎙️ ഉപയോഗിച്ച TTS: {tts_info}"
        )
        return {"mode": final_mode, "url": yt_url, "seconds": est_sec, "video": final_video}

    except Exception as err:
        notify(f"⚠️ ആനിമേഷൻ നിർമ്മാണത്തിൽ പിശക് സംഭവിച്ചു:\n{str(err)[:600]}")
        raise
    finally:
        if not keep_files:
            shutil.rmtree(temp_dir, ignore_errors=True)
            shutil.rmtree(out_dir, ignore_errors=True)
        print("[Cleanup] Temporary build and output files handled.")


def main():
    raw_input = os.getenv("STORY_SCRIPT", "").strip()
    try:
        run_pipeline(raw_input)
    except Exception:
        sys.exit(1)


if __name__ == "__main__":
    main()
