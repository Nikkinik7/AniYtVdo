import os
import re
import sys
import json
import shutil
import requests
from gemini_router import GeminiMultiRouter
from animator_2d import render_cartoon_video
from youtube_uploader import upload_to_youtube


def send_telegram(text: str):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text, "disable_web_page_preview": False},
            timeout=20,
        )
    except Exception as e:
        print(f"[Telegram Warning] {e}")


def parse_mode_command(raw_text: str) -> tuple:
    text = raw_text.strip()
    narration_pat = r"^(?:[/#](?:narration|story|narrate)|narration\s*:|story\s*:)\s*"
    dialogue_pat = r"^(?:[/#](?:dialogue|dialog|chat|conversation)|dialogue\s*:|dialog\s*:)\s*"

    if re.match(narration_pat, text, flags=re.IGNORECASE):
        cleaned = re.sub(narration_pat, "", text, count=1, flags=re.IGNORECASE).strip()
        return "NARRATION", cleaned
    if re.match(dialogue_pat, text, flags=re.IGNORECASE):
        cleaned = re.sub(dialogue_pat, "", text, count=1, flags=re.IGNORECASE).strip()
        return "DIALOGUE", cleaned
    return "AUTO", text


def validate_general_scene_integrity(story_data: dict) -> dict:
    """
    ഏത് ടോപ്പിക്കിനും ബാധകമായ ജനറൽ പരിശോധന:
    1. ഒരാൾ മാത്രമുള്ള സീനിൽ ഒരേ കഥാപാത്രത്തെ ഡ്യൂപ്ലിക്കേറ്റ് ആക്കാതെ solo_center ആക്കുന്നു.
    2. സീനിൽ പറയുന്ന ആക്ഷൻ വികാരത്തിനൊത്ത് പൊരുത്തപ്പെടുത്തുന്നു.
    3. അനാവശ്യ പ്രോപ്പുകൾ ഒഴിവാക്കുന്നു.
    """
    cast = story_data.setdefault("character_cast", {})
    scenes = story_data.get("scenes", [])
    for sc in scenes:
        left_id = str(sc.get("left_char_id", "char_1")).strip()
        right_id = str(sc.get("right_char_id", "none")).strip()
        third_id = str(sc.get("third_char_id", "none")).strip()

        if right_id == left_id:
            sc["right_char_id"] = "none"
            right_id = "none"
        if third_id in (left_id, right_id):
            sc["third_char_id"] = "none"
            third_id = "none"

        distinct = [c for c in (left_id, right_id, third_id) if c and c != "none" and c in cast]
        if len(distinct) <= 1 and sc.get("framing") in ("two_shot", "group_walk"):
            sc["framing"] = "solo_center"

        act = str(sc.get("action", "talk_gesture")).strip()
        if act in ("wave_hi", "pat_head", "namaste", "celebrate") and sc.get("emotion") == "neutral":
            sc["emotion"] = "happy"

        pspec = sc.get("prop_spec")
        if not isinstance(pspec, dict) or str(pspec.get("name", "none")).lower() in ("", "none", "null"):
            sc["prop_spec"] = {"name": "none", "shapes": []}
            sc["prop_state"] = "none"

    return story_data


SCRIPT_SYSTEM_PROMPT = """
You are an elite Malayalam YouTube Shorts storyteller, retention strategist, and universal 2D animation director.

1. NATURAL PACING & TIGHT DURATION (~48 TO 62 SECONDS — ZERO PADDING OR DRAGGING):
   - Structure the story into **9 to 11 crisp, tightly paced scenes**.
   - Keep each scene's spoken `"text"` concise and natural (**9 to 14 Malayalam words** per scene, ~120–145 words total).
   - Never stretch sentences or add filler words just to make the video longer. Every scene must match the exact duration of its spoken line.

2. STORYTELLING MODE (`requested_mode`: "NARRATION" vs "DIALOGUE" vs "AUTO"):
   - If `requested_mode == "NARRATION"` (or `AUTO` for a story/topic):
     - Set `"story_mode": "NARRATION"`.
     - Write clear, engaging third-person Malayalam narration describing the action as it unfolds visually.
   - If `requested_mode == "DIALOGUE"` (or `AUTO` for a dialogue):
     - Set `"story_mode": "DIALOGUE"`.
     - Write crisp, natural character dialogues with distinct `voice_role`s and expressive lip-sync.

3. UNIVERSAL MULTI-CHARACTER & PHYSICAL ACTION RULES (FOR ANY TOPIC):
   - **Rule A — Every Mentioned Character Must Appear Visually:** Whenever the story mentions a second or third person, animal, or group (e.g., friend, mother, father, teacher, shopkeeper, children, doctor, police, dog, bird), define each one as a separate entry (`char_2`, `char_3`...) in `character_cast` with appropriate age, gender, attire, and scale, and place them in `right_char_id` / `third_char_id` using `"framing": "two_shot"`, `"bench_group"`, or `"group_walk"`.
   - **Rule B — Never Duplicate the Same Character:** Never put the same character ID in both `left_char_id` and `right_char_id`. If a character is alone in a scene, use `"framing": "solo_center"` and `"right_char_id": "none"`.
   - **Rule C — Expressive Actions & Facial Emotions:** Every scene MUST have a specific physical action and matching facial emotion (`happy`, `laughing`, `surprised`, `sad`, `angry`, `scared`, `neutral`):
     - Greeting / waving: `"action": "wave_hi"`, `"emotion": "happy"`
     - Affectionately patting someone's head: `"action": "pat_head"`, `"emotion": "happy"`
     - Respectful greeting / prayer (`namaste`): `"action": "namaste"`, `"emotion": "happy"`
     - Walking / running: `"action": "walk"` or `"run"`
     - Sitting at desk / bench: `"action": "sit_bench"`, `"whisper_cover"`, `"raise_hand"`, `"eat_food"`
     - Writing on board: `"action": "write_board"`
     - Waking up / bathing / cooking: `"wake_up_bed"`, `"bathe_pond"`, `"apply_tilak"`, `"cook_stir"`, `"taste_spicy"`
     - Object interactions: `"bend_pickup"`, `"point_ground"`, `"show_item"`, `"hold_item"`, `"give_item"`, `"pocket_pull"`
     - Reactions: `"head_in_hands"`, `"think"`, `"celebrate"`, `"glitch"`, `"talk_gesture"`
   - **Rule D — Brief Close-up Inserts (`closeup_insert`):** Use `"framing": "closeup_insert"` ONLY for brief visual beats (alarm screen, handwritten note, phone chat) so the story immediately cuts back to character action.

4. MANDATORY VIRAL HOOK & CTA AUDIT (ZERO EMOJIS IN ON-SCREEN TEXT):
   - **Scene 1 (First 3–5 seconds):** Punchy `verbal_hook` (<12 words) + top `text_hook` (<=8 words, **NO emojis**) + compelling opening visual.
   - **Final Scene:** Satisfying twist/takeaway + spoken Subscribe & Comment CTA + `end_screen_text` (**NO emojis**).

Allowed entity_kind: "human", "robot", "animal".
Allowed framings: "solo_center", "two_shot", "bench_group", "group_walk", "closeup_insert", "split_3".
Allowed actions: "idle", "wave_hi", "pat_head", "namaste", "walk", "run", "sit_bench", "write_board", "raise_hand", "whisper_cover", "eat_food", "wake_up_bed", "bathe_pond", "apply_tilak", "cook_stir", "taste_spicy", "bend_pickup", "point_ground", "show_item", "hold_item", "give_item", "pocket_pull", "head_in_hands", "think", "celebrate", "talk_gesture".
Allowed preset setting_name values (plus custom bg_shapes): "classroom", "school_ground", "bedroom_dawn", "dawn_path", "temple_pond", "kerala_temple", "tea_shop", "village_road", "kitchen", "fish_market", "hospital", "beach", "forest", "bus_rain", "night_sky".

Return STRICT JSON with this schema:
{
  "story_mode": "NARRATION",
  "hook_audit": {
    "hook_type_used": "Result / Mistake / Number / Question / Secret",
    "verbal_hook": "Exact <12-word opening hook spoken in Scene 1",
    "text_hook": "Exact <=8-word top screen hook banner (NO emojis)",
    "visual_hook": "Opening visual hook description",
    "modification_note": "Short Malayalam summary"
  },
  "yt_title": "Catchy Malayalam + English SEO Title with #shorts (max 90 chars)",
  "yt_description": "Engaging Malayalam summary + comment question + hashtags (#MalayalamAnimation #KeralaStories #MalayalamShorts #2DAnimation)",
  "yt_tags": ["malayalam animation", "malayalam story", "kerala stories", "malayalam shorts"],
  "end_screen_text": "Short punchy Malayalam closing question (max 50 chars, NO emojis)",
  "character_cast": {
    "char_1": {
      "name": "രാഹുൽ",
      "entity_kind": "human",
      "gender": "male",
      "age_group": "adult",
      "voice_role": "boy",
      "skin_rgb": [234, 180, 146],
      "hair_rgb": [26, 24, 32],
      "hair_style": "side_part",
      "shirt_rgb": [46, 125, 238],
      "bottom_type": "pants",
      "bottom_rgb": [36, 52, 84],
      "scale": 1.0
    }
  },
  "scenes": [
    {
      "framing": "solo_center",
      "left_char_id": "char_1",
      "right_char_id": "none",
      "third_char_id": "none",
      "speaker_id": "char_1",
      "emotion": "surprised",
      "shot": "full_body",
      "action": "hold_item",
      "sfx": "pop",
      "prop_state": "speaker_hand",
      "prop_spec": {"name": "none", "shapes": []},
      "bg_spec": {"setting_name": "village_road"},
      "text": "ഒരൊറ്റ ദിവസം കൊണ്ട് ജീവിതം മാറ്റിമറിച്ച ആ അപ്രതീക്ഷിത സംഭവം!"
    }
  ]
}
"""


def main():
    raw_input = os.getenv("STORY_SCRIPT", "").strip()
    if not raw_input:
        send_telegram("❌ സ്ക്രിപ്റ്റ് ലഭിച്ചില്ല. ദയവായി `#narration` അല്ലെങ്കിൽ `#dialogue` ചേർത്ത് കഥ അയക്കുക.")
        sys.exit(1)

    requested_mode, cleaned_script = parse_mode_command(raw_input)

    temp_dir = "build_temp"
    out_dir = "output"
    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    final_video = os.path.join(out_dir, "cartoon_short.mp4")

    try:
        router = GeminiMultiRouter()
        send_telegram(f"🔍 മോഡ്: {requested_mode} | സീനുകളും കഥാപാത്രങ്ങളും ആക്ഷനുകളും തയ്യാറാക്കുന്നു...")

        story_data = router.generate_json(
            prompt=(
                f"requested_mode = {requested_mode}\n"
                "Create a tightly paced 9-to-11 scene animated short JSON (~50-60 seconds total, "
                "9-14 Malayalam words per scene, zero filler). Define every character/animal/group "
                "mentioned in the story as distinct entries in character_cast and match exact actions "
                "(wave_hi, pat_head, namaste, walk, run, sit_bench, etc.) and facial emotions:\n\n"
                f"{cleaned_script}"
            ),
            system_instruction=SCRIPT_SYSTEM_PROMPT,
        )

        story_data = validate_general_scene_integrity(story_data)

        scenes = story_data.get("scenes", [])
        if not scenes:
            raise RuntimeError("Gemini returned empty scenes list.")

        final_mode = requested_mode if requested_mode in ("NARRATION", "DIALOGUE") else story_data.get("story_mode", "NARRATION")
        cast = story_data.get("character_cast", {})
        audit = story_data.get("hook_audit", {})
        text_hook = audit.get("text_hook", "").strip()
        verbal_hook = audit.get("verbal_hook", scenes[0].get("text", "")).strip()

        send_telegram(
            f"✅ Mode: {final_mode} | സീനുകൾ: {len(scenes)} | കഥാപാത്രങ്ങൾ: {len(cast)}\n"
            f"🎯 Hook: {verbal_hook}\n"
            f"📺 Top Banner: {text_hook}"
        )

        print(f"[Pipeline] Mode={final_mode} | Scenes={len(scenes)} | Cast={list(cast.keys())}")
        total_audio_sec = 0.0
        for idx, sc in enumerate(scenes):
            wav_path = os.path.join(temp_dir, f"line_{idx:02d}.wav")
            if final_mode == "NARRATION":
                voice_role = "narrator"
            else:
                spk_id = sc.get("speaker_id", "char_1")
                spk_spec = cast.get(spk_id, {})
                voice_role = spk_spec.get("voice_role", "boy")

            dur = router.synthesize_line(
                text=sc["text"],
                role=voice_role,
                emotion=sc.get("emotion", "neutral"),
                output_wav_path=wav_path,
            )
            sc["wav_path"] = wav_path
            sc["duration"] = dur
            total_audio_sec += dur
            print(
                f"[Scene {idx + 1}/{len(scenes)}] framing={sc.get('framing')} | "
                f"right={sc.get('right_char_id')} | action={sc.get('action')}: {dur:.2f}s"
            )

        send_telegram(f"🎨 ശബ്ദം റെഡിയായി (ദൈർഘ്യം: {total_audio_sec:.1f} സെക്കൻഡ്)! 2D ആനിമേഷൻ റെൻഡർ ചെയ്യുന്നു...")
        render_cartoon_video(
            scenes=scenes,
            temp_dir=temp_dir,
            output_mp4=final_video,
            character_cast=cast,
            story_mode=final_mode,
            end_screen_text=story_data.get("end_screen_text", "അടുത്ത കഥയ്ക്കായി സബ്സ്ക്രൈബ് ചെയ്യൂ!"),
            text_hook=text_hook,
        )

        privacy = os.getenv("YT_PRIVACY_STATUS", "public").strip() or "public"
        send_telegram("📤 വീഡിയോ YouTube ചാനലിലേക്ക് അപ്‌ലോഡ് ചെയ്യുന്നു...")
        yt_url = upload_to_youtube(
            video_path=final_video,
            title=story_data.get("yt_title", "Malayalam 2D Cartoon Story #shorts"),
            description=story_data.get("yt_description", "#MalayalamShorts #Animation"),
            tags=story_data.get("yt_tags", ["malayalam cartoon", "malayalam shorts"]),
            privacy_status=privacy,
        )

        tts_info = ", ".join(sorted(router.stats["tts_used"]))
        send_telegram(
            f"🚀 വീഡിയോ YouTube-ൽ അപ്‌ലോഡ് ചെയ്തു!\n\n"
            f"🔗 ലിങ്ക്: {yt_url}\n"
            f"⏱️ ദൈർഘ്യം: {total_audio_sec:.1f} സെക്കൻഡ്\n"
            f"📌 ടൈറ്റിൽ: {story_data.get('yt_title')}\n"
            f"🎙️ ഉപയോഗിച്ച TTS: {tts_info}\n"
            f"🧹 താൽക്കാലിക ഫയലുകൾ GitHub-ൽ നിന്ന് നീക്കം ചെയ്തു."
        )

    except Exception as err:
        send_telegram(f"⚠️ ആനിമേഷൻ നിർമ്മാണത്തിൽ പിശക് സംഭവിച്ചു:\n{str(err)[:600]}")
        raise
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        print("[Cleanup] Temporary build and output files removed.")


if __name__ == "__main__":
    main()
