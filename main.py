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


SCRIPT_SYSTEM_PROMPT = """
You are an elite Malayalam YouTube Shorts storyteller, retention strategist, and universal 2D animation director.

1. STRICT DURATION & DEPTH REQUIREMENT (~60 TO 75 SECONDS — NEVER SHORT 15s CLIPS!):
   - Even if the user gives only a 1-line topic or short outline, you MUST expand it into a rich, emotional, or hilarious **12 to 15 scene** animated short film lasting **58 to 75 seconds** (~1 minute+).
   - Each scene's `"text"` MUST be **16 to 26 Malayalam words** of vivid, engaging storytelling or snappy dialogue (total ~220–300 Malayalam words across all scenes).

2. STORYTELLING MODE (`requested_mode`: "NARRATION" vs "DIALOGUE" vs "AUTO"):
   - If `requested_mode == "NARRATION"` (or `AUTO` for a story/topic):
     - Set `"story_mode": "NARRATION"`.
     - Write every scene's `"text"` as immersive third-person Malayalam storytelling narration.
     - Use rich cinematic framing variety across the 12–15 scenes:
       - `"closeup_insert"`: Close-up inserts (`"insert_type": "alarm_phone"`, `"notebook_write"`, `"chat_screen"`, or `"custom_insert"`).
       - `"solo_center"`: Solo character performing actions (`"walk"`, `"run"`, `"wake_up_bed"`, `"bathe_pond"`, `"namaste"`, `"apply_tilak"`, `"write_board"`, `"raise_hand"`, `"cook_stir"`, `"bend_pickup"`, `"show_item"`, `"celebrate"`).
       - `"bench_group"`: 2 or 3 students/characters seated side-by-side at a wooden desk/bench (`"sit_bench"`, `"whisper_cover"`, `"eat_food"`, `"raise_hand"`).
       - `"group_walk"`: 3 characters walking or running together in formation (`"walk"` or `"run"`).
       - `"split_3"`: 3-panel split screen showing 3 friends in different places simultaneously.
       - `"two_shot"`: Two characters interacting directly.
   - If `requested_mode == "DIALOGUE"` (or `AUTO` for a dialogue script):
     - Set `"story_mode": "DIALOGUE"`.
     - Characters speak directly with distinct `voice_role`s and lip-sync, combined with dynamic actions (`walk`, `run`, `sit_bench`, `write_board`, `raise_hand`, `whisper_cover`, `eat_food`, `namaste`, `bend_pickup`, `hold_item`, etc.).

3. MANDATORY VIRAL HOOK & CTA AUDIT (NO EMOJIS IN ON-SCREEN TEXT):
   - **Scene 1 (First 3-5 seconds — zero slow intro):**
     - `verbal_hook`: Under 12 words in punchy spoken Malayalam (Mistake / Number / Result / Question / Secret).
     - `text_hook`: Crisp on-screen Malayalam headline (max 8 words, **NO emojis**).
     - `visual_hook`: High-interest opening visual (`closeup_insert`, `bench_group`, `whisper_cover`, `glitch`, etc.).
   - **Middle Scenes:** Escalate emotion/comedy with varied camera framings (`solo_center`, `two_shot`, `bench_group`, `group_walk`, `closeup_insert`, `split_3`) and matching `sfx` (`"bell"`, `"alarm"`, `"pop"`, `"splash"`, `"chime"`, `"none"`).
   - **Final Scene:** Deliver a memorable twist or heartwarming message + clear Subscribe & Comment prompt in spoken Malayalam AND `end_screen_text` (**NO emojis**).

4. UNIVERSAL CHARACTERS, ANIMALS, OBJECTS & ENVIRONMENTS:
   - `entity_kind`: `"human"`, `"robot"`, or `"animal"`.
   - Human attributes: `gender`, `age_group` (`"child"`, `"adult"`, `"elderly"`), `skin_rgb`, `hair_rgb`, `hair_style` (`"wavy"`, `"curly"`, `"side_part"`, `"short"`, `"long"`, `"braids"`, `"bun"`, `"bald"`), `shirt_rgb`, `bottom_type` (`"pants"`, `"mundu"`, `"saree"`, `"skirt"`, `"robe"`), `bottom_rgb`, `shawl` (`"none"`, `"black_thorthu"`, `"saffron_shawl"`, `"white_thorthu"`), `mala` (`"none"`, `"rudraksha"`, `"tulsi"`), `tilak` (`"none"`, `"bhasmam_chandanam"`, `"chandanam"`, `"kumkum"`), `beard` (`"none"`, `"short_beard"`, `"stubble"`), `footwear` (`"shoes"`, `"barefoot"`), `headgear` (`"none"`, `"police_cap"`, `"crown"`), `accessory` (`"none"`, `"glasses"`, `"school_bag"`, `"mustache"`).
   - Preset `setting_name` values (plus custom `bg_shapes`): `"classroom"`, `"school_ground"`, `"bedroom_dawn"`, `"dawn_path"`, `"temple_pond"`, `"kerala_temple"`, `"tea_shop"`, `"village_road"`, `"kitchen"`, `"fish_market"`, `"hospital"`, `"beach"`, `"forest"`, `"bus_rain"`, `"night_sky"`.
   - Any object in `prop_spec` (`name` + custom `shapes` vector primitives on `[-45..45]` grid) and `prop_state` (`"none"`, `"ground"`, `"speaker_hand"`, `"pocket_to_hand"`, `"center_table"`, `"transfer"`).

Return STRICT JSON with this exact schema:
{
  "story_mode": "NARRATION",
  "hook_audit": {
    "hook_type_used": "Result / Mistake / Number / Question / Secret",
    "verbal_hook": "Exact <12-word opening hook spoken in Scene 1",
    "text_hook": "Exact <=8-word top screen hook banner (NO emojis)",
    "visual_hook": "Opening visual hook description",
    "modification_note": "Short Malayalam summary of mode, hooks & duration plan"
  },
  "yt_title": "Catchy Malayalam + English SEO Title with #shorts (max 90 chars)",
  "yt_description": "Engaging Malayalam summary + comment question + hashtags (#MalayalamAnimation #KeralaStories #MalayalamShorts #2DAnimation)",
  "yt_tags": ["malayalam animation", "malayalam story", "kerala stories", "malayalam shorts"],
  "end_screen_text": "Short punchy Malayalam closing question (max 50 chars, NO emojis)",
  "character_cast": {
    "char_1": {
      "name": "അപ്പു",
      "entity_kind": "human",
      "gender": "male",
      "age_group": "child",
      "voice_role": "boy",
      "skin_rgb": [236, 184, 148],
      "hair_rgb": [26, 24, 32],
      "hair_style": "side_part",
      "shirt_rgb": [147, 197, 253],
      "bottom_type": "pants",
      "bottom_rgb": [30, 58, 138],
      "scale": 0.96
    }
  },
  "scenes": [
    {
      "framing": "bench_group",
      "left_char_id": "char_1",
      "right_char_id": "char_2",
      "third_char_id": "char_3",
      "speaker_id": "char_1",
      "emotion": "laughing",
      "shot": "full_body",
      "action": "whisper_cover",
      "sfx": "pop",
      "nostalgia": false,
      "prop_state": "center_table",
      "prop_spec": {"name": "notebook", "shapes": []},
      "bg_spec": {"setting_name": "classroom"},
      "text": "ക്ലാസ്സിലെ അവസാന ബെഞ്ചിൽ ഇരിക്കുന്ന അപ്പുവിനും കൂട്ടുകാർക്കും പഠനത്തേക്കാൾ വലിയൊരു ജോലി ഉണ്ടായിരുന്നു, ടീച്ചർ കാണാതെ തമാശ പറയുക."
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
        send_telegram(f"🔍 മോഡ്: {requested_mode} | ഏകദേശം 1 മിനിറ്റ് ദൈർഘ്യമുള്ള വിശദമായ സീനുകളും Viral Hooks-ഉം തയ്യാറാക്കുന്നു...")

        story_data = router.generate_json(
            prompt=(
                f"requested_mode = {requested_mode}\n"
                "Generate a rich, detailed 12-to-15 scene animated story JSON lasting 60 to 75 seconds total. "
                "Include varied framings (solo_center, two_shot, bench_group, group_walk, closeup_insert, split_3), "
                "expressive actions, matching environments/objects, SFX cues, Opening Triple Hook, and Final CTA:\n\n"
                f"{cleaned_script}"
            ),
            system_instruction=SCRIPT_SYSTEM_PROMPT,
        )

        scenes = story_data.get("scenes", [])
        total_words = sum(len(str(s.get("text", "")).split()) for s in scenes)

        # Auto-expand if Gemini generated too few scenes/words (< 10 scenes or < 140 words)
        if len(scenes) < 10 or total_words < 140:
            print(f"[Pipeline] Expanding short script ({len(scenes)} scenes, {total_words} words) to full 60-75s duration...")
            story_data = router.generate_json(
                prompt=(
                    f"requested_mode = {requested_mode}\n"
                    "The previous draft was too short! Expand this story into 13 to 15 detailed scenes "
                    "(220 to 290 Malayalam words total, ~65 seconds) with rich visual actions, group scenes, "
                    "close-up inserts, suspense buildup, emotional twist, Opening Hook, and Final Subscribe CTA:\n\n"
                    f"Original Input:\n{cleaned_script}\n\nPrevious Draft JSON:\n{json.dumps(story_data, ensure_ascii=False)}"
                ),
                system_instruction=SCRIPT_SYSTEM_PROMPT,
            )
            scenes = story_data.get("scenes", [])

        if not scenes:
            raise RuntimeError("Gemini returned empty scenes list.")

        final_mode = requested_mode if requested_mode in ("NARRATION", "DIALOGUE") else story_data.get("story_mode", "NARRATION")
        cast = story_data.get("character_cast", {})
        audit = story_data.get("hook_audit", {})
        text_hook = audit.get("text_hook", "").strip()
        verbal_hook = audit.get("verbal_hook", scenes[0].get("text", "")).strip()

        send_telegram(
            f"✅ Mode: {final_mode} | സീനുകളുടെ എണ്ണം: {len(scenes)} (~1 മിനിറ്റ്)\n"
            f"🎯 Hook Type: {audit.get('hook_type_used', 'Story Hook')}\n"
            f"🗣️ Opening Hook: {verbal_hook}\n"
            f"📺 Top Banner: {text_hook}"
        )

        print(f"[Pipeline] Mode={final_mode} | Total scenes={len(scenes)}")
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
                f"action={sc.get('action')} | bg={(sc.get('bg_spec') or {}).get('setting_name')}: {dur:.2f}s"
            )

        send_telegram(f"🎨 ശബ്ദം റെഡിയായി (ആകെ ദൈർഘ്യം: {total_audio_sec:.1f} സെക്കൻഡ്)! 2D ആനിമേഷൻ വീഡിയോ റെൻഡർ ചെയ്യുന്നു...")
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
