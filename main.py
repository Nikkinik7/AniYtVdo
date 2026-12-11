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
    ഏത് പുതിയ കഥയ്ക്കും (Topic) സ്വന്തം നിലയിൽ ലോജിക്കൽ പരിശോധന നടത്തുന്നു:
    1. കഥാപാത്രങ്ങളുടെ ഡ്യൂപ്ലിക്കേഷൻ തടയുന്നു.
    2. സീനിലെ വൈകാരികാവസ്ഥയ്ക്ക് (sad/scared/crying/sick_bed) വിരുദ്ധമായ സന്തോഷ/കൈവീശൽ ആക്ഷനുകൾ ഒഴിവാക്കുന്നു.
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

        emo = str(sc.get("emotion", "neutral")).lower().strip()
        act = str(sc.get("action", "talk_gesture")).lower().strip()
        txt = str(sc.get("text", ""))

        # Never smile or wave happily when scene is sad/scared/ill/crying
        if emo in ("sad", "scared", "angry") or any(w in txt for w in ("രോഗ", "പനി", "അവശ", "കരഞ്ഞ", "മാപ്പ്", "വിഷമ")):
            if act in ("wave_hi", "celebrate"):
                sc["action"] = "sick_bed" if any(w in txt for w in ("രോഗ", "പനി", "അവശ")) else "crying"
            if emo in ("happy", "laughing"):
                sc["emotion"] = "sad"
        elif act in ("wave_hi", "pat_head", "namaste", "celebrate") and emo == "neutral":
            sc["emotion"] = "happy"

        # If a phone call is mentioned in closeup_insert, ensure insert_type is incoming_call (not alarm_phone)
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


SCRIPT_SYSTEM_PROMPT = """
You are an elite Malayalam YouTube Shorts storyteller, retention strategist, and universal 2D animation director.

1. DIRECT STORY ENTRY — NO SPOKEN HEADING / TITLE ANNOUNCEMENT:
   - **NEVER** start Scene 1 by reading out a title or heading like "ഇന്നത്തെ കഥ..." or "...എന്നൊരു മകന്റെ കഥ".
   - Jump **straight into the story action** in the first 3–5 seconds with a gripping hook line (`verbal_hook`, <12 words) + top `text_hook` (<=8 words, **NO emojis**), letting the viewer discover the meaning as the story unfolds.

2. SCENE-BY-SCENE LOGICAL CONTINUITY (FOR ANY NEW TOPIC — AUTOMATICALLY PLANNED):
   - For **every single scene**, the AI must explicitly plan and match:
     a) **Exact Location / Background (`bg_spec.setting_name`):** Office work -> `"office"`; house verandah/porch -> `"house_verandah"`; home bedroom -> `"bedroom_home"`; dawn bedroom -> `"bedroom_dawn"`; classroom -> `"classroom"`; road/travel -> `"village_road"` or `"dawn_path"`; kitchen -> `"kitchen"`; hospital -> `"hospital"`; temple/pond/tea_shop/beach/forest/fish_market. Never keep the same background when the character moves to a different place!
     b) **Exact Characters & Count (`character_cast` + `left_char_id` / `right_char_id`):** Define every distinct character with accurate `age_group` (`"child"`, `"adult"`, `"elderly"`), `gender`, `scale`, attire, and `voice_role`. Never duplicate the same character ID in a scene.
     c) **Exact Screen Insert (`insert_spec`):** Show `"insert_type": "incoming_call"` with caller name & `"ഫോൺ കോൾ വരുന്നു"` for incoming phone calls; `"alarm_phone"` ONLY when an alarm clock/morning wake-up alarm is actually part of the story; `"notebook_write"` for writing a note; `"chat_screen"` for messages.
     d) **Exact Physical Action & Facial Emotion (`action` + `emotion`):**
        - Ill / weak person resting: `"action": "sick_bed"`, `"emotion": "sad"`.
        - Apologizing / crying emotionally: `"action": "crying"`, `"emotion": "sad"`.
        - Greeting / waving / affectionate patting / prayer: `"wave_hi"`, `"pat_head"`, `"namaste"` with `"emotion": "happy"`.
        - Walking / running / sitting / cooking / picking up / holding / thinking / head_in_hands / talk_gesture: match `"happy"`, `"laughing"`, `"surprised"`, `"sad"`, `"angry"`, `"scared"`, or `"neutral"` logically to what is happening in that exact moment.

3. NATURAL PACING & TIGHT DURATION (~48 TO 62 SECONDS — ZERO PADDING):
   - Generate **9 to 11 crisp, tightly paced scenes** (**9 to 14 Malayalam words** per scene, ~120–145 words total) at normal 1.0x everyday storytelling speed.
   - End the final scene with a clear Subscribe + Comment prompt in spoken Malayalam AND `end_screen_text` (**NO emojis**).

Allowed entity_kind: "human", "robot", "animal".
Allowed framings: "solo_center", "two_shot", "bench_group", "group_walk", "closeup_insert", "split_3".
Allowed actions: "idle", "wave_hi", "pat_head", "namaste", "crying", "sick_bed", "walk", "run", "sit_bench", "write_board", "raise_hand", "whisper_cover", "eat_food", "wake_up_bed", "bathe_pond", "apply_tilak", "cook_stir", "taste_spicy", "bend_pickup", "point_ground", "show_item", "hold_item", "give_item", "pocket_pull", "head_in_hands", "think", "celebrate", "talk_gesture".
Allowed insert_type: "incoming_call", "alarm_phone", "notebook_write", "chat_screen", "custom_insert".
Allowed preset setting_name values (plus custom bg_shapes): "office", "house_verandah", "bedroom_home", "bedroom_dawn", "classroom", "school_ground", "dawn_path", "temple_pond", "kerala_temple", "tea_shop", "village_road", "kitchen", "fish_market", "hospital", "beach", "forest", "bus_rain", "night_sky".

Return STRICT JSON with this schema:
{
  "story_mode": "NARRATION",
  "hook_audit": {
    "hook_type_used": "Result / Mistake / Number / Question / Secret",
    "verbal_hook": "Exact <12-word story hook spoken in Scene 1 (NO title announcement)",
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
      "name": "കഥാപാത്രം 1",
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
      "emotion": "neutral",
      "shot": "full_body",
      "action": "talk_gesture",
      "sfx": "none",
      "prop_state": "none",
      "prop_spec": {"name": "none", "shapes": []},
      "bg_spec": {"setting_name": "office"},
      "text": "ഓഫീസിലെ തിരക്കിനിടയിൽ ഫോൺ സ്ക്രീനിൽ തുടർച്ചയായി മിന്നിമറഞ്ഞ ആ പേര് അവൻ അവഗണിച്ചു."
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
        send_telegram(f"🔍 മോഡ്: {requested_mode} | സീനുകളുടെ പശ്ചാത്തലം, ആക്ഷൻ, ഇമോഷൻ, Hook എന്നിവ തയ്യാറാക്കുന്നു...")

        story_data = router.generate_json(
            prompt=(
                f"requested_mode = {requested_mode}\n"
                "Create a tightly paced 9-to-11 scene animated short JSON (~50-60 seconds total, "
                "9-14 Malayalam words per scene, zero title announcement at start). "
                "For every scene, ensure the background setting (office, house_verandah, bedroom_home, "
                "village_road, hospital, etc.), character count/ages, screen insert (incoming_call vs "
                "alarm_phone), and physical action + facial emotion (crying, sick_bed, wave_hi, pat_head, "
                "namaste, walk, run, etc.) match the narrative with strict logical consistency:\n\n"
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
                f"bg={(sc.get('bg_spec') or {}).get('setting_name')} | action={sc.get('action')} | "
                f"emo={sc.get('emotion')}: {dur:.2f}s"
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
            tags=story_data.get("yt_tags", ["malayalam animation", "malayalam story", "kerala stories", "malayalam shorts"]),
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
