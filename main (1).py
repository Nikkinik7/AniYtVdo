import os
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


SCRIPT_SYSTEM_PROMPT = """
You are a master Malayalam 2D animated short-story writer and YouTube Shorts director.
Given a user's story idea or dialogue script in Malayalam/Manglish, convert it into a lively, expressive 2D animated dialogue script (45 to 70 seconds total, 7 to 11 dialogue turns).

Allowed character roles ONLY: "boy", "girl", "teacher", "mother", "father", "grandpa", "friend", "narrator".
Allowed settings ONLY: "classroom", "home_living", "village_road", "bus_rain", "night_sky", "tea_shop".
Allowed emotions ONLY: "happy", "sad", "angry", "surprised", "scared", "neutral", "laughing".
Allowed actions ONLY: "idle", "talk_gesture", "point_ground", "bend_pickup", "show_item", "give_item", "pocket_pull", "think", "celebrate".
Allowed props ONLY: "none", "coin", "book", "snack", "gift", "flower".
Allowed prop_state ONLY: "none", "ground", "speaker_hand", "pocket_to_hand", "transfer".
Allowed shot ONLY: "full_body", "medium".

Return STRICT JSON with this exact schema:
{
  "yt_title": "Catchy Malayalam + English SEO Title with #shorts (max 90 chars)",
  "yt_description": "Engaging Malayalam story summary + English summary + hashtags (#MalayalamAnimation #KeralaStories #MalayalamShorts #2DAnimation)",
  "yt_tags": ["malayalam animation", "malayalam cartoon", "kerala stories", "malayalam shorts", "moral story malayalam"],
  "scenes": [
    {
      "setting": "village_road",
      "left_character": "boy",
      "right_character": "friend",
      "speaker": "friend",
      "emotion": "surprised",
      "shot": "full_body",
      "action": "point_ground",
      "prop": "coin",
      "prop_state": "ground",
      "text": "എന്താടാ വഴിയിൽ വീണുകിടക്കുന്നത്? അതൊരു ഒരു രൂപ നാണയമല്ലേ?"
    }
  ]
}
Rules:
1. All dialogue "text" must be in natural, conversational Malayalam script (മലയാളം ലിപിയിൽ മാത്രം) so TTS pronounces it authentically.
2. Keep each dialogue line concise (8 to 18 words) for snappy cartoon pacing.
3. Match "action", "prop", "prop_state", and "shot" to the exact physical action in the dialogue:
   - If someone spots an item on the ground/road: shot="full_body", action="point_ground", prop="coin" (or relevant prop), prop_state="ground".
   - If someone bends down to pick up the item: shot="full_body", action="bend_pickup", prop="coin", prop_state="ground".
   - If someone shows/holds an item in hand: shot="full_body", action="show_item", prop="coin", prop_state="speaker_hand".
   - If someone pulls an item out of their pocket: shot="full_body", action="pocket_pull", prop="coin", prop_state="pocket_to_hand".
   - If someone hands/gives an item to the other character: shot="full_body", action="give_item", prop="coin", prop_state="transfer".
   - For pure conversation without physical props, vary between shot="full_body" and shot="medium" with action="talk_gesture", "think", or "celebrate".
4. Ensure left_character and right_character stay consistent within the same scene.
"""


def main():
    raw_input = os.getenv("STORY_SCRIPT", "").strip()
    if not raw_input:
        send_telegram("❌ സ്ക്രിപ്റ്റ് ലഭിച്ചില്ല. ദയവായി കഥയോ സംഭാഷണമോ ടെലിഗ്രാമിൽ അയക്കുക.")
        sys.exit(1)

    temp_dir = "build_temp"
    out_dir = "output"
    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    final_video = os.path.join(out_dir, "cartoon_short.mp4")

    try:
        router = GeminiMultiRouter()
        send_telegram("🎬 സ്ക്രിപ്റ്റ് വിശകലനം ചെയ്ത് Full-Body 2D കാർട്ടൂൺ സീനുകൾ തയ്യാറാക്കുന്നു...")

        story_data = router.generate_json(
            prompt=f"Create the 2D cartoon dialogue script with full-body actions, props, and YouTube SEO metadata for this input:\n\n{raw_input}",
            system_instruction=SCRIPT_SYSTEM_PROMPT,
        )

        scenes = story_data.get("scenes", [])
        if not scenes:
            raise RuntimeError("Gemini returned empty scenes list.")

        print(f"[Pipeline] Total scenes: {len(scenes)}")
        for idx, sc in enumerate(scenes):
            wav_path = os.path.join(temp_dir, f"line_{idx:02d}.wav")
            dur = router.synthesize_line(
                text=sc["text"],
                role=sc.get("speaker", "boy"),
                emotion=sc.get("emotion", "neutral"),
                output_wav_path=wav_path,
            )
            sc["wav_path"] = wav_path
            sc["duration"] = dur
            print(f"[Line {idx + 1}/{len(scenes)}] {sc.get('speaker')} ({sc.get('action')}): {dur:.2f}s")

        send_telegram("🎨 ശബ്ദം റെഡിയായി! Full-Body ആനിമേഷൻ വീഡിയോ റെൻഡർ ചെയ്യുന്നു...")
        render_cartoon_video(scenes=scenes, temp_dir=temp_dir, output_mp4=final_video)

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
            f"✅ വീഡിയോ YouTube-ൽ അപ്‌ലോഡ് ചെയ്തു!\n\n"
            f"🔗 ലിങ്ക്: {yt_url}\n"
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
