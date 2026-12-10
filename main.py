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
Given a user's story idea or dialogue script in Malayalam/Manglish, convert it into a crisp, heartwarming, or funny 2D animated dialogue script (45 to 70 seconds total, 7 to 11 dialogue turns).

Allowed character roles ONLY: "boy", "girl", "teacher", "mother", "father", "grandpa", "friend", "narrator".
Allowed settings ONLY: "classroom", "home_living", "village_road", "bus_rain", "night_sky", "tea_shop".
Allowed emotions ONLY: "happy", "sad", "angry", "surprised", "scared", "neutral", "laughing".

Return STRICT JSON with this exact schema:
{
  "yt_title": "Catchy Malayalam + English SEO Title with #shorts (max 90 chars)",
  "yt_description": "Engaging Malayalam story summary + English summary + hashtags (#MalayalamAnimation #KeralaStories #MalayalamShorts #2DAnimation)",
  "yt_tags": ["malayalam animation", "malayalam cartoon", "kerala stories", "malayalam shorts", "moral story malayalam"],
  "scenes": [
    {
      "setting": "classroom",
      "left_character": "boy",
      "right_character": "teacher",
      "speaker": "teacher",
      "emotion": "surprised",
      "text": "അപ്പു, നിന്റെ ഹോംവർക്ക് ബുക്ക് എവിടെ?"
    }
  ]
}
Rules:
1. All dialogue "text" must be in natural, conversational Malayalam script (മലയാളം ലിപിയിൽ മാത്രം) so TTS pronounces it authentically.
2. Keep each dialogue line concise (8 to 18 words) for snappy cartoon pacing.
3. Ensure left_character and right_character stay consistent within the same scene.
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
        send_telegram("🎬 സ്ക്രിപ്റ്റ് വിശകലനം ചെയ്ത് 2D കാർട്ടൂൺ സീനുകൾ തയ്യാറാക്കുന്നു...")

        story_data = router.generate_json(
            prompt=f"Create the 2D cartoon dialogue script and YouTube SEO metadata for this input:\n\n{raw_input}",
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
            print(f"[Line {idx + 1}/{len(scenes)}] {sc.get('speaker')}: {dur:.2f}s")

        send_telegram("🎨 ശബ്ദം റെഡിയായി! 2D ആനിമേഷൻ വീഡിയോ റെൻഡർ ചെയ്യുന്നു...")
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
