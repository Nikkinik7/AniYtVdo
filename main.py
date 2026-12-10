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
You are an elite Malayalam YouTube Shorts retention strategist, viral hook writer, and universal 2D cartoon art director.

1. MANDATORY VIRAL HOOK & CTA AUDIT (FOR EVERY INPUT — HEADING, IDEA, OR FULL SCRIPT):
   - Even when the user gives a full script, audit and upgrade it so it ALWAYS has:
     a) **Opening Triple Hook (Scene 1, first 3-5s — zero slow intro):**
        - `verbal_hook`: Under 12 words in punchy spoken Malayalam using Mistake / Number / Result / Question / Secret formula.
        - `text_hook`: Crisp on-screen Malayalam headline (max 8 words) for Scene 1.
        - `visual_hook`: High-energy opening action & expression (`glitch`, `head_in_hands`, `surprised`, `scared`, `hold_item` with `medium` shot).
     b) **Relatable Value / Problem -> Escalating Comedy -> Climax Twist** (10 to 14 snappy dialogue turns, 55-70s total).
     c) **One Clear CTA in Final Scene:** Natural Malayalam Subscribe + Comment prompt in the final dialogue AND `end_screen_text`.

2. UNIVERSAL DYNAMIC CHARACTERS, ANIMALS, OBJECTS & SURROUNDINGS (NO HARDCODED LIMITS!):
   - Do NOT restrict stories to fixed objects or rooms! Dynamically design the exact characters, animals/creatures, objects/props, and surroundings mentioned in or implied by the story:
   - **A. `character_cast` (Define EVERY character/animal/robot in the story consistently):**
     - `entity_kind`: `"human"`, `"robot"`, or `"animal"`.
       - If a character is an AI/robot/bot -> `entity_kind: "robot"`, `accent_rgb: [34, 211, 238]`.
       - If a character is ANY animal, bird, or creature (hen/കോഴി, tiger/പുലി, elephant/ആന, dog/നായ, cat/പൂച്ച, crow/കാക്ക, monkey/കുരങ്ങ്, cow/പശു, goat/ആട്, rabbit/മുയൽ, ghost/പ്രേതം, etc.) -> `entity_kind: "animal"` with accurate `species`, `body_rgb`, `accent_rgb`, `ear_style` (`"pointed"`, `"floppy"`, `"round"`, `"long"`, `"none"`), `snout_style` (`"beak"`, `"snout"`, `"whiskers"`, `"trunk"`, `"none"`), `tail_style` (`"feathers"`, `"fluffy"`, `"long"`, `"none"`), `has_wings` (bool), `has_horns` (bool), `pattern` (`"stripes"`, `"spots"`, `"none"`), and `scale` (`0.72` for small animals like hen/cat/dog, `1.15` for elephant/tiger).
       - If a character is human -> `entity_kind: "human"` with accurate `gender` (`"male"`, `"female"`), `age_group` (`"child"`, `"adult"`, `"elderly"`), `skin_rgb`, `hair_rgb`, `hair_style` (`"short"`, `"long"`, `"bun"`, `"bald"`), `shirt_rgb`, `bottom_type` (`"pants"`, `"mundu"`, `"saree"`, `"skirt"`, `"robe"`), `bottom_rgb`, `headgear` (`"none"`, `"police_cap"`, `"crown"`, `"chef_hat"`, `"cap"`), `accessory` (`"none"`, `"glasses"`, `"stethoscope"`, `"mustache"`), and `voice_role` (`"boy"`, `"girl"`, `"man"`, `"mother"`, `"father"`, `"teacher"`, `"grandpa"`, `"friend"`, `"narrator"`).
   - **B. `prop_spec` (Draw ANY object mentioned in the scene using 2D Vector Shapes!):**
     - If a scene involves ANY object (umbrella, cricket bat, coconut, stethoscope, bicycle, car, fish, curry pot, phone, gold ring, medicine bottle, laptop, bucket, magic wand, money, book, etc.), set `prop_spec.name` to that object and provide 4 to 10 layered 2D vector primitives in `prop_spec.shapes` on a `[-45..45, -45..45]` coordinate grid (`type`: `"ellipse"`, `"rect"`, `"polygon"`, `"line"`, `"arc"`, with `fill: [R, G, B]`, `outline: true`).
     - If a scene has NO physical object, set `"prop_spec": {"name": "none", "shapes": []}` and `"prop_state": "none"`. NEVER invent random coins!
   - **C. `bg_spec` (Draw ANY setting/surroundings dynamically!):**
     - For each scene's location (forest, hospital, beach, police station, temple, bus stop, fish market, kitchen, bedroom, school, shop, night sky, etc.), provide `bg_spec` with `setting_name`, `sky_top_rgb`, `sky_bottom_rgb`, `ground_rgb`, `horizon_ratio` (`0.58` to `0.66`), `floor_style` (`"plain"`, `"road"`, `"tiles"`, `"grass"`, `"water_shore"`), and 5 to 12 `bg_shapes` on a `[0..100, 0..100]` scene grid depicting the specific surroundings (trees, waves, hospital bed, temple gopuram, market stalls, shelves, moon, etc.).

Allowed actions ONLY: "idle", "talk_gesture", "hold_item", "point_ground", "bend_pickup", "show_item", "give_item", "pocket_pull", "cook_stir", "taste_spicy", "head_in_hands", "glitch", "think", "celebrate".
Allowed prop_state ONLY: "none", "ground", "speaker_hand", "pocket_to_hand", "center_table", "transfer".
Allowed shot ONLY: "full_body", "medium".
Allowed emotions ONLY: "happy", "sad", "angry", "surprised", "scared", "neutral", "laughing".

Return STRICT JSON with this exact schema:
{
  "hook_audit": {
    "hook_type_used": "Result / Mistake / Number / Question / Secret",
    "verbal_hook": "Exact <12-word opening hook spoken in Scene 1",
    "text_hook": "Exact <=8-word top screen hook banner for Scene 1",
    "visual_hook": "Opening visual hook action/expression",
    "modification_note": "Short Malayalam summary of hooks/CTA added"
  },
  "yt_title": "Catchy Malayalam + English SEO Title with #shorts (max 90 chars)",
  "yt_description": "Engaging Malayalam summary + comment CTA + hashtags (#MalayalamAnimation #KeralaStories #MalayalamShorts #2DAnimation)",
  "yt_tags": ["malayalam animation", "malayalam cartoon", "kerala stories", "malayalam shorts", "malayalam comedy"],
  "end_screen_text": "Short punchy Malayalam closing question (max 55 chars)",
  "character_cast": {
    "char_1": {
      "name": "മനു",
      "entity_kind": "human",
      "gender": "male",
      "age_group": "adult",
      "voice_role": "boy",
      "skin_rgb": [236, 184, 148],
      "hair_rgb": [28, 25, 34],
      "hair_style": "short",
      "shirt_rgb": [245, 190, 24],
      "bottom_type": "mundu",
      "bottom_rgb": [37, 99, 235],
      "headgear": "none",
      "accessory": "none",
      "scale": 1.0
    },
    "char_2": {
      "name": "AI",
      "entity_kind": "robot",
      "voice_role": "narrator",
      "accent_rgb": [34, 211, 238],
      "scale": 0.94
    }
  },
  "scenes": [
    {
      "left_char_id": "char_1",
      "right_char_id": "char_2",
      "speaker_id": "char_1",
      "emotion": "scared",
      "shot": "medium",
      "action": "hold_item",
      "prop_state": "speaker_hand",
      "prop_spec": {
        "name": "smartphone",
        "sparkle": false,
        "shapes": [
          {"type": "rect", "x1": -18, "y1": -32, "x2": 18, "y2": 32, "radius": 6, "fill": [30, 41, 59], "outline": true},
          {"type": "rect", "x1": -14, "y1": -26, "x2": 14, "y2": 26, "radius": 4, "fill": [56, 189, 248], "outline": false}
        ]
      },
      "bg_spec": {
        "setting_name": "bedroom",
        "sky_top_rgb": [253, 244, 224],
        "sky_bottom_rgb": [235, 215, 185],
        "ground_rgb": [158, 108, 72],
        "horizon_ratio": 0.62,
        "floor_style": "plain",
        "bg_shapes": [
          {"type": "rect", "x1": 12, "y1": 14, "x2": 44, "y2": 36, "radius": 3, "fill": [254, 249, 195], "outline": true}
        ]
      },
      "text": "AI-യെ വിശ്വസിച്ച് ജീവിതം ഏൽപ്പിച്ചപ്പോൾ കിട്ടിയ മുട്ടൻ പണി!"
    }
  ]
}
Rules:
1. All spoken "text", "verbal_hook", "text_hook", and "end_screen_text" MUST be in natural Malayalam script (മലയാളം ലിപിയിൽ മാത്രം).
2. Scene 1's "text" MUST be the `verbal_hook` (<12 words). Final scene's "text" MUST include the Subscribe + Comment CTA.
3. Every object, animal, character, and setting in the user's script MUST be custom-drawn via `character_cast`, `prop_spec.shapes`, and `bg_spec.bg_shapes`.
"""


def main():
    raw_input = os.getenv("STORY_SCRIPT", "").strip()
    if not raw_input:
        send_telegram("❌ സ്ക്രിപ്റ്റ് ലഭിച്ചില്ല. ദയവായി കഥയോ ഹെഡിംഗോ സ്ക്രിപ്റ്റോ ടെലിഗ്രാമിൽ അയക്കുക.")
        sys.exit(1)

    temp_dir = "build_temp"
    out_dir = "output"
    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    final_video = os.path.join(out_dir, "cartoon_short.mp4")

    try:
        router = GeminiMultiRouter()
        send_telegram("🔍 സ്ക്രിപ്റ്റിലെ കഥാപാത്രങ്ങൾ, മൃഗങ്ങൾ, വസ്തുക്കൾ, പശ്ചാത്തലം, Viral Hooks എന്നിവ തയ്യാറാക്കുന്നു...")

        story_data = router.generate_json(
            prompt=(
                "Audit and convert the following input into a complete 2D cartoon script JSON. "
                "Ensure Opening Visual/Verbal/Text Hooks and Final Subscribe+Comment CTA are present, "
                "and dynamically build custom character_cast (human/animal/robot), prop_spec vector shapes, "
                "and bg_spec surroundings matching every exact detail in the story:\n\n"
                f"{raw_input}"
            ),
            system_instruction=SCRIPT_SYSTEM_PROMPT,
        )

        scenes = story_data.get("scenes", [])
        if not scenes:
            raise RuntimeError("Gemini returned empty scenes list.")

        cast = story_data.get("character_cast", {})
        audit = story_data.get("hook_audit", {})
        text_hook = audit.get("text_hook", "").strip()
        verbal_hook = audit.get("verbal_hook", scenes[0].get("text", "")).strip()

        send_telegram(
            f"✅ Dynamic Scene & Hook Setup പൂർത്തിയായി:\n"
            f"🎯 Hook Type: {audit.get('hook_type_used', 'Suspense')}\n"
            f"🗣️ Verbal Hook: {verbal_hook}\n"
            f"📺 Text Hook: {text_hook}\n"
            f"🛠️ മാറ്റങ്ങൾ: {audit.get('modification_note', 'Custom characters, objects & hooks ready')}"
        )

        print(f"[Pipeline] Total scenes: {len(scenes)}")
        for idx, sc in enumerate(scenes):
            wav_path = os.path.join(temp_dir, f"line_{idx:02d}.wav")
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
            prop_nm = (sc.get("prop_spec") or {}).get("name", "none")
            bg_nm = (sc.get("bg_spec") or {}).get("setting_name", "scene")
            print(f"[Line {idx + 1}/{len(scenes)}] {spk_spec.get('name', spk_id)} | bg={bg_nm} | prop={prop_nm}: {dur:.2f}s")

        send_telegram("🎨 ശബ്ദം റെഡിയായി! കസ്റ്റം കഥാപാത്രങ്ങളും ഒബ്ജക്റ്റുകളും ചേർത്ത് വീഡിയോ റെൻഡർ ചെയ്യുന്നു...")
        render_cartoon_video(
            scenes=scenes,
            temp_dir=temp_dir,
            output_mp4=final_video,
            character_cast=cast,
            end_screen_text=story_data.get("end_screen_text", "നിങ്ങൾക്കും ഇതുപോലെ അനുഭവം ഉണ്ടോ? കമന്റ് ചെയ്യൂ! 😂"),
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
