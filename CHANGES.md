# AniYtVdo v2: changes and usage

## Modes (send as the first words of the Telegram message)
- `#narration <story>`: narrator voice, characters on screen (story).
- `#dialogue <script>`: characters speak with their own voices.
- `#explain <topic>` (also `#fact`, `#how`): animated labelled diagram that explains a process.
  Example: `#explain petrol pump working`.
- No prefix: the model picks the mode.

## Length
- No forced length. The script decides the length: about 30 s for a short piece, up to ~2 min for
  a rich story or explanation. Scene count follows the content (about one per 6-10 s).
- The Telegram message reports the length. It only warns if the video is under 30 s or over
  3 minutes (YouTube Shorts' upper limit).

## Background music (mood-matched)
- Every scene has a mood: calm, happy, sad, tense, adventure, warm, curious, playful.
  The model picks it; if missing, it is inferred from the scene's emotion.
- Music changes with the scene, with a 0.9 s crossfade. Scene sound effects are kept.
- Without your files, music is generated: tempo, key, chords and instrument follow the mood.
- To use your own royalty-free tracks, put `assets/music/<mood>.mp3` (or .wav/.ogg/.m4a) in the
  project. Only use music you have the right to use on YouTube.

## Fixed
- Audio/video sync: every scene is padded to whole video frames (800 samples = 1/30 s), so the
  voice, lip-sync and BGM share one clock. Drift is gone.
- TTS emotion: the style instruction is sent to every TTS model.
- Removed story-specific content that leaked into every video ("12 + 5 = 17" on the board,
  a fixed Malayalam greeting in chat screens). Board text is now `bg_spec.board_text`.
- Advertised background presets (hospital, beach, forest, night_sky, bus_rain) now have artwork.
- Gemini: transient 429/503 errors are retried on the same model before failing over. Only
  real quota or missing-model errors disable a model. Rejected keys are skipped. Up to 10 keys.
- Model list checked against Google's published list. `gemini-3.6-flash` removed (not listed).
- YouTube upload retries transient HTTP and network errors.
- Empty scene text is dropped instead of crashing TTS.
- Missing Malayalam font fails with an install hint instead of drawing boxes.
- MP4 is web-optimised (`+faststart`) for instant mobile playback.

## Added
- `explainer_diagram.py`: diagram engine (boxes, pipes with moving flow, tanks that fill,
  rotating spinners, displays, cars, callouts, pulsing highlights, arrows). Each element appears
  at a set point in the narration. Camera moves between scenes.
- Close-up shot (`shot: "close"`) for emotional beats.
- Subtle skin highlight and eye glint for more life in the characters.
- `/help` in the Telegram webhook lists the modes.
- `tests/`: offline end-to-end runner with mock Gemini (no keys, no upload).
  `python tests/run_offline.py explainer` and `python tests/run_offline.py dialogue`.

## Dialogue quality (new)
- Every line is checked against its script with speech-to-text (faster-whisper, Malayalam). A failing
  line is regenerated up to 3 times and the best take is kept. Failing scenes are reported.
  Set `WHISPER_MODEL` (default small; `medium` is more accurate), `VOICE_QA_THRESHOLD` (default 0.95),
  `VOICE_QA_STRICT=1` to stop the run on a failure. A scene can carry `"asr"` with the exact expected transcript.
- Emotion and character colour per line (`prosody.py`): sad lines are lower and slower, surprised lines
  higher and quicker, grandpa lower than the girl, and so on. The shift is kept small.
- Final mix: voice compressed, music under it, loudness normalised to -14 LUFS.
- Music: bass pads quieter with an octave above, so they read on small speakers.

## Spoken-text fix (urgent, after your listening test)
- The TTS model was reading its own style instruction aloud ("Say the following in a natural, conversational
  Malayalam tone…") before every line. Cause: a prompt prefix added to every TTS call in the router.
  Now only the spoken words are sent. Emotion and character colour are applied afterwards by `prosody.py`.
- Stage directions in [ ], ( ) or { } and plain instruction prefixes ("Say the following…:") are removed
  before synthesis, so they can never be read out.
- Scene text that reads as a production note (camera, tone, scene, English-only description) is caught
  before rendering. The storyboard review asks for a spoken rewrite. If it still is a note, the scene is
  dropped and you are told, so it is never read aloud.
- Tests: `tests/test_tts_text.py` captures exactly what is sent to the TTS model, and checks the detector.
- Recommended: install `requirements-voice-qa.txt`. The transcript check would also have flagged the
  extra spoken words.

## Audio dynamics (new, after comparing with the reference)
- Measured the reference: about 14 dB between quiet and loud moments, quiet pauses near -36 dB,
  integrated loudness about -22 LUFS. Our old mix was nearly flat (2 dB swing, loudness range 0.4 LU),
  with the music a constant drone and no response to the voice.
- Music now ducks under speech (about 7 dB lower while someone speaks, back up in the pauses).
- Each mood has its own level: energetic moods (adventure, playful, happy) sit higher than emotional ones
  (sad, warm, calm), so the score has shape.
- Energetic moods get a kick on the beat and a louder hi-hat. Melodic plucks have partials (less thin).
- Voice compression is gentler (ratio 2, was 3) so dynamics survive.
- Master is loudness-normalised to -15 LUFS with a -3 dBTP ceiling. (The earlier -14 target with a -1.5 dBTP
  ceiling let AAC overshoot to about -0.8 dBFS.)
- Limits: a test voice has few pauses, so the measured loudness range stays small (0.5 to 2.3 LU). The
  reference's wide range comes from a composed score with quiet emotional passages and energetic peaks.
  The procedural music cannot reproduce that. Supplying royalty-free energetic and emotional tracks in
  assets/music is the practical way to match it.

## Story-to-picture fixes (new, after the failed video)
- Root cause of the duplicated child: a character id the script did not define fell back to a generic
  boy, and group scenes copied the left character. Now each undefined id gets its own distinct character
  (`auto_char_spec`), and two characters can never share the same look.
- Umbrella, book and bag are now drawn. An umbrella is held over the speaker's head (prop_state "overhead").
  Before this, a mentioned umbrella was silently not drawn.
- Storyboard check before rendering (`storyboard_problems`): undefined ids, objects mentioned in the text
  but missing from the scene, rain mentioned on a dry set, and runs of identical scenes.
  Local fixes apply automatically. Problems that need judgement go to one Gemini revision, which is only
  accepted if it is valid and removes the problem.
- The script prompt now requires every id to be in character_cast, names the props that exist, and asks
  that the same person keeps the same id.
- Tests: `tests/test_storyboard.py` reproduces the reported failures (undefined id, missing umbrella,
  rain on a dry road, repeated scenes, identical characters) and checks each is fixed.

## Graphics and layout (new)
- Shorts safe zone: YouTube draws the channel name, title and description over the bottom of a Short,
  so the subscribe card moved from the bottom to the top (y 300-640). Explainer captions moved from the
  bottom to the top (under the hook banner, y 250-450). The diagram camera was re-centred to match.
- Characters: rounded shoulders with side shading (was a sharp trapezoid), a shorter wider neck,
  fuller thighs and calves, and long hair as side locks that no longer read as a beard.
- Palm trees: tapered, drooping fronds instead of thick sticks.
- Ambient sparkles reduced (fewer and smaller) so they read as light, not noise.

## Checks (new)
- `tests/test_voice_qa.py`: similarity, retry-until-pass, keep-best. Run with `python tests/test_voice_qa.py`.
- `tests/qa_video.py out.mp4`: size, A/V sync, loudness, true peak, blank frames.
- `requirements-voice-qa.txt` (faster-whisper) is installed by the workflow; the run continues without it.
- See `REFERENCE_NOTES.md` for what was taken from the lemo-opuscar reference and what was not.

## Workflow
- Concurrency lock so two requests never run at once.
- Font check fails the job early if Noto Malayalam is missing.
- Timeout raised to 60 minutes so 2-minute videos can finish. Compile check runs before the real job.
- `tests/voice_check.py`: with your real key, writes one sample line per character voice to listen to.

## Known limits (read before judging a video)
- The story-to-picture match depends on the Gemini script. The local checks catch missing characters,
  props and repeats, but they cannot tell whether a scene truly fits the story. The review pass helps,
  it does not guarantee it. Test with your real script and check each scene.
- Characters and props are still drawn by code, so they are simpler than illustrated art.

## Not yet done (needs your decision or assets)
- Animation polish: characters are still procedural. Anticipation/follow-through, the four camera moves,
  and close-ups filling a third of the frame are director rules we have not built in yet.
- Mouth shapes: lip sync uses loudness only. Brightness-based mouth shapes are the next step.
- Art quality: the procedural characters and sets cannot reach the illustrated look of the
  reference video. Supplying PNG character/background art, or adding Gemini image generation for
  backgrounds, is the next lever.
- Live API test: run `tests/voice_check.py` and one real `#dialogue` and `#explain` with a key.
- Renders longer than about 60 s were not run end to end in the sandbox (too slow for one call).
  Length handling was tested with the 24 s dialogue sample and the audio logic was tested up to 2 min.
