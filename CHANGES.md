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

## Workflow
- Concurrency lock so two requests never run at once.
- Font check fails the job early if Noto Malayalam is missing.
- Timeout raised to 60 minutes so 2-minute videos can finish. Compile check runs before the real job.
- `tests/voice_check.py`: with your real key, writes one sample line per character voice to listen to.

## Not yet done (needs your decision or assets)
- Art quality: the procedural characters and sets cannot reach the illustrated look of the
  reference video. Supplying PNG character/background art, or adding Gemini image generation for
  backgrounds, is the next lever.
- Live API test: run `tests/voice_check.py` and one real `#dialogue` and `#explain` with a key.
- Renders longer than about 60 s were not run end to end in the sandbox (too slow for one call).
  Length handling was tested with the 24 s dialogue sample and the audio logic was tested up to 2 min.
