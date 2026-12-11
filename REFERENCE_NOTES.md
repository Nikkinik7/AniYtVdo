# What we took from the lemo-opuscar reference, and what we did not

The reference (lemo-opuscar) is a library of 99 animation styles, each with a demo film made in code.
Its code is under a LemoLab licence (see its LICENSE). We used its ideas and wrote our own code.
Before copying any of its files, check that licence.

## Taken (implemented and tested here)
- Speech check of every dialogue line (its `asr_check.py`): our `voice_qa.py` transcribes each line
  with faster-whisper and compares it with the script word by word. A line that fails is regenerated
  (up to 3 takes), and the best take is kept. Failing scenes are reported in Telegram.
  Set VOICE_QA_STRICT=1 to stop the run instead.
- Word timestamps from that check are saved per line (for lip sync and subtitles later).
- Voice colour per line (its `voice.py` idea): `prosody.py` shifts pitch and tempo by emotion and by
  character role. Tested: pitch within 0.1 Hz, duration within about 1%.
- Voice compression and loudness normalisation (its master: about -14 LUFS, true peak limited):
  the final mix now uses a compressor on the voice and loudnorm to -14 LUFS, -1.5 dBTP.
  Measured: -14.0 LUFS.
- Low-end balance of the procedural music (its music guide): bass pads are quieter, with an octave
  above for small speakers. Measured bass share per mood is now 0-23 %, previously up to 36 %.
- Automated review of the final file (its review loop): `tests/qa_video.py` checks size, A/V sync,
  loudness, true peak and blank frames.

## Not taken (and why)
- The headless-browser picture renderer and its three.js 3D pipeline. It would replace our PIL renderer,
  a large change, and needs a GPU for the 3D styles. This is the likely route to a higher animation
  standard (see the next steps in CHANGES.md).
- Kokoro offline voices. They do not speak Malayalam. Gemini TTS stays the voice engine.
- The 99 style demos and their assets (their licences, and they are not Malayalam-specific).

## Animation: what is still missing
The character art is procedural, so it cannot match the reference's illustrated look.
The reference's director rules we have not applied yet: anticipation and follow-through on actions,
subjects filling a third of the frame at key moments, and at least four distinct camera moves per film.
