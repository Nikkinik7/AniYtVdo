"""
Test fixtures for the offline pipeline run.
Every number and text here is an example. Real videos come from Gemini.
"""
import wave
import numpy as np


# ------------------------------------------------------------------ mock Gemini
def _make_speechlike_wav(path: str, seconds: float, seed: int, sr: int = 24000):
    """Voice-like test signal: a pitched base, syllable-rate amplitude bursts, a little noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 170 + 25 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    voiced = np.sin(phase) + 0.4 * np.sin(2 * phase) + 0.2 * np.sin(3 * phase)
    syll = np.clip(np.sin(2 * np.pi * 3.2 * t) * 1.4, 0, 1)  # ~3 syllables/second
    noise = rng.normal(0, 0.05, len(t))
    sig = (voiced * syll + noise) * 0.35
    # quiet lead-in and tail, as real TTS usually has
    fade = np.ones(len(t))
    edge = int(0.08 * sr)
    fade[:edge] = np.linspace(0, 1, edge)
    fade[-edge:] = np.linspace(1, 0, edge)
    pcm = (np.clip(sig * fade, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


class MockRouter:
    """Drop-in replacement for GeminiMultiRouter. No network, no keys."""

    def __init__(self, story_json: dict, sec_per_word: float = 0.42):
        self._story = story_json
        self.sec_per_word = sec_per_word
        self.calls = []
        self.stats = {"tts_used": {"mock:speechlike"}, "text_used": {"mock:fixture"}}

    def generate_json(self, prompt: str, system_instruction: str = ""):
        self.calls.append(("text", prompt[:80]))
        import copy
        return copy.deepcopy(self._story)

    def synthesize_line(self, text: str, role: str, emotion: str, output_wav_path: str) -> float:
        words = max(1, len(text.split()))
        seconds = max(1.0, words * self.sec_per_word + 0.25)
        _make_speechlike_wav(output_wav_path, seconds, seed=len(text))
        self.calls.append(("tts", role, emotion, text[:30]))
        with wave.open(output_wav_path, "rb") as w:
            return w.getnframes() / float(w.getframerate())


# ------------------------------------------------------------------ EXPLAINER: petrol pump
def _ground(extra_t=0.0):
    return [
        {"type": "box", "x": 0, "y": 64, "w": 100, "h": 36, "radius": 0, "fill": "#C5E1A5",
         "outline_w": 0, "t": 0.0},
        {"type": "box", "x": 0, "y": 84, "w": 100, "h": 9, "radius": 0, "fill": "#90A4AE",
         "outline_w": 0, "t": 0.0},
    ]


def _soil():
    return {"type": "box", "x": 6, "y": 71, "w": 40, "h": 24, "radius": 2, "fill": "#BCAAA4",
            "outline_w": 0, "t": 0.0}


def _tank(level_from=0.8, level_to=0.8, t=0.0):
    return {"type": "tank", "x": 12, "y": 74, "w": 28, "h": 16, "level_from": level_from,
            "level_to": level_to, "liquid": "#FFD54F", "container": "#CFD8DC", "outline": "#546E7A",
            "t": t}


def _dispenser(t=0.0):
    return {"type": "box", "x": 40, "y": 30, "w": 20, "h": 34, "radius": 3, "fill": "#FFFFFF",
            "outline": "#37474F", "outline_w": 4, "t": t}


def _pipe_a(t=0.2):
    return {"type": "pipe", "points": [[26, 74], [26, 60], [41, 60]], "width": 1.1, "color": "#78909C",
            "flow": {"color": "#FFD54F", "count": 6, "speed": 0.45}, "t": t}


def petrol_pump_story():
    scenes = []

    def add(text, camera, elements, emotion="neutral"):
        scenes.append({"text": text, "emotion": emotion, "camera": camera, "elements": elements})

    add("നമ്മൾ പെട്രോൾ പമ്പിൽ നിന്ന് വാങ്ങുന്ന പെട്രോൾ വണ്ടിയിൽ എത്തുന്നത് എങ്ങനെയെന്ന് നോക്കാം.",
        {"x": 50, "y": 44, "zoom": 0.85},
        _ground() + [
            _soil(), _tank(t=0.05),
            _dispenser(t=0.05),
            {"type": "box", "x": 44, "y": 36, "w": 12, "h": 6, "radius": 1, "fill": "#0F172A",
             "outline": None, "outline_w": 0, "t": 0.0},
            {"type": "display", "x": 44, "y": 36, "w": 12, "h": 6, "text": "0.00", "color": "#4ADE80", "t": 0.3},
            {"type": "callout", "x": 60, "y": 44, "to_x": 80, "to_y": 42, "text": "വിതരണ യന്ത്രം",
             "size": 3.0, "w": 28, "t": 0.5},
            {"type": "callout", "x": 40, "y": 82, "to_x": 56, "to_y": 80, "text": "ഭൂഗർഭ ടാങ്ക്",
             "size": 3.0, "w": 28, "t": 0.6},
        ])

    add("പെട്രോൾ ആദ്യം സൂക്ഷിക്കുന്നത് റോഡിനടിയിലുള്ള ഒരു വലിയ ഭൂഗർഭ ടാങ്കിലാണ്.",
        {"x": 26, "y": 80, "zoom": 1.9},
        _ground() + [_soil(), _tank(t=0.0),
                     {"type": "callout", "x": 26, "y": 70, "to_x": 12, "to_y": 72,
                      "text": "പെട്രോൾ സംഭരണം", "size": 3.2, "w": 30, "t": 0.45}])

    add("ടാങ്കിനുള്ളിലെ പമ്പ് കറങ്ങുമ്പോൾ പെട്രോൾ പൈപ്പിലൂടെ മുകളിലേക്ക് ഒഴുകുന്നു.",
        {"x": 34, "y": 60, "zoom": 1.5},
        _ground() + [_soil(), _tank(t=0.0),
                     {"type": "spinner", "x": 26, "y": 80, "r": 3.2, "teeth": 9, "speed": 0.9,
                      "color": "#607D8B", "t": 0.0},
                     _pipe_a(t=0.1),
                     {"type": "highlight", "x": 26, "y": 80, "r": 5.0, "color": "#EF4444", "t": 0.3},
                     {"type": "callout", "x": 26, "y": 80, "to_x": 24, "to_y": 50,
                      "text": "മോട്ടോർ പമ്പ്", "size": 3.0, "w": 28, "t": 0.35}])

    add("പെട്രോൾ പമ്പിന്റെ ഉള്ളിലെ മീറ്റർ ഓരോ തുള്ളി പെട്രോളും കൃത്യമായി അളക്കുന്നു.",
        {"x": 50, "y": 48, "zoom": 1.7},
        _ground() + [_dispenser(t=0.0),
                     {"type": "display", "x": 44, "y": 36, "w": 12, "h": 6, "text": "12.35", "color": "#4ADE80",
                      "t": 0.0},
                     {"type": "box", "x": 44, "y": 50, "w": 12, "h": 8, "radius": 2, "fill": "#B0BEC5",
                      "outline": "#455A64", "outline_w": 3, "label": "മീറ്റർ", "label_size": 3.0, "t": 0.1},
                     _pipe_a(t=0.0),
                     {"type": "pipe", "points": [[41, 60], [44, 58]], "width": 1.1, "color": "#78909C",
                      "flow": {"color": "#FFD54F", "count": 3, "speed": 0.5}, "t": 0.1},
                     {"type": "pipe", "points": [[56, 54], [60, 58]], "width": 1.1, "color": "#78909C",
                      "flow": {"color": "#FFD54F", "count": 3, "speed": 0.5}, "t": 0.2},
                     {"type": "callout", "x": 50, "y": 50, "to_x": 78, "to_y": 42,
                      "text": "അളവ് രേഖപ്പെടുത്തുന്നു", "size": 3.0, "w": 34, "t": 0.45}])

    add("നോസിലിലൂടെ പെട്രോൾ നമ്മുടെ വണ്ടിയുടെ ടാങ്കിലേക്ക് നിറഞ്ഞു വരുന്നു.",
        {"x": 68, "y": 70, "zoom": 1.4},
        _ground() + [_dispenser(t=0.0),
                     {"type": "pipe", "points": [[60, 58], [66, 62], [70, 74]], "width": 1.2, "color": "#546E7A",
                      "flow": {"color": "#FFD54F", "count": 7, "speed": 0.5}, "t": 0.0},
                     {"type": "box", "x": 66, "y": 58, "w": 4, "h": 6, "radius": 1, "fill": "#D32F2F",
                      "outline_w": 0, "t": 0.1},
                     {"type": "car", "x": 60, "y": 76, "w": 36, "color": "#EF4444", "t": 0.1},
                     {"type": "tank", "x": 66, "y": 83, "w": 12, "h": 6, "level_from": 0.1, "level_to": 0.75,
                      "liquid": "#FFD54F", "container": "#E2E8F0", "outline": "#334155", "t": 0.15},
                     {"type": "callout", "x": 78, "y": 84, "to_x": 88, "to_y": 62, "text": "നമ്മുടെ വണ്ടി",
                      "size": 3.0, "w": 24, "t": 0.5}])

    add("ടാങ്ക് നിറഞ്ഞാൽ നോസിൽ താനേ അടയും. ഇതിനെ ഓട്ടോ കട്ട് ഓഫ് എന്ന് പറയുന്നു.",
        {"x": 66, "y": 62, "zoom": 2.0},
        _ground() + [_dispenser(t=0.0),
                     {"type": "box", "x": 66, "y": 58, "w": 4, "h": 6, "radius": 1, "fill": "#D32F2F",
                      "outline_w": 0, "t": 0.0},
                     {"type": "car", "x": 60, "y": 76, "w": 36, "color": "#EF4444", "t": 0.0},
                     {"type": "tank", "x": 66, "y": 83, "w": 12, "h": 6, "level_from": 0.75, "level_to": 1.0,
                      "liquid": "#FFD54F", "container": "#E2E8F0", "outline": "#334155", "t": 0.0},
                     {"type": "highlight", "x": 68, "y": 61, "r": 4.5, "color": "#EF4444", "t": 0.25},
                     {"type": "callout", "x": 68, "y": 61, "to_x": 84, "to_y": 40,
                      "text": "ഓട്ടോ കട്ട് ഓഫ്", "size": 3.2, "w": 30, "t": 0.3}])

    labels = ["ടാങ്ക്", "പമ്പ്", "മീറ്റർ", "നോസിൽ", "വണ്ടി"]
    xs = [2, 21, 40, 59, 78]
    flow_els = []
    for i, (x, lab) in enumerate(zip(xs, labels)):
        flow_els.append({"type": "box", "x": x, "y": 30, "w": 15, "h": 14, "radius": 3,
                         "fill": "#E3F2FD", "outline": "#1E88E5", "outline_w": 3,
                         "label": lab, "label_size": 3.2, "t": 0.05 + 0.15 * i})
        if i < len(xs) - 1:
            flow_els.append({"type": "arrow", "points": [[x + 15.5, 37], [xs[i + 1] - 0.5, 37]],
                             "color": "#1E88E5", "width": 0.5, "t": 0.12 + 0.15 * i})
    add("ടാങ്ക്, പമ്പ്, മീറ്റർ, നോസിൽ, വണ്ടി. ഇതാണ് പെട്രോളിന്റെ ഒരു യാത്ര.",
        {"x": 50, "y": 40, "zoom": 1.0},
        _ground() + flow_els)

    add("ഇനി പെട്രോൾ പമ്പിൽ പോകുമ്പോൾ ഈ യാത്ര ഓർമ്മിക്കൂ. ഇഷ്ടപ്പെട്ടെങ്കിൽ സബ്സ്ക്രൈബ് ചെയ്യൂ!",
        {"x": 50, "y": 45, "zoom": 1.0},
        _ground() + [
            {"type": "text", "x": 50, "y": 34, "text": "ഇനി നിങ്ങൾക്ക് അറിയാം!", "size": 6.5,
             "color": "#0F172A", "w": 90, "t": 0.05},
            {"type": "highlight", "x": 50, "y": 52, "r": 9, "color": "#22C55E", "t": 0.2},
        ])

    return {
        "story_mode": "EXPLAINER",
        "hook_audit": {
            "hook_type_used": "Question",
            "verbal_hook": "നിറയ്ക്കുന്ന പെട്രോൾ എവിടെ നിന്ന് വരുന്നു?",
            "text_hook": "പെട്രോൾ വണ്ടിയിൽ എത്തുന്നത് ഇങ്ങനെ!",
            "visual_hook": "Pump dispenser and underground tank diagram",
            "modification_note": "Explainer, process order",
        },
        "yt_title": "പെട്രോൾ പമ്പ് എങ്ങനെ പ്രവർത്തിക്കുന്നു? #shorts",
        "yt_description": "പെട്രോൾ പമ്പിലെ പെട്രോൾ വണ്ടിയിൽ എത്തുന്ന വഴി. #MalayalamShorts #Malayalam #Shorts",
        "yt_tags": ["malayalam shorts", "petrol pump", "how it works", "malayalam facts"],
        "end_screen_text": "പെട്രോൾ എവിടെ നിന്ന് വരുന്നു എന്ന് കമന്റ് ചെയ്യൂ",
        "character_cast": {},
        "scenes": scenes,
    }


# ------------------------------------------------------------------ STORY: dialogue
def family_story():
    cast = {
        "char_1": {"name": "അമ്മ", "entity_kind": "human", "gender": "female", "age_group": "adult",
                   "voice_role": "mother", "skin_rgb": [180, 120, 80], "hair_rgb": [26, 24, 32],
                   "hair_style": "long", "shirt_rgb": [238, 80, 80], "bottom_type": "saree",
                   "bottom_rgb": [120, 20, 40], "scale": 1.0},
        "char_2": {"name": "മകൻ", "entity_kind": "human", "gender": "male", "age_group": "child",
                   "voice_role": "boy", "skin_rgb": [234, 180, 146], "hair_rgb": [26, 24, 32],
                   "hair_style": "wavy", "shirt_rgb": [46, 125, 238], "bottom_type": "pants",
                   "bottom_rgb": [36, 52, 84], "scale": 0.9},
    }

    def sc(text, framing, left, right, speaker, emotion, action, shot, bg, board=None):
        spec = {"setting_name": bg}
        if board:
            spec["board_text"] = board
        return {"text": text, "framing": framing, "left_char_id": left, "right_char_id": right,
                "third_char_id": "none", "speaker_id": speaker, "emotion": emotion, "action": action,
                "shot": shot, "sfx": "none", "prop_state": "none",
                "prop_spec": {"name": "none", "shapes": []}, "bg_spec": spec}

    scenes = [
        sc("പരീക്ഷാഫലം വന്ന ദിവസം അവൻ ഓടി വീട്ടിലേക്ക് വന്നു.", "solo_center", "char_2", "none",
           "char_2", "happy", "run", "full_body", "village_road"),
        sc("അമ്മ അടുക്കളയിൽ നിന്ന് ഓടി വന്നു. മകന്റെ മുഖം കണ്ട് അമ്മ ഒന്നും മിണ്ടിയില്ല.", "two_shot",
           "char_1", "char_2", "char_1", "sad", "talk_gesture", "medium", "house_verandah"),
        sc("അവൻ കണ്ണീരോടെ മാപ്പ് പറഞ്ഞു. ഞാൻ തോറ്റു പോയി അമ്മേ.", "solo_center", "char_2", "none",
           "char_2", "sad", "crying", "close", "house_verandah"),
        sc("അമ്മ പതുക്കെ അവന്റെ തലയിൽ തലോടി. കരയേണ്ട, നമുക്ക് ഇനിയും പഠിക്കാം.", "two_shot",
           "char_1", "char_2", "char_1", "happy", "pat_head", "medium", "bedroom_home"),
        sc("പിറ്റേന്ന് രാവിലെ ക്ലാസ്സിലെ ബോർഡിൽ അവൻ പുതിയ പാഠം എഴുതി.", "solo_center", "char_2", "none",
           "char_2", "happy", "write_board", "medium", "classroom", board="പാഠം"),
        sc("നിങ്ങൾക്ക് ഇങ്ങനെ ഒരു അനുഭവം ഉണ്ടോ? കമന്റ് ചെയ്യൂ, സബ്സ്ക്രൈബ് ചെയ്യൂ!", "solo_center",
           "char_1", "none", "char_1", "happy", "namaste", "medium", "kerala_temple"),
    ]
    return {
        "story_mode": "DIALOGUE",
        "hook_audit": {"hook_type_used": "Result", "verbal_hook": "പരീക്ഷാഫലം വന്ന ദിവസം അവൻ ഓടി വന്നു.",
                       "text_hook": "പരീക്ഷാഫലം... അമ്മയുടെ പ്രതികരണം", "visual_hook": "Boy running home",
                       "modification_note": "Test fixture"},
        "yt_title": "പരീക്ഷാഫലം വന്ന ദിവസം #shorts",
        "yt_description": "ഒരു അമ്മയുടെയും മകന്റെയും കഥ. #MalayalamShorts #Malayalam #Shorts",
        "yt_tags": ["malayalam shorts", "malayalam story"],
        "end_screen_text": "നിങ്ങളുടെ അനുഭവം കമന്റ് ചെയ്യൂ",
        "character_cast": cast,
        "scenes": scenes,
    }
