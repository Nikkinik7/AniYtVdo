"""
Reproduces the failure seen in the user's video (duplicated child, missing umbrella,
scenes that repeat) and checks each one is detected and fixed.
Run: python tests/test_storyboard.py
"""
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import main as pipe  # noqa: E402
from animator_2d import auto_char_spec  # noqa: E402

# The story shape that failed: 'father' is used but never defined, the child is on screen
# under two ids, the umbrella is in the text but not in the scene, rain is in the text on a dry
# road, and three scenes are identical.
FAILED_STORY = {
    "story_mode": "NARRATION",
    "character_cast": {
        "char_2": {"name": "മകൻ", "entity_kind": "human", "gender": "male", "age_group": "child",
                   "skin_rgb": [234, 180, 146], "hair_rgb": [26, 24, 32], "shirt_rgb": [46, 125, 238],
                   "bottom_type": "pants", "bottom_rgb": [36, 52, 84]},
        "char_4": {"name": "മകൻ 2", "entity_kind": "human", "gender": "male", "age_group": "child",
                   "skin_rgb": [234, 180, 146], "hair_rgb": [26, 24, 32], "shirt_rgb": [46, 125, 238],
                   "bottom_type": "pants", "bottom_rgb": [36, 52, 84]},
    },
    "scenes": [
        {"text": "മഴ പെയ്യുന്ന ദിവസം അച്ഛൻ മകനെ സ്കൂളിൽ കൊണ്ടുപോകുന്നു.", "framing": "two_shot",
         "left_char_id": "char_3", "right_char_id": "char_2", "speaker_id": "char_3",
         "emotion": "neutral", "action": "walk", "bg_spec": {"setting_name": "village_road"},
         "prop_spec": {"name": "none", "shapes": []}, "prop_state": "none"},
        {"text": "അച്ഛൻ തന്റെ കുട മകന് മീതെ പിടിച്ചു.", "framing": "two_shot",
         "left_char_id": "char_3", "right_char_id": "char_2", "speaker_id": "char_3",
         "emotion": "happy", "action": "walk", "bg_spec": {"setting_name": "village_road"},
         "prop_spec": {"name": "none", "shapes": []}, "prop_state": "none"},
        {"text": "മകൻ അച്ഛനെ നോക്കി ചിരിച്ചു.", "framing": "two_shot",
         "left_char_id": "char_4", "right_char_id": "char_2", "speaker_id": "char_2",
         "emotion": "happy", "action": "walk", "bg_spec": {"setting_name": "village_road"},
         "prop_spec": {"name": "none", "shapes": []}, "prop_state": "none"},
    ],
}


def sig(spec):
    return (spec.get("gender"), spec.get("age_group"), tuple(spec.get("skin_rgb") or ()),
            tuple(spec.get("hair_rgb") or ()), tuple(spec.get("shirt_rgb") or ()))


def test_detects_the_reported_failures():
    probs = pipe.storyboard_problems(copy.deepcopy(FAILED_STORY))
    codes = {c for _n, c, _m in probs}
    assert "unknown_char" in codes, probs
    assert "missing_prop" in codes, probs          # umbrella in text, not in scene
    assert "missing_rain" in codes, probs          # rain in text, dry setting
    print("ok detected:", sorted(codes))


def test_fixes_are_applied_and_scenes_differ():
    data = copy.deepcopy(FAILED_STORY)
    changes = pipe.fix_storyboard_locally(data)
    assert changes, "nothing fixed"
    probs = pipe.storyboard_problems(data)
    codes = [c for _n, c, _m in probs]
    assert "unknown_char" not in codes, probs
    assert "missing_prop" not in codes, probs
    assert "missing_rain" not in codes, probs
    cast = data["character_cast"]
    for cid in ("char_3", "char_4", "char_2"):
        assert cid in cast and isinstance(cast[cid], dict)
    sigs = [sig(cast[c]) for c in ("char_2", "char_3", "char_4")]
    assert len(set(sigs)) == 3, f"characters still look identical: {sigs}"
    sc2 = data["scenes"][1]
    assert sc2["prop_spec"]["name"] == "umbrella" and sc2["prop_state"] == "overhead"
    assert "rain" in data["scenes"][0]["bg_spec"]["setting_name"]
    print("ok fixed:", changes)


def test_repeated_scenes_broken_up():
    data = copy.deepcopy(FAILED_STORY)
    data["scenes"].append(copy.deepcopy(data["scenes"][2]))
    data["scenes"].append(copy.deepcopy(data["scenes"][2]))
    assert any(c == "repeat_scene" for _n, c, _m in pipe.storyboard_problems(data))
    pipe.fix_storyboard_locally(data)
    assert not any(c == "repeat_scene" for _n, c, _m in pipe.storyboard_problems(data))
    print("ok repeated scenes")


def test_auto_characters_are_distinct():
    specs = [auto_char_spec(f"x{i}", index=i) for i in range(6)]
    assert len({sig(s) for s in specs}) == 6
    print("ok six distinct generated characters")


if __name__ == "__main__":
    test_detects_the_reported_failures()
    test_fixes_are_applied_and_scenes_differ()
    test_repeated_scenes_broken_up()
    test_auto_characters_are_distinct()
    print("ALL STORYBOARD TESTS PASSED")
