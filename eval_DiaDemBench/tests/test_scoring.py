"""Offline tests of the parsing, matching and scoring rules:  cd eval_DiaDemBench && python -m pytest tests"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from prepare_annotations import add_timestamps, join_utterances, split_line  # noqa: E402
from redact_subtitles import blur_filter  # noqa: E402
from save_results import summarize  # noqa: E402
from utils.dialogue import parse_json_caption, prediction_lines, reference_lines  # noqa: E402
from utils.evaluator import eval_one_sample  # noqa: E402
from utils.llm import WrongModelError, check_model  # noqa: E402

REFERENCE = {"gt_dialogues_struct": [
    {"speaker": "Man in a hat", "text": "Where are you going?", "timestamp": [0.0, 1.5]},
    {"speaker": "Woman in red", "text": "To the station.", "timestamp": [2.0, 3.0]},
]}


def predict(dialogue):
    return {"speakers": [{"id": "A", "description": "a man wearing a hat"}, {"id": "B", "description": "lady: red dress"}],
            "dialogue": [dict(zip(("speaker", "content", "timestamp"), turn)) for turn in dialogue]}


def evaluate(prediction, judge=lambda path, pairs: [True] * len(pairs), collar=0.3):
    gt_num, dt_num, matched = eval_one_sample("1", "videos", *_interleave(prediction_lines(prediction), reference_lines(REFERENCE)),
                                              judge=judge)
    row = {"gt_num": gt_num, "dt_num": dt_num, "matched_results": matched, "dt_windows": prediction_lines(prediction)[1]}
    return row, summarize([row], collar)


def _interleave(prediction, reference):
    return prediction[0], reference[0], prediction[1], reference[1]


def test_perfect_prediction():
    _, scores = evaluate(predict([("A", "where are you going", [0.1, 1.4]), ("B", "To the station!", [2.1, 3.2])]))
    assert scores == {"clips": 1, "REF": 100, "ASR": 100, "TIME": 100}


def test_time_needs_both_boundaries():
    _, scores = evaluate(predict([("A", "Where are you going?", [0.0, 1.9]), ("B", "To the station.", [2.0, 3.0])]))
    assert (scores["REF"], scores["TIME"]) == (100, 50)
    assert evaluate(predict([("A", "Where are you going?", [0.0, 1.9]), ("B", "To the station.", [2.0, 3.0])]), collar=1)[1]["TIME"] == 100


def test_split_utterance_of_one_speaker_is_merged():
    row, scores = evaluate(predict([("A", "Where are", [0.0, 0.6]), ("A", "you going?", [0.7, 1.5]), ("B", "To the station.", [2, 3])]))
    assert (row["gt_num"], row["dt_num"]) == (2, 2)
    assert row["matched_results"][0]["dt_window"] == [0.0, 1.5]
    assert scores["TIME"] == 100


def test_split_utterance_of_two_speakers_is_not_merged():
    row, _ = evaluate(predict([("A", "Where are", [0.0, 0.6]), ("B", "you going?", [0.7, 1.5]), ("B", "To the station.", [2, 3])]))
    assert row["dt_num"] == 3


def test_each_speaker_pair_is_judged_once():
    asked = []
    reference = {"gt_dialogues_struct": [{"speaker": "Man", "text": t, "timestamp": [i, i + 1]}
                                         for i, t in enumerate(("first sentence", "something else", "goodbye now"))]}
    prediction = predict([("A", u["text"], u["timestamp"]) for u in reference["gt_dialogues_struct"]])
    lines = _interleave(prediction_lines(prediction), reference_lines(reference))
    _, _, matched = eval_one_sample("1", "v", *lines, judge=lambda path, pairs: asked.append(pairs) or [False])
    assert asked == [[("a man wearing a hat", "Man")]]
    assert [m["sbj_judge"] for m in matched] == ["no"] * 3


def test_turns_are_matched_in_start_order():
    _, scores = evaluate(predict([("B", "To the station.", [2.0, 3.0]), ("A", "Where are you going?", [0.0, 1.5])]))
    assert scores["REF"] == 100


def test_model_without_timestamps_has_no_time_score():
    _, scores = evaluate(predict([("A", "Where are you going?", None), ("B", "To the station.", None)]))
    assert scores["REF"] == 100 and scores["TIME"] is None


def test_empty_prediction():
    row, _ = evaluate({"speakers": [], "dialogue": []})
    assert (row["gt_num"], row["dt_num"], row["matched_results"]) == (2, 0, [])


def test_speaker_never_on_screen_is_tagged():
    prediction = {"speakers": [{"id": "A", "description": "deep male voice"}],
                  "dialogue": [{"speaker": "A", "content": "Hi", "timestamp": [0, 1], "is_on_screen": "off_screen"}]}
    assert prediction_lines(prediction)[0] == ["off-screen, deep male voice: Hi"]
    prediction["dialogue"].append({"speaker": "A", "content": "there", "timestamp": [1, 2], "is_on_screen": "partially_on_screen"})
    assert prediction_lines(prediction)[0][0] == "deep male voice: Hi"


@pytest.mark.parametrize("text, expected", [
    ('{"dialogue": []}', {"dialogue": []}),
    ('<think>{"a": 1}</think>\n```json\n{"dialogue": []}\n```', {"dialogue": []}),
    ('{"dialogue": [', None),
    ("no JSON here", None),
    (None, None),
])
def test_parse_json_caption(text, expected):
    assert parse_json_caption(text) == expected


def test_official_lines():
    assert split_line('Man with a "COOPER" name tag: "Go ahead."') == ('Man with a "COOPER" name tag', "Go ahead.")
    assert split_line('Man in a plaid shirt "You\'re not a dad!"') == ("Man in a plaid shirt", "You're not a dad!")
    annotation = {"video_id": "9", "gt_dialogues": ['Singer: "one,', 'two"', 'Man: "Hi"']}
    layer = {"utterances": [{"lines": [2], "timestamp": [0, 1]}, {"lines": [0, 1], "timestamp": [1, 2]}]}
    assert [u["text"] for u in add_timestamps(annotation, layer)["gt_dialogues_struct"]] == ["Hi", "one,\ntwo"]
    with pytest.raises(ValueError):
        add_timestamps(annotation, {"utterances": layer["utterances"][:1]})


def test_unsegmented_transcript():
    assert join_utterances(["Hi  there.", "你好。", "再见", "안녕", "Bye"]) == "Hi there. 你好。再见 안녕 Bye"


def test_redirected_model_is_an_error():
    for served in ("gemini-2.5-flash", "models/gemini-2.5-flash", "gemini-2.5-flash-001", None):
        check_model("gemini-2.5-flash", served)
    check_model("vertex_ai/gemini-2.5-flash", "gemini-2.5-flash")
    for served in ("gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-3.8-flash"):
        with pytest.raises(WrongModelError):
            check_model("gemini-2.5-flash", served)


def test_blur_filter_has_one_overlay_per_row():
    graph, label = blur_filter([[0.1, 0.2], [0.8, 0.9]])
    assert graph.count("boxblur") == graph.count("overlay") == 2 and label == "[v2]"
