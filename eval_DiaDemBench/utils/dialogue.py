"""Reference and predicted dialogues -> the "speaker: utterance" lines and [start, end] windows that are matched."""
import json
import re


def by_start(turns):
    """Turns in start-time order; unchanged if any turn has no start time.

    Matching keeps the order of both sides, so overlapping turns must be listed in the same order on both.
    """
    turns = [t for t in turns or [] if isinstance(t, dict)]
    try:
        return [t for _, t in sorted(((float(t["timestamp"][0]), t) for t in turns), key=lambda x: x[0])]
    except (KeyError, IndexError, TypeError, ValueError):
        return turns


def reference_lines(annotation):
    """One row of prepare_annotations.py's output -> (lines, windows)."""
    turns = by_start(annotation["gt_dialogues_struct"])
    # the first ":" of a line separates speaker and utterance
    return [f"{t['speaker'].replace(':', ' ')}: {t['text']}" for t in turns], [t["timestamp"] for t in turns]


def parse_json_caption(text):
    """The {"speakers", "dialogue"} object in a model's answer, or None.

    A reasoning trace before </think> and code fences are ignored, as is anything after the object.
    """
    if not isinstance(text, str):
        return None
    text = re.sub(r"^```(?:json)?", "", text.rsplit("</think>", 1)[-1].strip()).strip()
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return obj or None


def _is_off_screen(value):
    """"off_screen" / False -> True, "on_screen" / "partially_on_screen" / True -> False, unknown -> None."""
    if isinstance(value, bool):
        return not value
    value = str(value or "").lower()
    return True if "off" in value else False if "on" in value else None


def _speaker_id(value):
    return value if isinstance(value, (str, int, float, type(None))) else str(value)


def off_screen_speakers(prediction):
    """Speakers whose every utterance is off screen. A flag on the speaker is used if the utterances have none."""
    flags = {}
    for turn in prediction.get("dialogue") or []:
        off = _is_off_screen(turn.get("is_on_screen")) if isinstance(turn, dict) else None
        if off is not None:
            flags.setdefault(_speaker_id(turn.get("speaker")), []).append(off)
    for speaker in prediction.get("speakers") or []:
        if not isinstance(speaker, dict):
            continue
        sid = _speaker_id(speaker.get("id"))
        off = _is_off_screen(speaker.get("is_on_screen"))
        if sid not in flags and off is not None:
            flags[sid] = [off]
    return {sid for sid, offs in flags.items() if all(offs)}


def prediction_lines(prediction):
    """{"speakers": [{"id", "description"}], "dialogue": [{"speaker", "content", "timestamp"}]} -> (lines, windows)."""
    descriptions = {_speaker_id(s.get("id")): s.get("description") or ""
                    for s in prediction.get("speakers") or [] if isinstance(s, dict)}
    off_screen = off_screen_speakers(prediction)
    lines, windows = [], []
    for turn in by_start(prediction.get("dialogue")):
        sid = _speaker_id(turn.get("speaker"))
        description = str(descriptions.get(sid, sid or "")).replace(":", " ")
        # the references describe a voice without a visible speaker as "off-screen ..."
        if sid in off_screen and "off-screen" not in description.lower() and "off screen" not in description.lower():
            description = f"off-screen, {description}".strip()
        lines.append(f"{description}: {turn.get('content') or ''}")
        windows.append(turn.get("timestamp"))
    return lines, windows
