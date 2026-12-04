"""Add utterance-level timestamps to the official DiaDemBench annotations.

The official file (annotations.jsonl, https://huggingface.co/datasets/DiaDem-Captioner/DiaDemBench) is not redistributed
here. data/timestamps.jsonl only says which official line(s) form each utterance and when it starts and ends:
    {"video_id": "820", "utterances": [{"lines": [0, 1, 2, 3, 4], "timestamp": [0.0, 12.3]}]}
The output keeps every official field and adds
    "gt_dialogues_struct": [{"speaker": "...", "text": "...", "timestamp": [start, end]}, ...]
    "gt_transcript": all utterances in time order as one unsegmented text, the model input of the GT-transcript setting

    python prepare_annotations.py --annotations DiaDemBench/annotations.jsonl --output DiaDemBench/annotations_timestamps.jsonl
"""
import argparse
import json
import os
import re

DEFAULT_TIMESTAMPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "timestamps.jsonl")

# An official line is `Speaker description: "utterance"`; the description itself may contain quotes. One line (clip 1015)
# has no colon, hence the second pattern, and one utterance (clip 820) is spread over several lines, so lines are joined
# before splitting.
LINE_PATTERNS = (re.compile(r'^(.*?): "(.*)"$', re.S), re.compile(r'^(.*?) "(.*)"$', re.S))


# Han, kana, CJK and full-width punctuation. Hangul is not included: Korean separates words with spaces.
CJK_RANGES = ((0x3000, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0xFF00, 0xFF9F), (0xFFE0, 0xFFEF),
              (0x20000, 0x2FA1F))


def is_cjk(char):
    return any(low <= ord(char) <= high for low, high in CJK_RANGES)


def join_utterances(texts):
    """One unsegmented transcript: a space between two utterances, but none between two CJK characters."""
    transcript = ""
    for text in (" ".join(t.split()) for t in texts):
        if transcript and text and not (is_cjk(transcript[-1]) and is_cjk(text[0])):
            transcript += " "
        transcript += text
    return transcript


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_line(line):
    """`Speaker description: "utterance"` -> (description, utterance), or None."""
    for pattern in LINE_PATTERNS:
        match = pattern.match(line)
        if match:
            return match.groups()
    return None


def add_timestamps(annotation, timestamps):
    lines = annotation["gt_dialogues"]
    used = sorted(i for u in timestamps["utterances"] for i in u["lines"])
    if used != list(range(len(lines))):
        raise ValueError(f"clip {annotation['video_id']}: the timestamps do not cover its {len(lines)} lines exactly once; "
                         "is this the official annotations.jsonl?")
    struct = []
    for u in timestamps["utterances"]:
        parts = split_line("\n".join(lines[i] for i in u["lines"]))
        if parts is None:
            raise ValueError(f"clip {annotation['video_id']}: cannot split lines {u['lines']} into speaker and utterance")
        struct.append({"speaker": parts[0], "text": parts[1], "timestamp": u["timestamp"]})
    in_time_order = sorted(struct, key=lambda u: u["timestamp"][0])
    return {**annotation, "gt_dialogues_struct": struct, "gt_transcript": join_utterances(u["text"] for u in in_time_order)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", required=True, help="Official DiaDemBench annotations.jsonl")
    parser.add_argument("--output", required=True, help="Annotations with timestamps, the --gt_path of get_judgement.py")
    parser.add_argument("--timestamps", default=DEFAULT_TIMESTAMPS)
    args = parser.parse_args()

    timestamps = {t["video_id"]: t for t in read_jsonl(args.timestamps)}
    annotations = read_jsonl(args.annotations)
    missing = set(timestamps) ^ {str(a["video_id"]) for a in annotations}
    if missing:
        raise SystemExit(f"{len(missing)} clips are only in one of the two files, e.g. {sorted(missing)[:5]}")
    with open(args.output, "w", encoding="utf-8") as f:
        for a in annotations:
            f.write(json.dumps(add_timestamps(a, timestamps[str(a["video_id"])]), ensure_ascii=False) + "\n")
    print(f"{args.output}: {len(annotations)} clips, {sum(len(t['utterances']) for t in timestamps.values())} utterances")


if __name__ == "__main__":
    main()
