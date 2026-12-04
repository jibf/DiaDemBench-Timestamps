"""Judge a model's dialogue predictions against DiaDemBench, one result row per clip. save_results.py computes the scores.

--caption_path is a .jsonl file with one row per clip, in one of these forms:
  structured             {"video_id": "1", "speakers": [{"id": "A", "description": "woman in red"}],
                          "dialogue": [{"speaker": "A", "content": "Hi.", "timestamp": [0.3, 0.9]}]}
  --pred_format json     {"video_id": "1", "pred": "<the model's answer, containing that JSON object>"}
  --pred_format caption  {"video_id": "1", "pred": "<free-form caption>"}   (an LLM extracts the dialogue; no timestamps)
Rows may carry "finish_reason"; "length" marks an output that was cut off. An output that was cut off, cannot be parsed or
is missing counts as invalid. It is scored on whatever dialogue it contains (usually none), and save_results.py reports the
scores with and without these clips.

Rerunning the same command judges only the clips that have no result yet or whose judge call failed.
"""
import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from utils import llm
from utils.dialogue import parse_json_caption, prediction_lines, reference_lines
from utils.evaluator import dialogue_extraction, eval_one_sample

CLIP_FIELDS = ("has_off_screen_speaker", "has_same_sex_speakers", "only_opposite_sex_speakers", "speaker_num",
               "people_num_in_screen", "is_single_shot")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt_path", required=True, help="Annotations with timestamps (output of prepare_annotations.py)")
    parser.add_argument("--video_dir", required=True, help="Original DiaDemBench videos, <video_id>.mp4. The judge always sees "
                                                           "these, also for predictions made on subtitle-redacted videos")
    parser.add_argument("--caption_path", required=True, help="Model predictions (.jsonl)")
    parser.add_argument("--save_path", required=True, help="Result file (.jsonl)")
    parser.add_argument("--pred_format", choices=["caption", "json"], default="caption", help='How to read "pred"')
    parser.add_argument("--num_process", type=int, default=8, help="Parallel judge calls")
    return parser.parse_args()


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_ground_truth(gt_path):
    gt = {str(row["video_id"]): row for row in read_jsonl(gt_path)}
    if not all("gt_dialogues_struct" in row for row in gt.values()):
        raise SystemExit(f"{gt_path} has no timestamps; create the file with prepare_annotations.py")
    return gt


def read_prediction(row, pred_format):
    """-> (lines, windows, invalid); lines is None if the dialogue extraction failed."""
    if row is None:
        return [], [], True
    cut_off = row.get("finish_reason") == "length"
    if "dialogue" in row:
        return *prediction_lines(row), cut_off
    if pred_format == "json":
        prediction = parse_json_caption(row["pred"])
        return *prediction_lines(prediction or {}), cut_off or prediction is None
    if not row["pred"]:
        return [], [], True
    lines = dialogue_extraction(row["pred"])
    return lines, [None] * len(lines or []), cut_off


def evaluate_clip(video_id, annotation, row, args):
    dt_list, dt_windows, invalid = read_prediction(row, args.pred_format)
    gt_list, gt_windows = reference_lines(annotation)
    gt_num = dt_num = matched_results = None
    if dt_list is not None:
        gt_num, dt_num, matched_results = eval_one_sample(video_id, args.video_dir, dt_list, gt_list, dt_windows, gt_windows)
    return {
        "video_id": video_id,
        "invalid": invalid,
        "dt_list": dt_list,
        "gt_list": gt_list,
        "dt_windows": dt_windows,
        "gt_windows": gt_windows,
        "gt_num": gt_num,
        "dt_num": dt_num,
        "matched_results": matched_results,
        "judge_model": llm.JUDGE_MODEL,
        **{k: annotation.get(k) for k in CLIP_FIELDS},
    }


def main():
    args = parse_args()
    gt = load_ground_truth(args.gt_path)
    predictions = {str(row["video_id"]): row for row in read_jsonl(args.caption_path)}
    unknown = set(predictions) - set(gt)
    if unknown:
        raise SystemExit(f"{len(unknown)} predictions have no annotation, e.g. {sorted(unknown)[:5]}")
    if len(predictions) < len(gt):
        print(f"WARNING: {len(gt) - len(predictions)} of {len(gt)} clips have no prediction and count as invalid")

    done = set()
    if os.path.exists(args.save_path):
        done = {row["video_id"] for row in read_jsonl(args.save_path) if row["matched_results"] is not None}
    todo = [v for v in gt if v not in done]
    print(f"{len(gt)} clips, {len(done)} already judged, {len(todo)} to do")

    lock = threading.Lock()
    failed = []
    with open(args.save_path, "a", encoding="utf-8") as fout, ThreadPoolExecutor(args.num_process) as pool:
        def run(video_id):
            result = evaluate_clip(video_id, gt[video_id], predictions.get(video_id), args)
            with lock:
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()
                if result["matched_results"] is None:
                    failed.append(video_id)

        try:
            list(tqdm(pool.map(run, todo), total=len(todo)))
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)  # don't send the remaining requests
            raise
    if failed:
        print(f"WARNING: {len(failed)} clips could not be judged, e.g. {failed[:5]}. Run the same command again to retry them.")


if __name__ == "__main__":
    main()
