"""REF / ASR / TIME from the result file of get_judgement.py.

Per clip, with m matched pairs, gt_num reference and dt_num predicted utterances (after merging, see README.md):
  REF   pairs whose speakers the judge accepts as the same person      / gt_num (recall), / dt_num (precision)
  ASR   sum of the pairs' edit similarities                            / gt_num (recall), / dt_num (precision)
  TIME  pairs whose start AND end are within --collar seconds          / gt_num (recall), / dt_num (precision)
Recall and precision are averaged over clips; the score is the F1 of the two averages.

    python save_results.py results.jsonl [--clips all] [--collar 0.3]
"""
import argparse
import json
from collections import defaultdict

METRICS = ("REF", "ASR", "TIME")


def within_collar(pair, collar):
    dt, gt = pair["dt_window"], pair["gt_window"]
    return dt is not None and gt is not None and all(abs(a - b) <= collar for a, b in zip(dt, gt))


class MetricStats:
    def __init__(self):
        self.count = 0
        self.recall = dict.fromkeys(METRICS, 0.0)
        self.precision = dict.fromkeys(METRICS, 0.0)

    def add(self, data, collar):
        pairs = data["matched_results"]
        credit = {
            "REF": sum(p["sbj_judge"].startswith("yes") for p in pairs),
            "ASR": sum(p["edit_similarity_score"] for p in pairs),
            "TIME": sum(within_collar(p, collar) for p in pairs),
        }
        self.count += 1
        for name in METRICS:
            self.recall[name] += credit[name] / data["gt_num"] if data["gt_num"] > 0 else 1.0
            self.precision[name] += credit[name] / data["dt_num"] if data["dt_num"] > 0 else 1.0

    def scores(self):
        """{"REF": F1 x 100, ...}"""
        result = {}
        for name in METRICS:
            recall, precision = self.recall[name] / self.count, self.precision[name] / self.count
            result[name] = 200 * recall * precision / (recall + precision) if recall + precision > 0 else 0.0
        return result


def load_results(path):
    """video_id -> result row. A clip that was judged again after a failure keeps its successful row."""
    rows = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row["matched_results"] is not None or row["video_id"] not in rows:
                    rows[row["video_id"]] = row
    return rows


def has_timestamps(rows):
    return any(w is not None for row in rows for w in row["dt_windows"] or [])


def summarize(rows, collar):
    """Scores over the given result rows. TIME is None if the model predicts no timestamps."""
    stats = MetricStats()
    for row in rows:
        stats.add(row, collar)
    if not stats.count:
        return {"clips": 0, **dict.fromkeys(METRICS)}
    result = {"clips": stats.count, **stats.scores()}
    if not has_timestamps(rows):
        result["TIME"] = None
    return result


def fmt(scores, digits=1):
    return " / ".join("-" if scores[m] is None else f"{scores[m]:.{digits}f}" for m in METRICS)


def count_bucket(n):
    return {0: "Overlap", 1: "N=1", 2: "N=2"}.get(n, "N>=3")


def yes_no(value):
    return "Yes" if value == 1 else "No"


# title, result field, field value -> bucket, buckets
BREAKDOWNS = [
    ("Speaker Num", "speaker_num", count_bucket, ["N=1", "N=2", "N>=3", "Overlap"]),
    ("People Num", "people_num_in_screen", lambda n: {1: "N=1", 2: "N=2"}.get(n, "N>=3"), ["N=1", "N=2", "N>=3"]),
    ("Off-screen Spk", "has_off_screen_speaker", yes_no, ["Yes", "No"]),
    ("Have Same Sex Spk", "has_same_sex_speakers", yes_no, ["Yes", "No"]),
    ("Only Opposite Sex Spk", "only_opposite_sex_speakers", yes_no, ["Yes", "No"]),
]


def breakdown_table(title, field, bucket_of, buckets, rows, collar):
    groups = defaultdict(list)
    for row in rows:
        shot = "Single-shot" if row["is_single_shot"] == 1 else "Multi-shot"
        for bucket in ("All", bucket_of(row[field])):
            groups[shot, bucket].append(row)
    out = [f"\n=== {title} Table (REF / ASR / TIME) ===", f"{'':12s}" + "".join(f"{b:>24s}" for b in ["All"] + buckets)]
    for shot in ("Single-shot", "Multi-shot"):
        out.append(f"{shot:12s}" + "".join(f"{fmt(summarize(groups[shot, b], collar)):>24s}" for b in ["All"] + buckets))
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_path")
    parser.add_argument("--clips", choices=["valid", "all"], default="valid",
                        help="clips used in the breakdown tables: valid = without invalid outputs, as in the DiaCap paper")
    parser.add_argument("--collar", type=float, default=0.3, help="TIME tolerance in seconds")
    args = parser.parse_args()

    rows = load_results(args.result_path)
    judged = [r for r in rows.values() if r["matched_results"] is not None]
    subsets = {"all": judged, "valid": [r for r in judged if not r["invalid"]]}
    scores = {name: summarize(subset, args.collar) for name, subset in subsets.items()}

    lines = [f"{'':44s}{'clips':>6s}   REF / ASR / TIME"]
    for name, label in (("valid", "Valid outputs only (DiaCap paper protocol)"), ("all", "All clips, including invalid outputs")):
        lines.append(f"{label:44s}{scores[name]['clips']:6d}   {fmt(scores[name], 2)}")
    judges = sorted({str(r.get("judge_model")) for r in judged if r["matched_results"]})
    lines.append(f"Judge: {', '.join(judges)}" + ("   WARNING: clips were judged by different models" if len(judges) > 1 else ""))
    if len(judged) < len(rows):
        lines.append(f"WARNING: {len(rows) - len(judged)} clips were not judged and are left out; rerun get_judgement.py")
    lines += [breakdown_table(*b, subsets[args.clips], args.collar) for b in BREAKDOWNS]
    output = "\n".join(lines)
    print(output)

    stem = args.result_path.removesuffix(".jsonl")
    with open(stem + ".log", "w", encoding="utf-8") as f:
        f.write(output + "\n")
    with open(stem + "_scores.json", "w", encoding="utf-8") as f:
        json.dump({"collar_s": args.collar, "not_judged": len(rows) - len(judged), **scores}, f, indent=2)


if __name__ == "__main__":
    main()
