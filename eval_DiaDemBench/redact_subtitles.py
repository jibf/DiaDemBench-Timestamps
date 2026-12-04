"""Create the videos of DiaDemBench-NoSub: blur the burned-in subtitles, keep everything else.

data/subtitles.jsonl has one row per clip (coordinates are fractions of the frame width / height):
  has_subtitle   a person marked the clip as having burned-in subtitles
  detections     text boxes [x0, y0, x1, y1] found by PP-OCRv5 at time t (2 frames per second; only wide boxes are kept:
                 width >= 4 x height and >= 15% of the frame)
  mask_rows      full-width rows [y0, y1] that are blurred for the whole clip. Landscape clips: one row around all boxes that
                 start in the bottom 35% of the frame. Portrait clips: one row per line of boxes, anywhere in the frame.
Clips without mask_rows are linked to the original file.

    python redact_subtitles.py --video_dir DiaDemBench/videos --output_dir DiaDemBench/videos_nosub
"""
import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

DEFAULT_SUBTITLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "subtitles.jsonl")
ENCODE = ["-threads", "6", "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "copy",
          "-movflags", "+faststart"]


def blur_filter(rows):
    """ffmpeg filter graph that blurs full-width rows; returns (graph, output label)."""
    parts = [f"[0:v]split={len(rows) + 1}[v0]" + "".join(f"[s{i}]" for i in range(len(rows)))]
    for i, (y0, y1) in enumerate(rows):
        parts.append(f"[s{i}]crop=iw:ih*{y1 - y0:.4f}:0:ih*{y0:.4f},boxblur=luma_radius=min(h\\,w)/4:luma_power=3[b{i}]")
    for i, (y0, _) in enumerate(rows):
        parts.append(f"[v{i}][b{i}]overlay=0:H*{y0:.4f}[v{i + 1}]")
    return ";".join(parts), f"[v{len(rows)}]"


def redact(source, rows, target):
    """Returns ffmpeg's exit code (0 = the target was written)."""
    graph, label = blur_filter(rows)
    tmp = target + ".tmp.mp4"
    # ffmpeg 6.1.1 can crash on this graph with several filter threads (always on clip 172), hence one thread and the retries
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", source, "-filter_complex_threads", "1",
               "-filter_complex", graph, "-map", label, "-map", "0:a?", *ENCODE, tmp]
    for _ in range(3):
        result = subprocess.run(command, capture_output=True)
        if result.returncode == 0:
            os.replace(tmp, target)
            return 0
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video_dir", required=True, help="Original DiaDemBench videos, <video_id>.mp4")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--subtitles", default=DEFAULT_SUBTITLES)
    parser.add_argument("--jobs", type=int, default=8, help="Parallel ffmpeg processes")
    args = parser.parse_args()

    with open(args.subtitles, "r", encoding="utf-8") as f:
        clips = [json.loads(line) for line in f]
    os.makedirs(args.output_dir, exist_ok=True)

    def process(clip):
        source = os.path.abspath(os.path.join(args.video_dir, clip["video_id"] + ".mp4"))
        target = os.path.join(args.output_dir, clip["video_id"] + ".mp4")
        if not os.path.exists(source):
            raise FileNotFoundError(source)
        if os.path.lexists(target):
            return 0
        if clip["mask_rows"]:
            return redact(source, clip["mask_rows"], target)
        os.symlink(source, target)
        return 0

    with ThreadPoolExecutor(args.jobs) as pool:
        codes = list(tqdm(pool.map(process, clips), total=len(clips)))
    failed = [clip["video_id"] for clip, code in zip(clips, codes) if code and process(clip)]  # once more, one at a time
    if failed:
        raise SystemExit(f"ffmpeg failed on {len(failed)} clips: {failed}. Run the same command again to retry only these.")
    print(f"{args.output_dir}: {len(clips)} clips, {sum(bool(c['mask_rows']) for c in clips)} with blurred subtitles")


if __name__ == "__main__":
    main()
