# Evaluation details

For a short introduction see the [main README](../README.md). This page describes every option, the metrics and the data files.

This folder extends the original [DiaDemBench](https://huggingface.co/datasets/DiaDem-Captioner/DiaDemBench) evaluation
(1,039 clips, REF and ASR) with

- **start and end times** for all 3,417 reference utterances and a **TIME** score,
- **DiaDemBench-NoSub**, the same clips with the burned-in subtitles blurred, so that a model has to listen instead of read,
- subtitle positions for every clip, and
- an evaluation that accepts structured predictions as well as free-form captions.

It is the evaluation used in [DiaCap](https://arxiv.org/abs/2611.33153) for DiaDemBench and DiaDemBench-NoSub.

## Setup

```bash
pip install -r eval_DiaDemBench/requirements.txt      # Python 3.10+; ffmpeg and ffprobe must be on the PATH
```

Download `annotations.jsonl` and `videos.zip` from
[Hugging Face](https://huggingface.co/datasets/DiaDem-Captioner/DiaDemBench) (access has to be requested there) and unzip the
videos. Then, from the root of this repository:

```bash
# official annotations + our timestamps -> the reference file used below
python eval_DiaDemBench/prepare_annotations.py \
    --annotations DiaDemBench/annotations.jsonl --output DiaDemBench/annotations_timestamps.jsonl

# optional: the videos of DiaDemBench-NoSub (598 clips are re-encoded, the other 441 are linked)
python eval_DiaDemBench/redact_subtitles.py \
    --video_dir DiaDemBench/videos --output_dir DiaDemBench/videos_nosub
```

## Run your model

| Setting | Video | Text input |
|---|---|---|
| Predicted transcript | `videos_nosub/` (or `videos/`) | none |
| GT transcript | `videos_nosub/` (or `videos/`) | `gt_transcript` of `annotations_timestamps.jsonl`: all utterances in time order as one text, without speakers or segmentation |

Save one JSON object per line and clip, in one of these forms:

```json
{"video_id": "1", "speakers": [{"id": "A", "description": "woman in a red dress"}], "dialogue": [{"speaker": "A", "content": "Where are you going?", "timestamp": [0.3, 1.2]}]}
{"video_id": "1", "pred": "the model's answer, which contains the JSON object above"}
{"video_id": "1", "pred": "a free-form caption"}
```

- `timestamp` is in seconds. Without timestamps only REF and ASR are reported.
- `"is_on_screen": "on_screen" | "partially_on_screen" | "off_screen"` is an optional field of an utterance. A speaker who is
  never on screen is described to the judge as `off-screen, <description>`, the wording of the references.
- `"finish_reason": "length"` marks an output that was cut off at the token limit.

## Score

```bash
export GEMINI_API_KEY=...
bash eval_DiaDemBench/run_scoring.sh <predictions.jsonl> DiaDemBench/annotations_timestamps.jsonl DiaDemBench/videos <json|caption>
```

The last argument says how to read `pred`; it does not matter for the first form. Pass the **original** videos here even if the
predictions were made on `videos_nosub`: the judge always sees the original clips.

The results are written next to the prediction file: `*_DiaDemBench_results.jsonl` (matched utterances and verdicts of every
clip), `.log` (the printed tables) and `_scores.json`. Running the command again only judges clips without a result.
`utils/llm.py` explains how to use Vertex AI or an OpenAI-compatible gateway instead of a Gemini API key.

## Metrics

Predicted and reference utterances are first aligned in time order by text similarity, with the algorithm of DiaDemBench:
consecutive utterances of one speaker may be merged, and a pair counts as matched above a similarity of 0.6. For each clip,

| Score | Credit of a matched pair |
|---|---|
| **REF** | 1 if the judge (Gemini 2.5 Flash, which sees the clip) accepts both speaker descriptions as the same person |
| **ASR** | the text similarity of the pair |
| **TIME** | 1 if the start **and** the end are within 0.3 s of the reference |

The summed credit divided by the number of reference / predicted utterances gives recall / precision. Both are averaged over the
clips, and the score is the F1 of the two averages. `save_results.py --collar` changes the tolerance of TIME.

**Invalid outputs.** An output that was cut off, cannot be parsed or is missing is invalid. Two lines are printed: the scores on
the valid outputs only, which is the protocol of the tables in DiaCap, and the scores on all clips. Please report the
number of valid clips together with the first one. In the second one an empty prediction has recall 0 and precision 1, as in
DiaDemBench.

**Other datasets.** Any annotation file with `video_id` and `gt_dialogues_struct` can be scored in the same way. DiaCap reports REF
and TIME on DVDBench, whose timestamps are whole seconds, with `--collar 1.0`.

## Differences from the original DiaDemBench evaluation

REF and ASR keep their definitions, the matching algorithm and the judge model and prompt. Scores are nevertheless not
interchangeable with those of the original code, because of these changes:

| | Original | Here |
|---|---|---|
| Speaker descriptions | cut at 100 characters | cut at 1,000 characters; model descriptions often have 150-300 |
| Thinking of the judge | limited to 128 tokens | model default, about 600 tokens per clip. This has by far the largest effect: with the limit, REF of the same predictions is 13 points lower (57.8 instead of 71.0 for DiaCap) |
| Judging | one verdict per matched pair | one verdict per distinct pair of descriptions, so that the same two speakers always get the same verdict |
| Wrong number of verdicts | the clip fails | asked again, then pair by pair |
| Order of the utterances | as listed | by start time on both sides, if the model predicts timestamps |
| Off-screen speakers | - | tagged if the model predicts `is_on_screen` |
| Two malformed lines in `annotations.jsonl` (clips 820 and 1015) | an utterance is cut off / dropped | read completely |
| Video seen by the judge | original size | short edge limited to 256-540 pixels |

## Data files

`data/timestamps.jsonl` is a layer over the official annotations: the line(s) of `gt_dialogues` that form an utterance, and
its start and end in seconds. It contains no text. All times were reviewed by a person.

`data/subtitles.jsonl` has the subtitle information of every clip, with coordinates as fractions of the frame size:
`has_subtitle` (marked by a person), `detections` (text boxes found by PP-OCRv5 in two frames per second; only wide boxes, so
other text such as titles can be included) and `mask_rows` (the full-width rows that `redact_subtitles.py` blurs). 598 clips are
masked. 17 of the 574 clips marked as subtitled have no mask because no box was detected, and 41 clips without subtitles are
masked because of other text.

## Reproducibility

- Alignment, ASR and TIME are deterministic. The judge is not entirely: repeated runs on the same predictions differ by up to
  about 0.7 REF. We judged the predictions behind the DiaCap result on DiaDemBench-NoSub (REF 71.70) again with this
  code: 71.0 through google-genai and 71.4 through a LiteLLM gateway, with 97-98% identical verdicts and the same ASR and TIME.
- The judge is a hosted model. If Gemini 2.5 Flash is retired, REF scores from another judge are not comparable with earlier
  ones (Gemini 3.1 Pro, for example, gives 0.3 to 2.1 points more, depending on the model). The result files record the judge.
- `redact_subtitles.py` blurs exactly the rows used in DiaCap. The files it writes can differ in their bytes between machines
  because of the video encoder (on our machine: at least 43 dB PSNR against the ones used in the paper).
- The tests run offline: `cd eval_DiaDemBench && python -m pytest tests`.

## License

`data/` is released under [CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), the license of DiaDemBench.
