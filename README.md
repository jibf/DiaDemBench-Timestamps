# DiaDemBench with timestamps

**Who says what, and when?** [DiaDemBench](https://huggingface.co/datasets/DiaDem-Captioner/DiaDemBench) tests whether a model
describes the dialogue of a video correctly: what is said, and by which person. This repository adds the missing part, the
time of every utterance, and a version of the videos in which the subtitles cannot be read.

[DiaCap paper](https://arxiv.org/abs/2611.33153) ·
[Evaluation details](eval_DiaDemBench/README.md) ·
[Original DiaDem README](README_DiaDem.md)

## What is new

| | DiaDemBench | This repository |
|---|---|---|
| Reference | transcript and speaker description of each utterance | + **start and end time** of all 3,417 utterances |
| Scores | REF (speaker), ASR (transcript) | + **TIME** (start and end within 0.3 s) |
| Videos | 1,039 clips, 574 with burned-in subtitles | + **DiaDemBench-NoSub**, with the subtitles blurred |
| Predictions | free-form captions | + structured output with speakers and timestamps |

The timestamps were reviewed by a person. The dialogue is fast: half of the utterances are shorter than 1.3 s, the typical pause
between two of them is 0.5 s, and in 20% of the clips people talk at the same time.

## Quick start

**1. Install**

```bash
git clone https://github.com/jibf/DiaDemBench-Timestamps.git
cd DiaDemBench-Timestamps
pip install -r eval_DiaDemBench/requirements.txt      # Python 3.10+, ffmpeg and ffprobe
```

**2. Get the data.** Request access to [DiaDemBench on Hugging Face](https://huggingface.co/datasets/DiaDem-Captioner/DiaDemBench),
put `annotations.jsonl` and the unzipped `videos/` into `DiaDemBench/`, and add the timestamps:

```bash
python eval_DiaDemBench/prepare_annotations.py \
    --annotations DiaDemBench/annotations.jsonl --output DiaDemBench/annotations_timestamps.jsonl
```

Each clip now has a list of timed utterances, in seconds. For example:

```json
"gt_dialogues_struct": [
  {"speaker": "Woman in a red dress", "text": "Where are you going?", "timestamp": [0.32, 1.52]},
  {"speaker": "Man with a gray beard", "text": "To the station.", "timestamp": [2.08, 3.1]}
]
```

**3. Hide the subtitles** (optional, recommended for models that see the video; otherwise they can read the transcript off the screen)

```bash
python eval_DiaDemBench/redact_subtitles.py --video_dir DiaDemBench/videos --output_dir DiaDemBench/videos_nosub
```

**4. Run your model** on the clips and save one line per clip:

```json
{"video_id": "1", "speakers": [{"id": "A", "description": "woman in a red dress"}], "dialogue": [{"speaker": "A", "content": "Where are you going?", "timestamp": [0.3, 1.5]}]}
```

**5. Score.** Speakers are judged by Gemini 2.5 Flash, so an API key is needed. Always pass the original videos here:

```bash
export GEMINI_API_KEY=...
bash eval_DiaDemBench/run_scoring.sh predictions.jsonl DiaDemBench/annotations_timestamps.jsonl DiaDemBench/videos
```

For DiaCap on DiaDemBench-NoSub this prints, followed by tables for speaker count, off-screen speakers and so on:

```
                                             clips   REF / ASR / TIME
Valid outputs only (DiaCap paper protocol)    1039   71.43 / 78.99 / 76.59
All clips, including invalid outputs          1039   71.43 / 78.99 / 76.59
```

## Scores

Predicted and reference utterances are matched by their text. A matched pair counts for

- **REF** if both speaker descriptions mean the same person in the video,
- **ASR** by the similarity of the two texts,
- **TIME** if the start *and* the end are within 0.3 s of the reference.

Each score is an F1 over the clips, so missing and invented utterances both cost points.
[eval_DiaDemBench/README.md](eval_DiaDemBench/README.md) has the exact definitions, the other input formats (JSON text, free-form
captions), the GT-transcript setting, the format of the data files, and the differences from the original evaluation.
**REF scores are not comparable with those of the original DiaDemBench code**, mainly because the judge is set up differently.

## Results

DiaDemBench-NoSub, predicted transcript: no model gets the reference transcript. The numbers are those of the
[DiaCap paper](https://arxiv.org/abs/2611.33153). The code in this repository gives the same numbers from the judge verdicts saved
for the paper.

| Model | REF | ASR | TIME | Valid clips |
|---|---:|---:|---:|---:|
| *Proprietary* | | | | |
| Gemini 4 Argon | 70.93 | 77.41 | 42.76 | 1039 |
| Gemini 3.1 Pro | 69.18 | 76.57 | 23.54 | 1039 |
| Qwen3.5-Omni-Plus | 66.78 | 77.04 | 22.17 | 1035 |
| *Open-weight* | | | | |
| DiaCap (SFT + RL) | 71.70 | 78.99 | 76.59 | 1039 |
| DiaCap-E2E (SFT + RL) | 71.59 | 79.55 | 76.64 | 1039 |
| DiaCap-E2E (SFT) | 70.60 | 78.98 | 74.86 | 1037 |
| DiaCap (SFT) | 68.58 | 78.38 | 75.69 | 1039 |
| DiaDem | 63.79 | 75.62 | - | 1036 |
| MiMo-V2.6-Flash | 58.04 | 68.67 | 17.96 | 847 |
| Qwen3-Omni-Thinking | 52.76 | 74.29 | 22.52 | 972 |
| D-ORCA | 50.97 | 63.09 | 11.24 | 1039 |
| AVoCaDO | 42.44 | 53.80 | - | 1036 |
| ARC-Qwen-Video-Narrator | 33.90 | 49.75 | - | 1037 |
| Qwen2.5-Omni | 31.50 | 55.10 | 4.65 | 1020 |
| UGC-VideoCaptioner | 24.93 | 37.11 | - | 1031 |
| HumanOmniV2 | 15.37 | 23.03 | - | 1018 |

- Scores are computed on the valid outputs. This matters most for MiMo-V2.6-Flash, whose other 192 outputs were cut off or could not be
  parsed: on all 1,039 clips it has REF 54.77, ASR 63.63 and TIME 19.87. For every other model, REF changes by at most 0.6.
- Differences in REF of less than about 0.7 are within the variation of the judge. For example, the output shown in step 5 is a second
  judge run on the predictions of DiaCap (SFT + RL): REF 71.43 instead of 71.70, with the same ASR and TIME.
- DiaCap takes its transcript from Qwen3-Omni-Captioner, which hears only the audio. DiaCap-E2E and the other models transcribe
  the speech themselves. "-" means that the model predicts no timestamps.

## Credits and license

The benchmark, its videos and its annotations are the work of the [DiaDem](https://github.com/DiaDem-Captioner/DiaDem) authors. This
repository is a fork of theirs; everything about the DiaDem model is in [README_DiaDem.md](README_DiaDem.md).

The timestamps and subtitle positions in `eval_DiaDemBench/data/` are released under
[CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), like DiaDemBench itself: for research only, not for commercial use.
No videos and no reference texts are included here.

Please cite both papers:

```bibtex
@article{ji2026diacap,
  title={DiaCap: Jointly Learning Who Speaks When for Audiovisual Dialogue Captioning},
  author={Ji, Binfei and Cao, Zhiwen and Yang, Anqi and Seetharaman, Prem and Yang, Shuo and Kalarot, Ratheesh and Lin, Yingyan Celine and Xu, Mingze},
  journal={arXiv preprint arXiv:2611.33153},
  year={2026}
}

@article{chen2026diadem,
  title={DiaDem: Advancing Dialogue Descriptions in Audiovisual Video Captioning for Multimodal Large Language Models},
  author={Chen, Xinlong and Lin, Weihong and Hua, Jingyun and Yao, Linli and Ding, Yue and Li, Bozhou and Zeng, Bohan and Shi, Yang and Liu, Qiang and Zhang, Yuanxing and others},
  journal={arXiv preprint arXiv:2601.19267},
  year={2026}
}
```
