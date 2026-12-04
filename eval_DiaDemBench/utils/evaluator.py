import os
import re

from . import llm
from .metric_utils import (
    clean_conversations,
    flexible_longest_common_subsequence,
    merge_window,
    prepare_prompt,
)


def dialogue_extraction(video_description):
    """Free-form caption -> ['speaker description: "utterance"', ...], or None if the extractor failed."""
    prompt_template = """You are a highly skilled assistant specializing in extracting conversational dialogue from text.
Your task is to carefully analyze the given description of a video and accurately identify and extract all dialogue content within it.
Please directly output the dialogue in the following format without adding any other content. If no dialogue is present, state: "None."

Dialogue format:
Speaker A Description: "Dialogue from speaker A."
Speaker B Description: "Dialogue from speaker B."
Speaker A Description: "Further dialogue..."

Guidelines:
- The speaker descriptions (e.g., "person in red dress") must be derived from the video description.
- Ensure the descriptions are **accurate and distinguishable first**, and **concise** second.
- - The same speaker must always use exactly the same description, and different speakers must have different descriptions.
- Only include dialogue content; do not infer or add lines not explicitly present.

Video description:
{}
"""
    answer = llm.generate(llm.EXTRACTOR_MODEL, prompt_template.format(video_description),
                          max_tokens=llm.EXTRACTOR_MAX_TOKENS, thinking_budget=llm.EXTRACTOR_THINKING_BUDGET)
    if not answer:
        return None
    return [] if answer.startswith("None") else answer.split("\n")


def judge_speakers(video_path, pairs, retries=3):
    """Does each (predicted, reference) description pair refer to the same person in the clip? -> [bool], or None.

    All pairs of a clip go into one request. If the judge keeps returning the wrong number of verdicts, the pairs are
    judged one by one.
    """
    video = llm.load_video(video_path)

    def ask(batch):
        """As many verdicts as the judge returned; None if the request itself failed."""
        answer = llm.generate(llm.JUDGE_MODEL, prepare_prompt(batch), video=video)
        return None if answer is None else [v == "yes" for v in re.findall(r"\b(?:yes|no)\b", answer.lower())]

    for _ in range(retries):
        verdicts = ask(pairs)
        if verdicts is None:
            return None
        if len(verdicts) == len(pairs):
            return verdicts
    result = []
    for pair in pairs:
        for _ in range(retries):
            verdicts = ask([pair])
            if verdicts is None:
                return None
            if verdicts:
                break
        else:
            return None
        result.append(verdicts[0])
    return result


def eval_one_sample(video_id, video_dir, dt_list, gt_list, dt_windows, gt_windows, judge=judge_speakers):
    """Match the predicted and reference dialogue of one clip and judge the speakers of the matched utterances.

    dt_list / gt_list: ["speaker: utterance", ...]; dt_windows / gt_windows: [start, end] or None for each line.
    Returns (gt_num, dt_num, matched_results); all None if the judge failed.
    """
    dt_list, dt_kept = clean_conversations(dt_list)
    gt_list, gt_kept = clean_conversations(gt_list)
    dt_windows = [dt_windows[i] for i in dt_kept]
    gt_windows = [gt_windows[i] for i in gt_kept]

    dt_num = len(dt_list)
    gt_num = len(gt_list)

    if dt_num == 0 or gt_num == 0:
        return gt_num, dt_num, []

    _, indices = flexible_longest_common_subsequence(dt_list, gt_list)

    for item in indices:
        dt_num = dt_num - (len(item["dt_indices"]) - 1)
        gt_num = gt_num - (len(item["gt_indices"]) - 1)

    if len(indices) == 0:
        return gt_num, dt_num, []

    # Each distinct pair of descriptions is judged once, so the same two speakers always get the same verdict.
    speakers = [(dt_list[item["dt_indices"][0]][0], gt_list[item["gt_indices"][0]][0]) for item in indices]
    pairs = list(dict.fromkeys(speakers))
    verdicts = judge(os.path.join(video_dir, video_id + ".mp4"), pairs)
    if verdicts is None:
        return None, None, None
    verdicts = dict(zip(pairs, verdicts))

    matched_results = []
    for item, pair in zip(indices, speakers):
        matched_results.append({
            "dt": " ".join(dt_list[i][1] for i in item["dt_indices"]).strip(),
            "gt": " ".join(gt_list[i][1] for i in item["gt_indices"]).strip(),
            "dt_indices": [dt_kept[i] for i in item["dt_indices"]],
            "gt_indices": [gt_kept[i] for i in item["gt_indices"]],
            "dt_speaker": pair[0],
            "gt_speaker": pair[1],
            "edit_similarity_score": item["score"],
            "sbj_judge": "yes" if verdicts[pair] else "no",
            "dt_window": merge_window(dt_windows, item["dt_indices"]),
            "gt_window": merge_window(gt_windows, item["gt_indices"]),
        })
    return gt_num, dt_num, matched_results
