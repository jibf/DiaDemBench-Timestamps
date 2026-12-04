"""Gemini calls: the speaker judge (video + text) and the dialogue extractor (text only).

Two ways to reach Gemini, chosen with LLM_BACKEND:
  genai    (default) the google-genai SDK. Set GEMINI_API_KEY, or use Vertex AI with GOOGLE_GENAI_USE_VERTEXAI=true,
           GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION.
  openai   an OpenAI-compatible gateway in front of Gemini, e.g. LiteLLM. Set LLM_BASE_URL and LLM_API_KEY.

JUDGE_MODEL (gemini-2.5-flash) and EXTRACTOR_MODEL (gemini-2.5-pro) can be overridden, but scores obtained with another
judge are not comparable. A request that is answered by another model than the requested one is an error; note that a gateway
may report the requested name in any case.
"""
import base64
import functools
import json
import os
import re
import subprocess
import tempfile
import time

BACKEND = os.environ.get("LLM_BACKEND", "genai")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gemini-2.5-flash")
EXTRACTOR_MODEL = os.environ.get("EXTRACTOR_MODEL", "gemini-2.5-pro")

TEMPERATURE = 0
TOP_P = 0.001
SEED = 42
# The judge thinks as much as the model decides (about 600 tokens per clip). Do not limit it: with a budget of 128 tokens it
# rejects far more speakers, and REF drops by 13 points on the same predictions.
JUDGE_MAX_TOKENS = 2048
EXTRACTOR_MAX_TOKENS = 8192
EXTRACTOR_THINKING_BUDGET = 128
TIMEOUT_S = 600
MAX_RETRIES = 5

# The judge sees the whole clip with its audio; only the resolution is limited.
MIN_SHORT_EDGE, MAX_SHORT_EDGE = 256, 540


def load_video(path):
    """Bytes of the clip, re-encoded only if its short edge is outside [256, 540] pixels."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "json", path], capture_output=True, text=True, stdin=subprocess.DEVNULL, check=True)
    stream = json.loads(probe.stdout)["streams"][0]
    width, height = stream["width"], stream["height"]
    short = min(width, height)
    target = min(max(short, MIN_SHORT_EDGE), MAX_SHORT_EDGE)
    if target == short:
        with open(path, "rb") as f:
            return f.read()
    scale = target / short
    width, height = round(width * scale), round(height * scale)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "clip.mp4")
        resized = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", path, "-vf",
                                  f"scale={width + width % 2}:{height + height % 2}", "-c:a", "copy", out],
                                 capture_output=True, stdin=subprocess.DEVNULL)
        with open(out if resized.returncode == 0 else path, "rb") as f:
            return f.read()


class WrongModelError(RuntimeError):
    """The request was answered by another model than the requested one."""


def check_model(requested, served):
    """Providers may redirect requests for a retired model to a newer one without an error, which would change the scores."""
    name = requested.split("/")[-1]
    if served and not re.fullmatch(re.escape(name) + r"(-\d+|-preview.*)?", served.split("/")[-1]):
        raise WrongModelError(f"requested {requested}, but {served} answered. Scores from different judges are not comparable; "
                              "to use this model on purpose, set JUDGE_MODEL / EXTRACTOR_MODEL to it")


@functools.lru_cache(maxsize=1)
def _genai_client():
    from google import genai
    return genai.Client()


def _call_genai(model, prompt, video, max_tokens, thinking_budget):
    from google.genai import types
    off = [types.SafetySetting(category=c, threshold=types.HarmBlockThreshold.OFF) for c in (
        types.HarmCategory.HARM_CATEGORY_HATE_SPEECH, types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT, types.HarmCategory.HARM_CATEGORY_HARASSMENT)]
    thinking = None if thinking_budget is None else types.ThinkingConfig(thinking_budget=thinking_budget)
    config = types.GenerateContentConfig(temperature=TEMPERATURE, top_p=TOP_P, seed=SEED, max_output_tokens=max_tokens,
                                         safety_settings=off, thinking_config=thinking)
    contents = [prompt]
    if video is not None:
        contents.append(types.Part.from_bytes(data=video, mime_type="video/mp4"))
    response = _genai_client().models.generate_content(model=model, contents=contents, config=config)
    check_model(model, response.model_version)
    return response.text


def _call_openai(model, prompt, video, max_tokens, thinking_budget):
    import httpx
    content = [{"type": "text", "text": prompt}]
    if video is not None:
        url = "data:video/mp4;base64," + base64.b64encode(video).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    payload = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
               "temperature": TEMPERATURE, "top_p": TOP_P, "seed": SEED}
    if thinking_budget is not None:  # the parameter of LiteLLM, which ignores Gemini's own thinking_config
        payload["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
    response = httpx.post(os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions", json=payload,
                          headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
                          timeout=httpx.Timeout(TIMEOUT_S, connect=15))
    response.raise_for_status()
    body = response.json()
    check_model(model, body.get("model"))
    return body["choices"][0]["message"]["content"]


def generate(model, prompt, video=None, max_tokens=JUDGE_MAX_TOKENS, thinking_budget=None):
    """The model's answer ("" if it returned no text), or None if the request kept failing. thinking_budget None = model default."""
    call = {"genai": _call_genai, "openai": _call_openai}[BACKEND]
    for attempt in range(MAX_RETRIES):
        try:
            return (call(model, prompt, video, max_tokens, thinking_budget) or "").strip()
        except WrongModelError:
            raise
        except Exception as e:  # noqa: BLE001  network, quota and server errors are all retried
            error = f"{type(e).__name__}: {str(e)[:300]}"
        if attempt + 1 < MAX_RETRIES:
            time.sleep(3 * 2 ** attempt)
    print(f"{model}: giving up after {MAX_RETRIES} attempts ({error})", flush=True)
    return None
