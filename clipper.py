#!/usr/bin/env python3
"""Long video (movie/series/podcast) -> short 9:16 edits of only the most gripping scenes
(or a complete story, or hook + cliffhanger), with catchy subtitles and music -> optional upload.

  python clipper.py movie.mp4 --clips 3 [--from 0:20:00 --to 0:50:00] [--upload]

Needs: ffmpeg, `pip install faster-whisper`, env GEMINI_API_KEY.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

START_PAD, END_PAD = 0.08, 0.20   # seconds of breathing room around speech
MAX_GAP = 1.2                     # pauses longer than this are cut out (no dead air)
HOOK_SECONDS = 3.5                # how long the on-screen hook text stays
FINAL_PAD = 0.15                  # tail kept after the very last word (a tight, hard cut)
FADE_OUT = 0.12                   # tiny audio-only fade so the cut does not click (no fade to black)

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
TOKEN_URL = "https://oauth2.googleapis.com/token"
YT_API = "https://www.googleapis.com/youtube/v3"
UPLOAD_URL = ("https://www.googleapis.com/upload/youtube/v3/videos"
              "?uploadType=resumable&part=snippet,status")


# ------------------------------------------------------------------ safety + music settings
SAFE = {"on": True, "level": "strict"}   # family-friendly filter: strict, standard or off
AVOID = set()                     # sentence ids already used by other clips in a mixed run
FORMATS = ["highlights", "story", "cliffhanger", "scene"]
BOUNDS = {"highlights": (20, 50), "story": (60, 120), "cliffhanger": (30, 75), "scene": (20, 45)}
MOODS = ["tense", "dark", "mysterious", "emotional", "sad", "epic", "inspiring", "funny", "upbeat", "calm"]
MOOD_WORDS = {"tense": ["tense", "suspense", "thriller", "tension"], "dark": ["dark", "horror", "ominous"],
              "mysterious": ["mystery", "mysterious", "eerie"], "emotional": ["emotional", "emotion", "touching"],
              "sad": ["sad", "melancholy", "sorrow"], "epic": ["epic", "cinematic", "heroic", "trailer"],
              "inspiring": ["inspiring", "uplifting", "hopeful", "motivational"],
              "funny": ["funny", "comedy", "quirky", "playful"], "upbeat": ["upbeat", "happy", "energetic"],
              "calm": ["calm", "ambient", "chill", "relaxing"]}
# words that are never used on screen, whatever the AI says (a backstop for the AI's own judgement)
BLOCK_RE = re.compile(
    r"\b(sex\w*|porn\w*|nude|nudity|naked|erotic\w*|orgasm\w*|rape\w*|rapist\w*|molest\w*|incest\w*|"
    r"prostitut\w*|fetish\w*|masturbat\w*|blowjob|cocaine|heroin|meth|methamphetamine|marijuana|cannabis|"
    r"weed|overdos\w*|junkie\w*|opioid\w*|fentanyl|lsd|mdma|ecstasy|suicid\w*|kill yourself|self[- ]harm\w*|"
    r"gore|gory)\b", re.I)
SAFETY_STRICT = ("FAMILY-FRIENDLY ONLY. Never use any sentence or moment that involves sexual content, innuendo "
                 "or nudity; drug use, drug dealing or alcohol abuse; graphic violence, gore or torture; suicide or "
                 "self-harm; hate speech, slurs or harassment; or strong profanity. Pick only broadly interesting, "
                 "advertiser-friendly moments: mystery, surprise, drama, humour, emotion, achievement, discovery, "
                 "danger without gore. If a great-looking moment breaks these rules, skip it.")
SAFETY_STANDARD = ("FAMILY-FRIENDLY ONLY (standard level). Never use any sentence or moment that involves sexual "
                   "content, innuendo or nudity; drug use or dealing; graphic gore or torture shown in detail; "
                   "suicide or self-harm; or hate speech, slurs or harassment. Non-graphic violence, crime, danger "
                   "and dark themes in a story are acceptable. If a great-looking moment breaks these rules, skip it.")
UNSAFE_TOPICS = {"strict": "sexual content, drugs or drug use, graphic violence or gore, self-harm or suicide, or hate and harassment",
                 "standard": "sexual content, drugs or drug use, graphic gore, self-harm or suicide, or hate and harassment"}
UNSAFE_CLIP = {"strict": "sexual content or innuendo, nudity, drug use or promotion, graphic violence or gore, self-harm or suicide, hate or harassment, or strong profanity",
               "standard": "sexual content or innuendo, nudity, drug use or promotion, graphic gore or torture, self-harm or suicide, or hate or harassment"}


def mood_rule():
    text = ("Choose one \"mood\" for the background music that fits the clip's scenes. It must be exactly one of: "
            + ", ".join(MOODS) + ".")
    text += ("\n\nTHE ENDING MUST BE TIGHT: the LAST sentence of every clip must be short (under 4 seconds) and the "
             "strongest or most intriguing line of the clip, and NOTHING may follow it: no reaction filler, no trailing "
             "explanation, no 'okay' or 'so'. The clip stops the instant that line lands.")
    rules = SAFETY_STANDARD if SAFE["level"] == "standard" else SAFETY_STRICT
    text = text + ("\n\n" + rules if SAFE["on"] else "")
    if AVOID:
        text += ("\n\nSentences tagged [already used in another clip] belong to other clips of the same video. "
                 "Prefer different sentences: at most about 20% of a clip may reuse them.")
    return text


def norm_mood(value):
    m = str(value or "").strip().lower()
    if m in MOODS:
        return m
    for mood, words in MOOD_WORDS.items():
        if m in words:
            return mood
    return "tense"


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ http utils
def http_json(url, data=None, headers=None, form=None, timeout=300):
    hdrs = dict(headers or {})
    if form is not None:
        body = urllib.parse.urlencode(form).encode()
        hdrs["Content-Type"] = "application/x-www-form-urlencoded"
    elif data is not None:
        body = json.dumps(data).encode()
        hdrs["Content-Type"] = "application/json"
    else:
        body = None
    req = urllib.request.Request(url, data=body, headers=hdrs,
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}")


# ---------------------------------------------------------------- transcription
def hms(s):
    """'90' / '1:30' / '1:30:00' -> seconds."""
    if s in (None, ""):
        return None
    sec = 0.0
    for p in str(s).split(":"):
        sec = sec * 60 + float(p)
    return sec


def probe_size(src):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=p=0", str(src)], capture_output=True, text=True)
    try:
        w, h = out.stdout.strip().split(",")[:2]
        return int(w), int(h)
    except ValueError:
        return 1920, 1080


def has_audio(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                          "stream=codec_type", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return "audio" in out.stdout


def probe_duration(src):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(src)], capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        sys.exit("Could not read the video (is ffmpeg installed?)")


def extract_wav(src, wav, start, length):
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    if length:
        cmd += ["-t", f"{length:.3f}"]
    subprocess.run(cmd + ["-i", str(src), "-vn", "-ac", "1", "-ar", "16000", str(wav)],
                   check=True)


def run_whisper(wav, model_size, language, offset):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("pip install faster-whisper")
    try:
        import ctranslate2
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:
        device = "cpu"
    log(f"Transcribing on {device} (model={model_size}). Slow on CPU: use --from/--to ...")
    model = WhisperModel(model_size, device=device,
                         compute_type="float16" if device == "cuda" else "int8")
    # Load the 16 kHz mono wav ourselves. This skips faster-whisper's own audio
    # decoder (PyAV), which breaks when the PyAV version doesn't match.
    import wave
    import numpy as np
    with wave.open(str(wav), "rb") as f:
        raw = f.readframes(f.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    segs, _ = model.transcribe(audio, language=language, word_timestamps=True,
                               vad_filter=True)
    words = []
    for n, seg in enumerate(segs, 1):
        for w in seg.words or []:
            t = w.word.strip()
            if t:
                words.append([t, round(w.start + offset, 3), round(w.end + offset, 3)])
        if n % 50 == 0:
            log(f"  ...{(seg.end + offset) / 60:.0f} min done")
    return words


def get_transcript(src, model_size, language, t_from, t_to):
    duration = probe_duration(src)
    start = t_from or 0.0
    end = min(t_to or duration, duration)
    tag = re.sub(r"[^a-z0-9.]+", "-", f"{model_size}-{start:.0f}-{end:.0f}")
    cache = src.with_name(f"{src.name}.{tag}.transcript.json")
    if cache.exists():
        log(f"Using cached transcript: {cache.name}")
        return json.loads(cache.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        extract_wav(src, wav, start, end - start if (t_from or t_to) else None)
        words = run_whisper(wav, model_size, language, start)
    data = {"duration": duration, "words": words}
    try:
        cache.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        pass
    return data


def make_units(words, max_words=16, gap=0.7):
    """Group words into sentence-like units the AI can pick from."""
    units, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        ends = w[0].rstrip("\"'”’)").endswith((".", "?", "!", "…"))
        if ends or len(cur) >= max_words or nxt is None or nxt[1] - w[2] > gap:
            units.append({"id": len(units), "start": cur[0][1], "end": cur[-1][2],
                          "text": " ".join(x[0] for x in cur), "words": cur})
            cur = []
    for u in units:
        u["flag"] = bool(BLOCK_RE.search(u["text"]))
    return units


# ----------------------------------------------------------------------- Gemini
def fmt_time(s):
    m, sec = divmod(int(s), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02}:{sec:02}"


def transcript_text(units):
    return "\n".join(
        f"[{u['id']}] ({fmt_time(u['start'])}, {u['end'] - u['start']:.1f}s) "
        + ("[sensitive line, never use]" if SAFE["on"] and u.get("flag") else u["text"])
        + (" [already used in another clip]" if u["id"] in AVOID else "") for u in units)


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    starts = [i for i in (text.find("["), text.find("{")) if i != -1]
    return json.loads(text[min(starts):max(text.rfind("]"), text.rfind("}")) + 1])


FALLBACK_MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"]
_working = {}                      # remembers which model answered, to skip dead ones


def ask_gemini(prompt, model_name, fatal=True):
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY (free key: aistudio.google.com/apikey)")
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.6}}
    order = []
    for m in ([_working["m"]] if "m" in _working else []) + [model_name] + FALLBACK_MODELS:
        if m and m not in order:
            order.append(m)
    err = None
    for m in order:
        attempt, tries = 0, 2
        while attempt < tries:
            attempt += 1
            try:
                r = http_json(GEMINI_URL.format(model=m), data=body,
                              headers={"x-goog-api-key": key})
                parts = r["candidates"][0]["content"]["parts"]
                out = parse_json("".join(p.get("text", "") for p in parts))
                if _working.get("m") != m:
                    log(f"Using Gemini model: {m}")
                _working["m"] = m
                return out
            except Exception as e:
                err = e
                msg = str(e)
                log(f"Gemini ({m}) attempt {attempt} failed: {msg[:200]}")
                if "HTTP 404" in msg or "NOT_FOUND" in msg:
                    break                      # model retired: try the next one
                busy = any(x in msg for x in ("HTTP 503", "UNAVAILABLE", "HTTP 429", "HTTP 500"))
                if busy:                       # overloaded: wait and try this model again before downgrading
                    tries = 5
                    time.sleep(min(15 * attempt, 60))
                else:
                    time.sleep(3)
    if fatal:
        sys.exit(f"Gemini failed on every model: {err}")
    return None


def analyse_story(units, model):
    """Pass 1: understand the whole story. Returns (outline text, info about topic safety and interest)."""
    prompt = f"""You are a story analyst. Below is the transcript of a movie, series or video, one spoken sentence per line: [id] (time, duration) text.

List the key story beats in order (about 15-30 for a feature film). For each beat give:
{{"first_id": int, "last_id": int, "summary": "what happens, naming who is involved", "tension": 1-10, "kind": "setup|conflict|threat|twist|reveal|emotional|funny|cliffhanger"}}
Also give "premise": one sentence describing the whole story.
Also judge the video as a whole for a general audience:
- "interest": 1-10, how interesting and engaging the topic is for a broad audience.
- "safety": {{"ok": true or false, "why": "short reason"}}. ok is false ONLY if the video is MAINLY about {UNSAFE_TOPICS[SAFE["level"] if SAFE["level"] in UNSAFE_TOPICS else "strict"]}. A few passing mentions do not make it unsafe.

Return ONLY JSON: {{"premise": "...", "interest": 7, "safety": {{"ok": true, "why": ""}}, "beats": [...]}}

TRANSCRIPT:
{transcript_text(units)}"""
    res = ask_gemini(prompt, model, fatal=False)
    info = {"ok": True, "why": "", "interest": None}
    if isinstance(res, dict):
        sf = res.get("safety")
        if isinstance(sf, dict):
            info["ok"] = sf.get("ok") is not False
            info["why"] = str(sf.get("why") or "")
        try:
            info["interest"] = float(res.get("interest"))
        except (TypeError, ValueError):
            pass
    if isinstance(res, dict) and res.get("beats"):
        beats = "\n".join(
            f"- ids {b.get('first_id')}-{b.get('last_id')} [{b.get('kind')}, tension {b.get('tension')}]: {b.get('summary')}"
            for b in res["beats"] if isinstance(b, dict))
        return f"Premise: {res.get('premise', '')}\n{beats}", info
    return "(no story outline available)", info


def compose_cliffhanger(units, outline, n, lo, hi, model, max_span_min=0):
    """Pass 2: build mini-stories engineered to hold attention to the last second."""
    span_rule = (f"\n- Keep every clip inside ONE stretch of the story: all sentences of a clip must have "
                 f"timestamps within {max_span_min:g} minutes of each other. Do not jump across the film."
                 if max_span_min > 0 else "")
    prompt = f"""You are the world's best short-form editor. Your clips are watched to the very end because every second earns the next one. You are making {n} candidate clips (YouTube Shorts / TikTok) from a movie, series or video. Only the best will be kept, so make each one excellent.

STORY OUTLINE (so you understand the whole story):
{outline}

Each clip is an ordered list of sentence ids, played in the order you give. Build every clip like this:

1. HOOK (first 1-2 sentences, 5 seconds at most): the single most gripping line in the whole story: a shocking confession, a threat, an accusation, a secret, an impossible question, a twist. It must make a stranger think "WHAT? who? why?" within 2 seconds. It may come from late in the story. Pick a SHORT punchy line (under 6 seconds). Never open with greetings, thanks, small talk or slow setup.
2. OPEN LOOP: the hook must raise a question that stays unanswered until the very end. Viewers stay to get the answer.
3. CONTEXT (1-3 short sentences) from EARLIER scenes, only what a stranger needs to understand who is involved and what is at stake. You may combine up to 3 different scenes. Resolve vague "he/she/they" so it is clear who is who.
4. ESCALATION: every few seconds something NEW must happen (a reveal, a threat, a lie exposed, a reversal, an emotional spike). Each beat must be MORE tense than the last. Cut every slow, explanatory or repeated sentence. Prefer short punchy lines and quick back-and-forth between speakers.
5. CLIFFHANGER (last 1-2 sentences): end at the PEAK of tension, one beat BEFORE the answer: an unanswered question, a threat hanging, a door about to open, a decision not yet revealed. NEVER include the answer to the open loop and never end on a calm or resolved line.

If the video is not a story (a lecture, podcast, tutorial, interview), adapt the same shape: hook = the most surprising claim or question, then the minimum context, then build curiosity, and end with the key question or teaser left unanswered.

Rules:
- Total length per clip: {lo}-{hi} seconds (add up the durations). Shorter and denser beats longer.
- Use only ids from the transcript. Never invent ids. Different clips must use different sentences.
- Avoid credits, filler, greetings, exposition dumps and any line that deflates the tension.{span_rule}
- Each clip must make sense on its own, with a hook, rising tension and a hanging end.

{mood_rule()}

Return ONLY a JSON array:
[{{"title": "curiosity-driven title under 70 characters, no spoilers", "hook_text": "3-7 word ALL CAPS on-screen teaser that creates a curiosity gap, e.g. HE LIED TO EVERYONE", "description": "one or two sentences that tease without spoiling", "hashtags": ["..."], "mood": "tense", "ids": [80, 81, 12, 13, 14, 45, 46, 47], "cliffhanger": "the unanswered question the clip ends on"}}]
Write title, hook_text and description in the language of the dialogue.

TRANSCRIPT:
{transcript_text(units)}"""
    res = ask_gemini(prompt, model)
    return res if isinstance(res, list) else []


def compose_story(units, outline, n, lo, hi, model):
    """Pass 2 (story style): each short retells the whole story from start to end."""
    prompt = f"""You are the world's best short-form editor. Make {n} candidate SHORTS that each tell a COMPLETE STORY from beginning to end in {lo}-{hi} seconds. A viewer who has never seen the video must understand the whole story, feel it is finished and satisfying, and be unable to stop watching. Only the best candidates will be kept.

STORY OUTLINE (so you understand the whole story):
{outline}

Build each clip as a condensed retelling in CHRONOLOGICAL order (ids ascending) of the whole story, from the very beginning of the video to its real ending:
1. COLD OPEN (optional, ONE short sentence, under 5 seconds): the single most shocking or intriguing line from LATER in the story, shown first as a teaser. Put its id in "cold_open_ids" and do not repeat it in "ids". Skip it if the opening already hooks.
2. SETUP (about the first 10-15 seconds): who the main people are, what they want, what normal looks like. Start from the actual beginning of the video and make the very first line grab attention.
3. INCITING INCIDENT: the event that starts the trouble.
4. RISING CONFLICT (most of the clip): the 3-5 strongest beats in order, each MORE intense than the last. From each beat take only the best 1-3 sentences: the most emotional, shocking, surprising or funny ones.
5. CLIMAX: the peak confrontation, twist or decision.
6. ENDING: the real outcome from the end of the video. It must resolve what the story set up, so the story feels complete and satisfying.

If the video is not a story (a lecture, podcast, tutorial, interview), keep the same shape: the opening question or topic, the key steps or ideas in order, the strongest moments, and the conclusion or answer at the end.

Rules:
- Total length per clip: {lo}-{hi} seconds (add up the durations). Never shorter than {lo} seconds.
- The clip must span the video from its start to its end, not just one part of it.
- Use only ids from the transcript. Never invent ids. Cut greetings, filler, repeated lines, slow explanations and anything that does not move the story forward.
- Every few seconds something new must happen. Keep sentences short and punchy where possible.
- Make sure the viewer always knows who is who (include the line that names or introduces each key person).
- If you make more than one clip, each takes a different angle (a different character's arc, a different conflict, or a different selection of the best scenes) but each is still a complete story from beginning to end.

{mood_rule()}

Return ONLY a JSON array:
[{{"title": "curiosity-driven title under 70 characters, no spoilers", "hook_text": "3-7 word ALL CAPS on-screen teaser that creates a curiosity gap", "description": "one or two sentences that tease the story", "hashtags": ["..."], "mood": "tense", "cold_open_ids": [210], "ids": [3, 4, 9, 12, 40, 41, 77, 78, 150, 151, 198, 199], "ending": "how the story ends, in one sentence"}}]
Write title, hook_text, description and ending in the language of the dialogue.

TRANSCRIPT:
{transcript_text(units)}"""
    res = ask_gemini(prompt, model)
    return res if isinstance(res, list) else []


def compose_highlights(units, outline, n, lo, hi, model, auto=False):
    """Pass 2 (highlights style): a rapid edit of only the most gripping moments."""
    how_many = (f"UP TO {n} different edits. Make only as many as you have enough truly great, unused moments for: "
                f"if the video only supports 2 great edits, return 2. Never pad, never repeat a moment."
                if auto else f"{n} candidate edits")
    prompt = f"""You are the world's best short-form editor. Make {how_many} (YouTube Shorts) from a movie, series or video. An edit is NOT a story and does NOT need to explain the plot. It is a rapid sequence of ONLY the most gripping moments: scenes that make a stranger stop scrolling and keep watching to the very end.

STORY OUTLINE (to know where the big moments are):
{outline}

What counts as a great moment (intensity 8-10 only): a shocking reveal or confession, a threat, a heated argument or confrontation, a powerful emotional line, a perfect comeback or one-liner, a big laugh, a twist, a moment of danger or desperate suspense. SKIP everything average: greetings, explanations, plot logistics, small talk, flat or slow scenes, repeated lines.

THE FIRST 3 SECONDS DECIDE EVERYTHING. Most viewers swipe away in the first seconds, so:
- The first moment must start mid-action on its strongest, shortest line. The very first sentence must be SHORT (under 3 seconds) and instantly intriguing: a shocking statement, a threat, an accusation, a surprising fact or a question. No greetings, no "so", no setup, no sentence that needs context.
- The very first frame must already show tension or surprise, never a slow lead-in.
- "hook_text" is shown on screen from the first frame. It must be a specific, curiosity-driven question or claim of 3-6 words in ALL CAPS about THIS clip, never generic like "WATCH THIS".

Length: shorter and denser keeps viewers. Each edit should be {lo}-{hi} seconds, made of 4-8 moments. A moment is a few CONSECUTIVE sentences (usually 1-4 sentences, 3-7 seconds) that work on their own: include the line that sets up the punch AND the punch or reaction so the moment lands. Never cut in the middle of an exchange. Rate each moment's intensity from 1 to 10 honestly and be strict: most moments in any film are below 7. Include ONLY moments you rate 8 or higher.

Order the moments for maximum watch time (not chronologically):
- Start with your single strongest moment (the hook).
- Then alternate energy (shock, then a laugh, then emotion, then tension) so it never gets flat or repetitive. Each next moment should feel at least as strong as the one before. Something new must happen every few seconds.
- End on the most powerful or most intriguing moment of all.

Rules:
- If there are not enough truly great moments, make the edit shorter. NEVER pad with weak moments: quality beats length.
- No intro, no recap, no context scenes.
- Use only ids from the transcript. Never invent ids. Different edits use different moments.

{mood_rule()}

Return ONLY a JSON array:
[{{"title": "curiosity-driven title under 70 characters, no spoilers", "hook_text": "3-6 word ALL CAPS on-screen teaser", "description": "one or two sentences that tease", "hashtags": ["..."], "mood": "tense", "moments": [{{"ids": [120, 121], "intensity": 9, "why": "confession that changes everything"}}, {{"ids": [33, 34, 35], "intensity": 8, "why": "perfect comeback"}}]}}]
Write title, hook_text and description in the language of the dialogue.

TRANSCRIPT:
{transcript_text(units)}"""
    res = ask_gemini(prompt, model)
    return res if isinstance(res, list) else []


def compose_scene(units, outline, n, lo, hi, model, auto=False):
    """Pass 2 (scene style): one standout scene, cut tight."""
    how_many = (f"UP TO {n} different clips. Make only as many as there are truly great scenes; never pad."
                if auto else f"{n} candidate clips")
    prompt = f"""You are the world's best short-form editor. Make {how_many} (YouTube Shorts) from a movie, series or video. Each clip is ONE standout SCENE: a continuous stretch of dialogue that works completely on its own and is gripping from the first line to the last.

STORY OUTLINE (to find the best scenes):
{outline}

How to pick and cut a scene:
- Choose scenes with a clear dramatic engine: a confrontation, a confession, a negotiation, a trap, a funny misunderstanding, an emotional breaking point, a surprise.
- START at the moment the tension begins, on a short intriguing line (under 3-4 seconds). Skip greetings, walking in and small talk.
- Let it build with quick back-and-forth and END right after the line or reaction that lands the punch. Do not trail off.
- The ids must be consecutive, or nearly so (you may skip 1-2 dull sentences). Never jump to a different scene.
- Length {lo}-{hi} seconds in total (add up the durations).
- A stranger must understand the situation within 5 seconds from the words alone.
- Use only ids from the transcript. Never invent ids. Different clips use different scenes.

{mood_rule()}

Return ONLY a JSON array:
[{{"title": "curiosity-driven title under 70 characters, no spoilers", "hook_text": "3-6 word ALL CAPS on-screen teaser", "description": "one or two sentences that tease", "hashtags": ["..."], "mood": "tense", "ids": [88, 89, 90, 91, 92, 93, 94], "ending": "the line or reaction that lands the punch"}}]
Write title, hook_text, description and ending in the language of the dialogue.

TRANSCRIPT:
{transcript_text(units)}"""
    res = ask_gemini(prompt, model)
    return res if isinstance(res, list) else []


def compose_clips(units, outline, n, lo, hi, model, max_span_min=0, style="highlights", auto=False):
    if style == "scene":
        return compose_scene(units, outline, n, lo, hi, model, auto)
    if style == "highlights":
        return compose_highlights(units, outline, n, lo, hi, model, auto)
    if style == "story":
        return compose_story(units, outline, n, lo, hi, model)
    return compose_cliffhanger(units, outline, n, lo, hi, model, max_span_min)


def normalise_highlights(p, units, min_intensity=8):
    """Keep only moments Gemini rated gripping enough; moment order is the edit order."""
    groups = []
    for m in p.get("moments") or []:
        if not isinstance(m, dict):
            continue
        try:
            if float(m.get("intensity", 0)) < min_intensity:
                continue
        except (TypeError, ValueError):
            continue
        ids = sorted(valid_ids(m.get("ids"), units))
        if ids:
            groups.append(ids)
    p["groups"] = groups
    p["ids"] = [i for g in groups for i in g]


def normalise_story(p, units):
    """Story clips play in time order; only an optional cold-open teaser comes first."""
    cold = valid_ids(p.get("cold_open_ids"), units)[:2]
    main = sorted(i for i in set(valid_ids(p.get("ids"), units)) if i not in cold)
    p["cold"] = cold
    p["ids"] = cold + main


def valid_ids(raw, units):
    ids = []
    for i in raw or []:
        try:
            i = int(i)
        except (TypeError, ValueError):
            continue
        if 0 <= i < len(units) and i not in ids:
            ids.append(i)
    return ids


def review_clips(units, picks, model, style="highlights"):
    """Pass 3: a harsh critic scores each clip and trims it (never adds)."""
    blocks = []
    for k, p in enumerate(picks):
        if style == "story":
            normalise_story(p, units)
        elif style != "highlights":
            p["ids"] = valid_ids(p.get("ids"), units)
        fmt = lambda i: (f"[{i}] ({units[i]['end'] - units[i]['start']:.1f}s) {units[i]['text']}"
                         + (" (cold open teaser)" if i in p.get("cold", []) else ""))
        if style == "highlights":      # show moments separated by a blank line
            body = "\n\n".join("\n".join(fmt(i) for i in g) for g in p.get("groups", []))
        else:
            body = "\n".join(fmt(i) for i in p["ids"])
        blocks.append(f"CLIP {k} - {p.get('title', '')}\n{body}")
    if style == "highlights":
        judge = """- hook: is the FIRST moment impossible to scroll past? Its first sentence must be short (under 3-4 seconds), start mid-action and make a stranger curious instantly. Give 4 or less to any opening with a greeting, setup, a long sentence or something that needs context. (10 = shocking, funny or intense within 2 seconds)
- grip: is EVERY moment truly gripping, would a stranger rewatch it? One weak or average moment lowers this score a lot. (10 = every moment is a banger)
- pace: energy and variety: shock, laugh, emotion, tension alternate, no flat stretch, each cut at least as strong as the one before, and it ends on the strongest moment
- sense: is each moment understandable on its own (the setup and the punch are both there, nothing cut mid-exchange)?"""
        fix = "You may improve a clip ONLY by dropping weak moments and reordering the moments already in it (strongest first, build energy, end on the most powerful). Moments are separated by a blank line: keep or drop WHOLE moments and never remove lines from the middle of one. Never add ids. You may also rewrite \"hook_text\" (3-7 word ALL CAPS teaser)."
        mid_key = "grip"
        keys = '"hook": 1-10, "grip": 1-10, "pace": 1-10, "sense": 1-10'
        w = (0.30, 0.35, 0.20, 0.15)
    elif style == "scene":
        judge = """- hook: does the very first line grab attention within 2 seconds? It must start where the tension begins, never with a greeting or lead-in. (10 = impossible to scroll past)
- payoff: does the scene build and then LAND a clear punch, laugh, reveal or emotional peak right at the end, with nothing trailing after it? (10 = the last line is the best line)
- pace: quick back-and-forth, nothing slow, no dead lines in the middle
- sense: could a stranger understand the situation within 5 seconds from the words alone?"""
        fix = "You may improve a clip ONLY by dropping sentences already in it: trim any lead-in at the start, dull lines in the middle, and anything after the punch. Keep the order; never add ids. You may also rewrite \"hook_text\" (3-6 word ALL CAPS teaser)."
        mid_key = "payoff"
        keys = '"hook": 1-10, "payoff": 1-10, "pace": 1-10, "sense": 1-10'
        w = (0.30, 0.30, 0.20, 0.20)
    elif style == "story":
        judge = """- hook: does the very first line grab attention within 2 seconds? (10 = impossible to scroll past)
- arc: is it a COMPLETE story? Clear beginning, rising conflict, a climax, and a real ending that resolves what was set up (10 = feels like a whole short film)
- pace: does something new happen every 5-8 seconds, with no slow or filler lines?
- sense: could a stranger who has not seen the film follow who is involved and what is at stake?"""
        fix = "You may improve a clip ONLY by dropping sentences already in it (slow, confusing, repeated or weak lines), including any sentences that come after the strongest closing line. Keep the order; never add ids. You may also rewrite \"hook_text\" (3-7 word ALL CAPS teaser)."
        mid_key = "arc"
        keys = '"hook": 1-10, "arc": 1-10, "pace": 1-10, "sense": 1-10'
        w = (0.25, 0.30, 0.20, 0.25)
    else:
        judge = """- hook: does the very first line grab attention within 2 seconds? (10 = impossible to scroll past)
- suspense: does tension rise, and does the LAST sentence leave a question, threat or reveal hanging with NO resolution?
- pace: does something new happen every 5-8 seconds, with no slow or filler lines?
- sense: could a stranger who has not seen the film follow who is involved and what is at stake?"""
        fix = "You may improve a clip ONLY by reordering or dropping sentences already in it: move the strongest line to the start, drop slow, confusing or repeated sentences, and drop the last sentences if they resolve the suspense. Never add new ids. You may also rewrite \"hook_text\" (3-7 word ALL CAPS teaser)."
        mid_key = "suspense"
        keys = '"hook": 1-10, "suspense": 1-10, "pace": 1-10, "sense": 1-10'
        w = (0.35, 0.25, 0.20, 0.20)
    prompt = f"""You are a ruthless short-form editor deciding which clips will keep strangers watching to the last second. Each clip lists sentences in play order.

Score every clip from 1 to 10 on:
{judge}
Be harsh. Most clips deserve 4-7. Only truly gripping ones deserve 9-10.

{fix}
{("Also list in " + chr(34) + "unsafe_ids" + chr(34) + " the ids of any sentences that contain " + UNSAFE_CLIP[SAFE["level"] if SAFE["level"] in UNSAFE_CLIP else "strict"] + " (only the sentences that break this; an empty list if none). Add a short " + chr(34) + "why_unsafe" + chr(34) + " when the list is not empty. Those moments are cut out and the rest of the clip is kept.") if SAFE["on"] else ""}

Return ONLY a JSON array with one item per clip:
[{{"index": 0, {keys}, "unsafe_ids": [], "why_unsafe": "", "ids": [ids to keep, in play order], "hook_text": "optional better teaser"}}]

{chr(10).join(blocks)}"""
    res = ask_gemini(prompt, model, fatal=False)
    if not isinstance(res, list):
        return picks
    for r in res:
        try:
            p = picks[int(r["index"])]
            hook, pace, sense = float(r["hook"]), float(r["pace"]), float(r["sense"])
            mid = float(r[mid_key])
            score = w[0] * hook + w[1] * mid + w[2] * pace + w[3] * sense
            if sense < 5:                          # confusing clips are never good
                score *= 0.6
            p["score"] = round(score, 1)
            new = valid_ids(r.get("ids"), units)
            if new and set(new) <= set(p["ids"]):
                if style == "story":
                    cold = [i for i in p.get("cold", []) if i in new]
                    p["ids"] = cold + sorted(i for i in new if i not in cold)
                    p["cold"] = cold
                else:
                    p["ids"] = sorted(new) if style == "scene" else new
            if str(r.get("hook_text") or "").strip():
                p["hook_text"] = str(r["hook_text"]).strip()
            if SAFE["on"]:
                bad = set(valid_ids(r.get("unsafe_ids"), units)) & set(p["ids"])
                why = str(r.get("why_unsafe") or "")[:100]
                if bad:                                # cut the risky moments, keep the clip
                    drop = set(bad)
                    for g in p.get("groups", []):
                        if set(g) & bad:
                            drop |= set(g)
                    p["ids"] = [i for i in p["ids"] if i not in drop]
                    p["cold"] = [i for i in p.get("cold", []) if i not in drop]
                    p["trimmed"] = why or "risky moment"
                    log(f"  Cut {len(drop)} risky sentence(s) from '{p.get('title', '')}' ({why or 'review'}); clip kept")
                elif r.get("safe") is False:           # flagged but nothing specific: keep it, warn
                    p["warn"] = why or "the critic had doubts about the content"
        except (KeyError, ValueError, IndexError, TypeError):
            continue
    return picks


# ---------------------------------------------------------------------- planning
def make_runs(ids, units, duration):
    """Merge consecutive sentence ids into continuous cuts."""
    runs = []
    for i in ids:
        if (runs and i == runs[-1]["ids"][-1] + 1
                and units[i]["start"] - units[i - 1]["end"] <= MAX_GAP):
            runs[-1]["ids"].append(i)
        else:
            runs.append({"ids": [i]})
    for r in runs:
        r["start"] = max(0.0, units[r["ids"][0]]["start"] - START_PAD)
        r["end"] = min(duration, units[r["ids"][-1]]["end"] + END_PAD)
    if runs:                                   # the clip ends right after its last word
        runs[-1]["end"] = min(runs[-1]["end"], units[runs[-1]["ids"][-1]]["end"] + FINAL_PAD)
    return runs


SKIPS = []                        # why candidates were rejected (for a clear error message)


def skip(kind, title, why):
    SKIPS.append(kind)
    log(f"Skipping '{title}': {why}")


def plan_clips(units, picks, n, lo, hi, duration, max_span_min=0, style="highlights", min_score=None):
    SKIPS.clear()
    plans, used = [], set()
    for p in sorted(picks, key=lambda p: -float(p.get("score", 5))):
        ids = valid_ids(p.get("ids"), units)
        if not ids:
            continue
        runs = make_runs(ids, units, duration)
        total = sum(r["end"] - r["start"] for r in runs)
        title = str(p.get("title", "clip"))[:80]
        if p.get("unsafe"):
            skip("unsafe", title, "marked not family-friendly" + (f" ({p['unsafe_reason']})" if p.get("unsafe_reason") else ""))
            continue
        if min_score is not None and p.get("score") is not None and float(p["score"]) < min_score:
            skip("score", title, f"score {p['score']} is below {min_score:g}")
            continue
        low = {"story": 0.85, "highlights": 0.75, "scene": 0.75}.get(style, 0.6)
        if not (lo * low <= total <= hi * 1.2):
            skip("length", title, f"{total:.0f}s is outside {lo}-{hi}s")
            continue
        span = max(units[i]["start"] for i in ids) - min(units[i]["start"] for i in ids)
        if max_span_min > 0 and span > max_span_min * 60:
            skip("span", title, f"scenes are {span / 60:.0f} min apart (limit {max_span_min:g})")
            continue
        if len(set(ids) & used) > (0.6 if style == "story" else 0.3) * len(ids):
            skip("overlap", title, "overlaps a better clip")
            continue
        used |= set(ids)
        tags = [str(t).lstrip("#") for t in (p.get("hashtags") or []) if str(t).strip()]
        plans.append({"title": title, "hook_text": str(p.get("hook_text") or title),
                      "description": str(p.get("description", "")), "hashtags": tags,
                      "ending": str(p.get("ending") or p.get("cliffhanger") or ""),
                      "mood": norm_mood(p.get("mood")), "warn": p.get("warn") or "", "trimmed": p.get("trimmed") or "",
                      "score": p.get("score"), "runs": runs, "duration": total})
        if len(plans) == n:
            break
    return plans


# --------------------------------------------------------------------- subtitles
def ass_time(t):
    cs = int(round(max(0.0, t) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02}:{s:02}.{cs:02}"


def clean(raw):
    return re.sub(r"[{}\\]", "", raw).strip(".,;:\"“”()[]…—-").upper()


def build_ass(units, runs, hook_text, size, bar=True):
    W, H, fs, outline, margin_v, hook_mv, wrap, bar_y = size
    dw, off = [], 0.0                          # words on the final video's timeline
    for r in runs:
        first, prev = True, ""
        for i in r["ids"]:
            for raw, ws, we in units[i]["words"]:
                txt = clean(raw)
                if not txt:
                    continue
                brk = first or prev.endswith((".", "?", "!", ",", ";", ":", "…"))
                dw.append({"t0": off + ws - r["start"], "t1": off + we - r["start"],
                           "txt": txt, "brk": brk})
                first, prev = False, raw
        off += r["end"] - r["start"]
    total = off

    groups, cur = [], []                       # 3 words max on screen
    for w in dw:
        if cur and (w["brk"] or len(cur) >= 3 or w["t0"] - cur[-1]["t1"] > 0.6):
            groups.append(cur)
            cur = []
        cur.append(w)
    if cur:
        groups.append(cur)

    common = "&H80000000,-1,0,0,0,100,100,0,0,1"
    head = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {W}\nPlayResY: {H}\nWrapStyle: 2\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, "
        "Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, "
        "MarginV, Encoding\n"
        f"Style: Default,Arial,{fs},&H00FFFFFF,&H00FFFFFF,&H00000000,{common},{outline},2,2,40,40,{margin_v},1\n"
        f"Style: Hook,Arial,{fs},&H0000D7FF,&H0000D7FF,&H00000000,{common},{outline},2,8,40,40,{hook_mv},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text\n")
    pop = "{\\fscx115\\fscy115\\t(0,90,\\fscx100\\fscy100)}"
    lines = []
    hook = re.sub(r"[{}\\]", "", hook_text).strip().upper()
    if hook:
        wrapped = "\\N".join(textwrap.wrap(hook, wrap))
        lines.append(f"Dialogue: 1,{ass_time(0)},{ass_time(min(HOOK_SECONDS, total))},Hook,,0,0,0,,"
                     "{\\fad(0,250)}" + wrapped)
    if bar and total > 1:                      # thin progress bar that fills over the clip
        bh = max(8, H // 150)
        lines.append(f"Dialogue: 2,{ass_time(0)},{ass_time(total)},Default,,0,0,0,,"
                     f"{{\\an7\\pos(0,{bar_y})\\bord0\\shad0\\1c&H00D7FF&\\fscx1\\t(0,{int(total * 1000)},\\fscx100)\\p1}}"
                     f"m 0 0 l {W} 0 {W} {bh} 0 {bh}{{\\p0}}")
    for gi, g in enumerate(groups):
        nxt = groups[gi + 1][0]["t0"] if gi + 1 < len(groups) else 1e9
        for wi, w in enumerate(g):
            end = g[wi + 1]["t0"] if wi + 1 < len(g) else min(w["t1"] + 0.25, nxt)
            end = max(end, w["t0"] + 0.08)
            text = " ".join(
                ("{\\c&H00FFFF&}" + x["txt"] + "{\\c&HFFFFFF&}") if k == wi else x["txt"]
                for k, x in enumerate(g))      # spoken word = yellow
            lines.append(f"Dialogue: 0,{ass_time(w['t0'])},{ass_time(end)},Default,,0,0,0,,{pop}{text}")
    return head + "\n".join(lines) + "\n"


# ------------------------------------------------------------------------ render
def music_filters(k, total, music_vol, fade_at):
    """Mix a looped music input (ffmpeg input number k) under the dialogue [ca] -> [a].
    Dialogue and music are both levelled first, so the result does not depend on how loud the
    music file is. The music dips a few dB while people speak and swells in the pauses."""
    norm = "loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000"
    return [f"[ca]{norm},asplit=2[dlg][sc]",
            f"[{k}:a:0]aresample=48000,atrim=duration={total:.2f},{norm},"
            f"volume={music_vol},asetpts=PTS-STARTPTS[mus]",
            "[mus][sc]sidechaincompress=threshold=0.06:ratio=2:attack=20:release=500[duck]",
            "[dlg][duck]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[mix]",
            f"[mix]alimiter=limit=0.95,afade=t=out:st={fade_at:.2f}:d={FADE_OUT}[a]"]


# ------------------------------------------------------------- square layout + face tracking
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
SQ_Y = 360                         # top of the 1080x1080 square on the 1080x1920 screen
_detector = {}


def yunet_model():
    path = Path.home() / ".cache" / "subtitle-clipper" / "yunet.onnx"
    if path.exists() and path.stat().st_size > 100_000:
        return str(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(YUNET_URL, timeout=40) as r:
            data = r.read()
        if len(data) < 100_000:
            return None
        path.write_bytes(data)
        return str(path)
    except Exception:
        return None


def make_face_detector():
    """Returns (name, detect). detect(bgr_frame) -> [(x, y, w, h)] in frame pixels."""
    import numpy as np
    try:                                                   # best: YuNet (handles side views)
        import cv2
        model = yunet_model()
        if model:
            det = cv2.FaceDetectorYN.create(model, "", (320, 320), 0.6, 0.3, 500)

            def detect_yunet(frame):
                h, w = frame.shape[:2]
                det.setInputSize((w, h))
                _, faces = det.detect(frame)
                return [] if faces is None else [tuple(float(v) for v in f[:4]) for f in faces]
            detect_yunet(np.zeros((360, 640, 3), np.uint8))   # smoke test
            return "YuNet", detect_yunet
    except Exception as e:
        log(f"  (YuNet not available: {str(e)[:80]})")
    try:                                                   # fallback: cascade bundled with scikit-image
        from skimage import data as skdata
        from skimage.feature import Cascade
        casc = Cascade(skdata.lbp_frontal_face_cascade_filename())

        def detect_lbp(frame):
            gray = np.dot(frame[..., ::-1].astype(np.float32), [0.299, 0.587, 0.114]).astype(np.uint8)
            h = gray.shape[0]
            res = casc.detect_multi_scale(img=gray, scale_factor=1.2, step_ratio=1,
                                          min_size=(max(24, h // 12),) * 2, max_size=(h, h))
            return [(d["c"], d["r"], d["width"], d["height"]) for d in res]
        return "LBP cascade", detect_lbp
    except Exception as e:
        log(f"  (face cascade not available: {str(e)[:80]})")
    return None, None


def pick_center(faces, crop_w):
    """Main character(s) in one frame -> x of the point to keep centred (frame pixels) or None."""
    faces = [f for f in faces if f[2] * f[3] > 0]
    if not faces:
        return None
    big = max(f[2] * f[3] for f in faces)
    faces = [f for f in faces if f[2] * f[3] >= 0.25 * big]        # ignore tiny background faces
    anchor = max(faces, key=lambda f: f[2] * f[3])
    group = [anchor]
    for f in faces:
        if f is anchor:
            continue
        lo = min(g[0] for g in group + [f])
        hi = max(g[0] + g[2] for g in group + [f])
        if hi - lo <= 0.8 * crop_w:                                # fits comfortably in the square
            group.append(f)
    return (min(g[0] for g in group) + max(g[0] + g[2] for g in group)) / 2


def smooth_run(vals, k=5):
    half = k // 2
    return [sorted(vals[max(0, i - half):i + half + 1])[len(vals[max(0, i - half):i + half + 1]) // 2]
            for i in range(len(vals))]


def camera_path(samples, sw, cw, fps):
    """samples [(run, t, centre_x or None)] (source pixels) -> keyframes [(t, crop_x)].
    A steady virtual camera: it only moves when the person moves far enough, and cuts with the scene."""
    by_run = {}
    for run, t, cx in samples:
        by_run.setdefault(run, []).append((t, cx))
    keys, prev_x = [], (sw - cw) / 2
    deadband, maxstep = 0.10 * cw, 0.9 * cw / fps
    for run in sorted(by_run):
        pts = by_run[run]
        vals = [cx for _, cx in pts]
        known = [v for v in vals if v is not None]
        if known:
            last = known[0]
            for i, v in enumerate(vals):                  # hold the last known position through gaps
                vals[i] = last = v if v is not None else last
            vals = smooth_run(vals)
            targets = [min(max(v - cw / 2, 0), sw - cw) for v in vals]
        else:
            targets = [prev_x] * len(vals)
        cam = targets[0]                                  # a new shot starts exactly on the person
        t0 = pts[0][0]
        if keys:
            keys.append((t0 - 0.001, prev_x))
        moving = False
        for (t, _), tg in zip(pts, targets):
            gap = abs(tg - cam)
            if gap > deadband:                            # person left the comfort zone: start gliding
                moving = True
            elif gap < 0.02 * cw:                         # caught up: hold still again
                moving = False
            if moving:
                cam += max(-maxstep, min(maxstep, tg - cam))
            keys.append((t, cam))
        prev_x = cam
    out = []                                              # drop keyframes that change nothing
    for i, k in enumerate(keys):
        if 0 < i < len(keys) - 1 and abs(k[1] - keys[i - 1][1]) < 0.5 and abs(k[1] - keys[i + 1][1]) < 0.5:
            continue
        out.append(k)
    return out


def x_expression(keys):
    """Piecewise-linear crop x(t) as a sum of clipped ramps (works in ffmpeg's crop filter)."""
    if not keys:
        return "0"
    terms = [f"{keys[0][1]:.1f}"]
    for (ta, va), (tb, vb) in zip(keys, keys[1:]):
        if abs(vb - va) >= 0.5:
            terms.append(f"{vb - va:+.1f}*clip((t-{ta:.3f})/{max(tb - ta, 0.001):.3f},0,1)")
    return "".join(terms)


def track_faces(src, runs, sw, sh, fps=4):
    """Follow the main character(s) through the clip. Returns the crop x(t) expression."""
    import numpy as np
    cw = sh                                               # square side = full source height
    if sw <= sh:
        return "0", "source is not wider than tall", 0
    if "det" not in _detector:
        _detector["det"] = make_face_detector()
    name, detect = _detector["det"]
    if not detect:
        return f"{(sw - cw) / 2:.1f}", "no face detector, centred", 0
    fw = 640
    fh = (round(fw * sh / sw) // 2) * 2
    scale = sw / fw
    samples, seen, total_samples, offset = [], 0, 0, 0.0
    for ri, r in enumerate(runs):
        dur = r["end"] - r["start"]
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{r['start']:.3f}", "-t", f"{dur:.3f}",
                              "-i", str(src), "-vf", f"fps={fps},scale={fw}:{fh}", "-f", "rawvideo",
                              "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
        size = fw * fh * 3
        for i in range(len(raw) // size):
            frame = np.frombuffer(raw, np.uint8, size, i * size).reshape(fh, fw, 3)
            try:
                c = pick_center(detect(frame), fh)        # square side in frame pixels = fh
            except Exception:
                c = None
            total_samples += 1
            seen += c is not None
            samples.append((ri, offset + i / fps, None if c is None else c * scale))
        offset += dur
    keys = camera_path(samples, sw, cw, fps)
    pct = 100 * seen // max(total_samples, 1)
    return x_expression(keys), f"{name}, faces found in {pct}% of frames", seen


def render(src, plan, units, out_path, vertical, music=None, music_vol=0.4, layout="square", bar=True):
    runs = plan["runs"]
    if vertical:                       # W, H, font, outline, sub margin, hook margin, hook wrap, bar y
        sw, sh = probe_size(src)
        blur = ("[bg]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
                "scale=216:384,boxblur=6:2,scale=1080:1920,eq=brightness=-0.08[bgb];")
        if layout == "fill":           # fill the screen, cutting off the sides
            size = (1080, 1920, 84, 7, 520, 260, 16, 1470)
            fit = "crop='min(iw,ih*9/16)':ih,scale=1080:1920,setsar=1"
        elif layout == "full":         # whole 16:9 frame on a blurred background
            panel = min(1920, round(1080 * sh / sw))
            size = (1080, 1920, 84, 7, 520, 260, 16, (1920 + panel) // 2 - 12)
            fit = ("split=2[bg][fg];" + blur +
                   "[fg]scale=1080:1920:force_original_aspect_ratio=decrease[fgs];"
                   "[bgb][fgs]overlay=(W-w)/2:(H-h)/2,setsar=1")
        else:                          # square 1:1 that follows the main characters
            expr, note, _ = track_faces(src, runs, sw, sh)
            log(f"  Square layout, face tracking: {note}")
            side = min(sw, sh)
            size = (1080, 1920, 84, 7, 340, 110, 16, SQ_Y + 1080 - 12)
            fit = ("split=2[bg][fg];" + blur +
                   f"[fg]crop={side}:{side}:x='{expr}':y='(ih-{side})/2',scale=1080:1080[fgs];"
                   f"[bgb][fgs]overlay=0:{SQ_Y},setsar=1")
    else:
        size = (1280, 720, 52, 4, 60, 50, 30, 710)
        fit = ("scale=1280:720:force_original_aspect_ratio=decrease,"
               "pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1")
    runs = plan["runs"]
    total = sum(r["end"] - r["start"] for r in runs)
    fade_at = max(total - FADE_OUT, 0)
    src, out_path = Path(src).resolve(), Path(out_path).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "subs.ass").write_text(
            build_ass(units, runs, plan["hook_text"], size, bar), encoding="utf-8")
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        for r in runs:
            cmd += ["-ss", f"{r['start']:.3f}", "-t", f"{r['end'] - r['start']:.3f}",
                    "-i", str(src)]
        if music:                      # looped background track, last input
            cmd += ["-stream_loop", "-1", "-i", str(Path(music).resolve())]
        parts = [f"[{k}:v:0]setpts=PTS-STARTPTS[v{k}];"
                 f"[{k}:a:0]aresample=48000,asetpts=PTS-STARTPTS[a{k}]"
                 for k in range(len(runs))]
        cat = ("".join(f"[v{k}][a{k}]" for k in range(len(runs)))
               + f"concat=n={len(runs)}:v=1:a=1[cv][ca]")
        video = f"[cv]{fit},ass=subs.ass[v]"
        if music:
            audio = music_filters(len(runs), total, music_vol, fade_at)
        else:
            audio = [f"[ca]afade=t=out:st={fade_at:.2f}:d={FADE_OUT}[a]"]
        graph = ";".join(parts + [cat, video] + audio)
        cmd += ["-filter_complex", graph, "-map", "[v]", "-map", "[a]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                "-movflags", "+faststart", str(out_path)]
        subprocess.run(cmd, cwd=tmp, check=True)


# ------------------------------------------------------------------- music that fits the scene
AUDIO_EXT = {".mp3", ".m4a", ".wav", ".ogg", ".aac", ".flac", ".opus"}
VIDEO_EXT = {".mp4", ".webm", ".mkv", ".mov"}
OPENVERSE_URL = "https://api.openverse.org/v1/audio/"
MOOD_QUERY = {"tense": "tense suspense cinematic", "dark": "dark cinematic ambient",
              "mysterious": "mysterious ambient", "emotional": "emotional piano cinematic",
              "sad": "sad piano melancholy", "epic": "epic cinematic orchestral",
              "inspiring": "inspiring uplifting cinematic", "funny": "funny quirky playful",
              "upbeat": "upbeat energetic", "calm": "calm ambient relaxing"}
AI_MARKERS = ("suno", "udio", "aiva", "ai generated", "ai-generated", "ai music", "generated by ai",
              "soundraw", "mubert", "musicgen", "stable audio", "text to music")


def scan_music(root):
    """Audio files saved in the repo. Folder names and file names can hint at a mood."""
    root = Path(root).resolve()
    files, videos = [], []
    for f in root.rglob("*"):
        try:
            rel = f.relative_to(root)
        except ValueError:
            continue
        if not f.is_file() or rel.parts[0] in (".git", ".github", "clips") or len(rel.parts) > 4:
            continue
        item = {"path": f, "folders": {x.lower() for x in rel.parts[:-1]},
                "tags": " ".join(x.lower() for x in rel.parts)}
        if f.suffix.lower() in AUDIO_EXT and f.name != "music_link.mp3":
            files.append(item)
        elif f.suffix.lower() in VIDEO_EXT and f.name.lower() != "movie.mp4":
            videos.append(item)           # e.g. a downloaded music video: its sound is used
    return sorted(files or videos, key=lambda x: str(x["path"]))


RELATED = {"tense": ["dark", "mysterious", "epic"], "dark": ["tense", "mysterious"],
           "mysterious": ["dark", "tense", "calm"], "emotional": ["sad", "inspiring", "calm"],
           "sad": ["emotional", "calm"], "epic": ["inspiring", "tense"], "inspiring": ["epic", "emotional", "upbeat"],
           "funny": ["upbeat"], "upbeat": ["funny", "inspiring"], "calm": ["emotional", "mysterious"]}


def _matches(library, mood):
    words = MOOD_WORDS.get(mood, [mood])
    exact = [x for x in library if mood in x["folders"]]
    return exact or [x for x in library if any(w in x["tags"] for w in words)]


def pick_library_track(library, mood, used, related=False):
    """A track for this mood. A library with no mood folders/names is 'unsorted': any track is fine.
    With related=True a similar mood is accepted when there is no exact match."""
    pool = _matches(library, mood)
    if not pool and related:
        for m in RELATED.get(mood, []):
            pool = _matches(library, m)
            if pool:
                break
    if not pool:
        every_word = [w for ws in MOOD_WORDS.values() for w in ws]
        sorted_lib = any((x["folders"] & set(MOODS)) or any(w in x["tags"] for w in every_word) for x in library)
        pool = [] if sorted_lib else library
    fresh = [x for x in pool if str(x["path"]) not in used]
    return (fresh or pool)[0]["path"] if pool else None


def download_file(url, dest, max_mb=40):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 subtitle-clipper"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        size = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            size += len(chunk)
            if size > max_mb * 1_000_000:
                raise RuntimeError("file too large")
            f.write(chunk)


def find_openverse_track(mood, min_seconds, used):
    """Look for human-made, commercially usable music (CC0 / public domain / CC BY) that fits the mood.
    Returns (path, credit) or None."""
    cache = Path.home() / ".cache" / "subtitle-clipper" / "music" / mood
    try:
        cache.mkdir(parents=True, exist_ok=True)
        params = {"q": MOOD_QUERY.get(mood, mood), "category": "music", "extension": "mp3",
                  "license_type": "commercial,modification", "mature": "false", "page_size": "20"}
        res = http_json(OPENVERSE_URL + "?" + urllib.parse.urlencode(params),
                        headers={"User-Agent": "subtitle-clipper"}, timeout=40).get("results") or []
    except Exception as e:
        log(f"  (Openverse search failed: {str(e)[:100]})")
        return None
    tried = 0
    for r in res:
        lic = str(r.get("license", "")).lower()
        if lic not in ("cc0", "pdm", "by") or not r.get("url") or not r.get("id"):
            continue
        dur = (r.get("duration") or 0) / 1000
        if dur and dur < min_seconds + 2:
            continue
        creator = r.get("creator")
        creator = creator.get("name") if isinstance(creator, dict) else creator
        tags = [t.get("name", "") if isinstance(t, dict) else str(t) for t in (r.get("tags") or [])]
        meta = " ".join([str(r.get("title", "")), str(creator or ""), " ".join(tags)]).lower()
        if any(m in meta for m in AI_MARKERS) or "ai" in [t.lower() for t in tags]:
            continue                                  # keep AI-generated music out
        dest = cache / f"{r['id']}.mp3"
        if str(dest) in used:
            continue
        tried += 1
        if tried > 6:
            break
        try:
            if not dest.exists():
                download_file(r["url"], dest)
            if not has_audio(dest):
                dest.unlink(missing_ok=True)
                continue
        except Exception as e:
            log(f"  (could not download '{str(r.get('title'))[:40]}': {str(e)[:60]})")
            dest.unlink(missing_ok=True)
            continue
        title = r.get("title") or "track"
        if lic == "by":
            credit = r.get("attribution") or (f"\"{title}\" by {creator} is licensed under CC BY "
                                               f"{r.get('license_version', '')} {r.get('foreign_landing_url', '')}").strip()
        else:
            credit = f"\"{title}\" by {creator} (public domain / CC0)"
        return str(dest), credit
    return None


def choose_music(plan, a, library, used):
    """-> (file or None, credit). Order: one file given with --music, your own library by mood,
    a free online search, then a similar mood from your library."""
    mood = plan["mood"]
    if a.music:
        return a.music, ""
    f = pick_library_track(library, mood, used) if library else None
    if f:
        used.add(str(f))
        log(f"  Music (mood {mood}): {f.name}")
        return str(f), ""
    if a.find_music:
        got = find_openverse_track(mood, plan["duration"], used)
        if got:
            used.add(got[0])
            log(f"  Music (mood {mood}), found online: {got[1][:90]}")
            return got
    f = pick_library_track(library, mood, used, related=True) if library else None
    if f:
        used.add(str(f))
        log(f"  Music (mood {mood}): no exact match, using a similar one: {f.name}")
        return str(f), ""
    log(f"  Music (mood {mood}): none available")
    return None, ""


def strip_flagged(p, units):
    """Remove every sensitive sentence (and whole moments that contain one) from a candidate."""
    bad = {u["id"] for u in units if u.get("flag")}
    if not bad:
        return
    if p.get("moments"):
        p["moments"] = [m for m in p["moments"] if not (set(valid_ids(m.get("ids"), units)) & bad)]
    for key in ("ids", "cold_open_ids"):
        if p.get(key):
            p[key] = [i for i in p[key] if i not in bad]


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "clip"


# ----------------------------------------------------------------------- YouTube
def explain_upload_error(msg):
    m = msg.lower()
    if "invalid_grant" in m:
        return ("The YouTube refresh token expired or was revoked. Tokens made while the Google consent screen "
                "is in 'Testing' last only 7 days. Make a new one in the OAuth Playground and update the "
                "YT_REFRESH_TOKEN secret.")
    if "invalid_client" in m or "unauthorized_client" in m:
        return "YT_CLIENT_ID / YT_CLIENT_SECRET do not match the client that made the refresh token."
    if "missing secret" in m:
        return "Add the missing secret in Settings > Secrets and variables > Actions."
    if "quotaexceeded" in m or "exceeded your quota" in m:
        return "The daily YouTube API quota is used up. Try again tomorrow."
    if "uploadlimitexceeded" in m:
        return "This channel hit YouTube's daily upload limit. Try again tomorrow."
    if "youtubesignuprequired" in m or "channelnotfound" in m or "no channel" in m:
        return "The signed-in Google account has no YouTube channel. Create one first."
    if "accessnotconfigured" in m or "has not been used" in m or "is disabled" in m:
        return "Turn on 'YouTube Data API v3' in your Google Cloud project."
    if "insufficient" in m or "forbidden" in m:
        return "Missing permission. Authorise again with the scope https://www.googleapis.com/auth/youtube.upload."
    if "http 401" in m:
        return "YouTube rejected the login. Make a new refresh token."
    return ""


def summary(md):
    """Text shown on the run's Summary page in GitHub Actions."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(md + "\n")
        except OSError:
            pass


def access_token():
    try:
        return http_json(TOKEN_URL, form={"client_id": os.environ["YT_CLIENT_ID"],
                                          "client_secret": os.environ["YT_CLIENT_SECRET"],
                                          "refresh_token": os.environ["YT_REFRESH_TOKEN"],
                                          "grant_type": "refresh_token"})["access_token"]
    except KeyError as e:
        raise RuntimeError(f"Missing secret {e}")


def upload_video(path, title, description, tags, privacy, publish_at, token):
    status = {"privacyStatus": privacy, "selfDeclaredMadeForKids": False}
    if publish_at:
        status.update(privacyStatus="private", publishAt=publish_at)
    meta = {"snippet": {"title": title[:100], "description": description[:4900],
                        "tags": tags[:15], "categoryId": "24"}, "status": status}
    size = Path(path).stat().st_size
    init = urllib.request.Request(UPLOAD_URL, data=json.dumps(meta).encode(), method="POST",
                                  headers={"Authorization": f"Bearer {token}",
                                           "Content-Type": "application/json; charset=UTF-8",
                                           "X-Upload-Content-Type": "video/mp4",
                                           "X-Upload-Content-Length": str(size)})
    try:
        with urllib.request.urlopen(init, timeout=60) as r:
            loc = r.headers["Location"]
        with open(path, "rb") as f:
            put = urllib.request.Request(loc, data=f, method="PUT",
                                         headers={"Content-Type": "video/mp4",
                                                  "Content-Length": str(size)})
            with urllib.request.urlopen(put, timeout=3600) as r:
                return json.loads(r.read().decode())["id"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")


def parse_tz(text):
    """'+05:30' -> minutes east of UTC."""
    text = text.strip()
    sign = -1 if text.startswith("-") else 1
    hh, _, mm = text.lstrip("+-").partition(":")
    return sign * (int(hh) * 60 + int(mm or 0))


def first_slot(post_time, tz_minutes, now=None):
    """Next occurrence of HH:MM (in the given time zone) that is at least 30 minutes away."""
    now = now or datetime.now(timezone.utc)
    tz = timezone(timedelta(minutes=tz_minutes))
    hh, mm = (int(x) for x in post_time.split(":"))
    local = now.astimezone(tz)
    slot = local.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if slot <= local + timedelta(minutes=30):
        slot += timedelta(days=1)
    return slot


def parse_when(text):
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def channel_last_video(token):
    """Newest date among your channel's videos, published or scheduled (needs the youtube.readonly scope).
    Returns (datetime or None, note)."""
    hdr = {"Authorization": f"Bearer {token}"}
    try:
        ch = http_json(f"{YT_API}/channels?part=contentDetails&mine=true", headers=hdr)
        uploads = ch["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]
        ids, page = [], None
        for _ in range(2):                                   # the latest 100 videos are plenty
            url = f"{YT_API}/playlistItems?part=contentDetails&maxResults=50&playlistId={uploads}"
            r = http_json(url + (f"&pageToken={page}" if page else ""), headers=hdr)
            ids += [i["contentDetails"]["videoId"] for i in r.get("items", [])]
            page = r.get("nextPageToken")
            if not page:
                break
        latest = None
        for k in range(0, len(ids), 50):
            r = http_json(f"{YT_API}/videos?part=status,snippet&id={','.join(ids[k:k + 50])}", headers=hdr)
            for v in r.get("items", []):
                for t in ((v.get("status") or {}).get("publishAt"), (v.get("snippet") or {}).get("publishedAt")):
                    d = parse_when(t) if t else None
                    if d and (latest is None or d > latest):
                        latest = d
        return latest, ("" if latest else "the channel has no videos yet")
    except (KeyError, IndexError):
        return None, "the channel's video list was not understood"
    except Exception as e:
        return None, str(e)[:160]


def upload_all(out_dir, privacy, interval_hours, daily=None, state_file=None):
    """daily = (post_time 'HH:MM', tz offset 'e.g. +05:30'): one clip per day at that time.
    state_file remembers the last scheduled day, so the next run continues the following day."""
    mf = out_dir / "clips.json"
    if not mf.exists():
        summary("### YouTube upload\nNothing to upload: no clips were made.")
        sys.exit(f"{mf} not found: nothing to upload.")
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    try:
        token = access_token()
    except Exception as e:
        msg = f"YouTube sign-in failed: {e}"
        hint = explain_upload_error(msg)
        log(msg)
        if hint:
            log(hint)
        summary(f"### YouTube upload FAILED\n{msg}\n\n{hint}")
        sys.exit(1)
    now = datetime.now(timezone.utc)
    slot0 = first_slot(daily[0], parse_tz(daily[1]), now) if daily else None
    channel_note = ""
    if slot0 is not None:                                  # continue after the channel's newest video
        latest, why = channel_last_video(token)
        if latest:
            hh, mm = (int(x) for x in daily[0].split(":"))
            nxt = (latest.astimezone(slot0.tzinfo) + timedelta(days=1)).replace(
                hour=hh, minute=mm, second=0, microsecond=0)
            log(f"Your channel's newest video is dated {latest.astimezone(slot0.tzinfo):%a %d %b %Y %H:%M}")
            if nxt > slot0:
                slot0 = nxt
        elif why and "no videos" not in why:
            channel_note = ("Could not read your channel's latest video date, so only the saved schedule memory was "
                            "used (it does not know about videos you uploaded by hand). To fix it, make a new refresh "
                            "token with BOTH scopes: https://www.googleapis.com/auth/youtube.upload "
                            "https://www.googleapis.com/auth/youtube.readonly and update YT_REFRESH_TOKEN. "
                            f"({why[:100]})")
            log("  " + channel_note)
    last_slot = None
    if slot0 is not None and state_file and Path(state_file).exists():
        try:
            last_slot = datetime.fromisoformat(json.loads(Path(state_file).read_text())["last_slot"])
            nxt = (last_slot + timedelta(days=1)).astimezone(slot0.tzinfo)
            if nxt > slot0:                       # days after the last one already scheduled
                slot0 = nxt
                log(f"Continuing the schedule after {last_slot.astimezone(slot0.tzinfo):%a %d %b %H:%M}")
        except (ValueError, KeyError, OSError):
            pass
    rows, failed, done = [], 0, 0
    for i, c in enumerate(manifest):
        if c.get("youtube_url"):
            rows.append(f"- {c['title']}: already uploaded {c['youtube_url']}")
            continue
        when, label = None, "uploaded now"
        if slot0 is not None:
            slot = slot0 + timedelta(days=i)
            when = slot.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            label = f"scheduled for {slot.strftime('%a %d %b %H:%M')} (UTC{daily[1]})"
        elif interval_hours > 0:
            when = (now + timedelta(hours=interval_hours * (i + 1))).strftime("%Y-%m-%dT%H:%M:%SZ")
            label = f"scheduled for {when} UTC"
        desc = (c["description"] + "\n\n" + " ".join("#" + t for t in c["hashtags"]) + " #Shorts"
                + (f"\n\nMusic: {c['music_credit']}" if c.get("music_credit") else "")).strip()
        log(f"Uploading {c['file']} ({label}) ...")
        try:
            vid = upload_video(out_dir / c["file"], c["title"], desc, c["hashtags"],
                               privacy, when, token)
            c["youtube_url"] = f"https://youtu.be/{vid}"
            done += 1
            if slot0 is not None:
                booked = slot.astimezone(timezone.utc)
                last_slot = booked if last_slot is None or booked > last_slot else last_slot
            log("  ->", c["youtube_url"])
            rows.append(f"- OK {c['title']}: {c['youtube_url']} ({label})")
        except Exception as e:
            failed += 1
            hint = explain_upload_error(str(e))
            log(f"  UPLOAD FAILED: {e}")
            if hint:
                log("  " + hint)
            rows.append(f"- FAILED {c['title']}: {str(e)[:200]} {hint}")
        mf.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    if state_file and last_slot is not None and slot0 is not None:
        try:
            Path(state_file).write_text(json.dumps({"last_slot": last_slot.isoformat()}), encoding="utf-8")
        except OSError:
            pass
    log(f"Uploaded {done} of {len(manifest)} clips" + (f", {failed} failed" if failed else ""))
    note = ("Find them in YouTube Studio > Content. Uploads from a new Google API project can be kept "
            "private (and may not publish on schedule) until the project passes Google's audit: check "
            "that scheduled videos show a 'Scheduled' date in Studio.")
    summary("### YouTube upload\n" + "\n".join(rows) + f"\n\n{note}"
            + (f"\n\n**Note:** {channel_note}" if channel_note else ""))
    log(note)
    if failed:
        sys.exit(1)


# --------------------------------------------------------------------------- main
def bounds(style, a):
    lo, hi = BOUNDS.get(style, (30, 75))
    return (a.min_sec if a.min_sec is not None else lo, a.max_sec if a.max_sec is not None else hi)


def plan_one_style(style, units, outline, data, a, n_clips, auto):
    """Compose, clean, review and select the clips of ONE format. Returns plans, or None if Gemini gave nothing."""
    lo, hi = bounds(style, a)
    n_ask = n_clips if auto else max(n_clips * 2, n_clips + 3)
    picks = compose_clips(units, outline, n_ask, lo, hi, a.gemini_model, a.max_span_min, style, auto)
    if not picks:
        return None
    if SAFE["on"]:
        for p in picks:
            strip_flagged(p, units)
    if style == "scene":
        for p in picks:
            p["ids"] = sorted(set(valid_ids(p.get("ids"), units)))
    bars = (8, 7) if style == "highlights" else (None,)
    plans = []
    for bar in bars:
        if bar is not None:
            for p in picks:
                normalise_highlights(p, units, bar)
            if bar < 8:
                log(f"Not enough truly great moments, lowering the bar to intensity {bar}...")
        picks = review_clips(units, picks, a.gemini_model, style)
        plans = plan_clips(units, picks, n_clips, lo, hi, data["duration"], a.max_span_min, style,
                           a.min_score if auto else None)
        if plans:
            break
        if SKIPS and all(k == "unsafe" for k in SKIPS):
            break
    for pl in plans:
        pl["format"] = style
    return plans


def plan_ids(plan):
    return {i for r in plan["runs"] for i in r["ids"]}


def merge_formats(by_format, limit, max_overlap=0.3):
    """Interleave the formats (so posts alternate) and drop any clip that repeats too much of an earlier one."""
    used, out = set(), []
    rounds = max((len(v) for v in by_format.values()), default=0)
    for r in range(rounds):
        for f in FORMATS:
            lst = by_format.get(f) or []
            if r >= len(lst) or len(out) >= limit:
                continue
            ids = plan_ids(lst[r])
            share = len(ids & used) / max(len(ids), 1)
            if share > max_overlap:
                log(f"Dropping '{lst[r]['title']}' ({f}): {share:.0%} of it repeats another clip")
                continue
            used |= ids
            out.append(lst[r])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?")
    ap.add_argument("--clips", default="auto",
                    help="how many clips: a number, or auto = as many as there are good scenes")
    ap.add_argument("--max-clips", type=int, default=8, help="upper limit when --clips auto")
    ap.add_argument("--min-score", type=float, default=7.0,
                    help="auto mode: only keep clips the critic scores at least this (1-10)")
    ap.add_argument("--out-dir", default="clips")
    ap.add_argument("--model", default="base", help="whisper: tiny/base/small/medium")
    ap.add_argument("--language", default=None, help="e.g. en (default: auto)")
    ap.add_argument("--from", dest="t_from", default=None, help="start, e.g. 0:20:00")
    ap.add_argument("--to", dest="t_to", default=None, help="end, e.g. 0:50:00")
    ap.add_argument("--gemini-model", default="gemini-3.5-flash",
                    help="falls back to other models automatically if this one is retired")
    ap.add_argument("--max-span-min", type=float, default=0,
                    help="only combine scenes that are within this many minutes of each other (0 = no limit)")
    ap.add_argument("--style", default="mix", choices=["mix", "highlights", "story", "cliffhanger", "scene"],
                    help="highlights = edit of only the most gripping scenes; story = complete story "
                         "start to end; cliffhanger = hook + suspense, ends unresolved")
    ap.add_argument("--min-sec", type=int, default=None, help="default 60 (story), 20 (highlights), 30 (cliffhanger)")
    ap.add_argument("--max-sec", type=int, default=None, help="default 50 (highlights), 120 (story), 75 (cliffhanger)")
    ap.add_argument("--landscape", action="store_true", help="keep 16:9 instead of 9:16")
    ap.add_argument("--no-progress-bar", action="store_true", help="hide the progress bar")
    ap.add_argument("--layout", default="square", choices=["square", "full", "fill"],
                    help="square = 1:1 picture that follows the main characters; full = whole 16:9 frame on "
                         "a blurred background; fill = crop the sides to fill the screen")
    ap.add_argument("--crop", action="store_true", help="same as --layout fill")
    ap.add_argument("--music-library", default=None, metavar="DIR",
                    help="folder with your music (any sub-folders). A track is chosen per clip by mood")
    ap.add_argument("--find-music", action="store_true",
                    help="when the library has nothing, look for free human-made music online (CC0 / CC BY)")
    ap.add_argument("--safety", default="standard", choices=["strict", "standard", "off"],
                    help="strict = no sex, drugs, gore, self-harm, hate, strong profanity; standard (default) = also "
                         "allows non-graphic violence and crime/dark themes; off = no filter")
    ap.add_argument("--no-safe", action="store_true", help="same as --safety off")
    ap.add_argument("--music", default=None, help="background music file (mp3/m4a/wav), looped and ducked under speech")
    ap.add_argument("--music-volume", type=float, default=0.4, help="music loudness relative to speech: 0.2 faint, 0.4 clear, 0.8 loud")
    ap.add_argument("--upload", action="store_true", help="upload clips to YouTube when done")
    ap.add_argument("--upload-dir", help="upload clips made earlier from this folder")
    ap.add_argument("--privacy", default="private", choices=["private", "unlisted", "public"])
    ap.add_argument("--interval-hours", type=float, default=0,
                    help="schedule uploads this many hours apart (0 = upload now)")
    ap.add_argument("--schedule-daily", action="store_true",
                    help="publish one clip per day at --post-time (first one at the next such time)")
    ap.add_argument("--post-time", default="15:00", help="HH:MM, local time of --tz (default 3 pm)")
    ap.add_argument("--state-file", default="schedule_state.json",
                    help="remembers the last scheduled day so the next run continues the following day")
    ap.add_argument("--tz", default="+05:30", help="time zone offset for --post-time, e.g. +05:30 or -08:00")
    a = ap.parse_args()
    auto = str(a.clips).strip().lower() in ("auto", "0", "")
    n_clips = a.max_clips if auto else int(a.clips)
    daily = (a.post_time, a.tz) if a.schedule_daily else None

    if a.upload_dir:
        return upload_all(Path(a.upload_dir), a.privacy, a.interval_hours, daily, a.state_file)
    if not a.video:
        ap.error("give a video file (or use --upload-dir)")
    src = Path(a.video).resolve()
    if not src.exists():
        sys.exit(f"File not found: {src}")
    SAFE["level"] = "off" if a.no_safe else a.safety
    SAFE["on"] = SAFE["level"] != "off"
    if a.music and not Path(a.music).exists():
        sys.exit(f"Music file not found: {a.music}")
    if a.music and not has_audio(a.music):
        sys.exit(f"The music file has no audio stream ffmpeg can read: {a.music}")
    library = scan_music(a.music_library) if (a.music_library and not a.music) else []
    if a.music:
        note = f"one file for every clip: {a.music} (volume {a.music_volume:g})"
    elif library or a.find_music:
        note = (f"{len(library)} track(s) in your library, chosen per clip by mood"
                + (", plus a free online search when none fits" if a.find_music else "") + f" (volume {a.music_volume:g})")
    else:
        note = "NONE. Put audio files in the repo (folders named tense, epic, emotional... work best)"
    log(f"Music: {note}")
    log(f"Family-friendly filter: {SAFE['level']}")
    summary(f"- Music: {note}")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = get_transcript(src, a.model, a.language, hms(a.t_from), hms(a.t_to))
    units = make_units(data["words"])
    if not units:
        sys.exit("No speech found in this video.")
    log(f"{len(units)} sentences.")

    log("1/3 Reading the whole story...")
    outline, info = analyse_story(units, a.gemini_model)
    if info.get("interest") is not None:
        log(f"  Topic interest for a general audience: {info['interest']:g}/10")
    if SAFE["on"] and info["ok"] is False:
        msg = f"Skipped: this video is mainly about content that is not family-friendly ({info['why'] or 'see transcript'})."
        log(msg)
        summary("### Video skipped\n" + msg)
        sys.exit(3)
    AVOID.clear()
    if a.style == "mix":
        per = max(1, -(-n_clips // len(FORMATS)))          # each format makes a few; the best are kept
        log(f"2/3 Mixed formats ({', '.join(FORMATS)}): up to {per} of each, no repeated content...")
        by_format, skips = {}, []
        for f in FORMATS:
            log(f"--- {f} ---")
            try:
                got = plan_one_style(f, units, outline, data, a, per, auto)
            except SystemExit as e:
                log(f"  {f} skipped: {e}")
                got = None
            skips += SKIPS
            by_format[f] = got or []
            log(f"  {f}: {len(by_format[f])} clip(s)")
            AVOID.update(i for pl in by_format[f] for i in plan_ids(pl))
        plans = merge_formats(by_format, n_clips)
        SKIPS[:] = skips
    else:
        what = {"highlights": "best-moments edits (only the most gripping scenes)",
                "story": "full-story shorts (start to end)",
                "cliffhanger": "hook -> suspense -> cliffhanger clips",
                "scene": "single standout scenes"}[a.style]
        log(f"2/3 Writing candidate {what}...")
        plans = plan_one_style(a.style, units, outline, data, a, n_clips, auto)
        if plans is None:
            sys.exit("Gemini returned no clips. Try again.")
    if not plans:
        n_unsafe = SKIPS.count("unsafe")
        if SKIPS and n_unsafe == len(SKIPS):
            msg = (f"All {len(SKIPS)} candidate clips were rejected as not family-friendly (safety: {SAFE['level']}). "
                   "This video's content is too mature for that setting. Try another video or a lower safety level.")
        elif SKIPS:
            kinds = {k: SKIPS.count(k) for k in set(SKIPS)}
            msg = ("No usable clips. Rejected: " + ", ".join(f"{v} for {k}" for k, v in kinds.items())
                   + ". Try a lower min_score, different min/max seconds, or a longer part of the video.")
        else:
            msg = "No usable clips. Gemini returned nothing usable; try again."
        log(msg)
        summary("### No clips made\n" + msg)
        sys.exit(msg)
    if auto:
        log(f"Auto mode: {len(plans)} clips are good enough to post.")
    elif len(plans) < n_clips:
        log(f"Only {len(plans)} usable clips (asked for {n_clips}).")

    manifest, used_tracks = [], set()
    for n, plan in enumerate(plans, 1):
        out = out_dir / f"clip_{n:02d}_{slug(plan['title'])}.mp4"
        log(f"[{n}/{len(plans)}] {plan['title']} ({plan['duration']:.0f}s, score {plan['score']})")
        track, credit = choose_music(plan, a, library, used_tracks)
        render(src, plan, units, out, not a.landscape, track, a.music_volume,
               "fill" if a.crop else a.layout,
               not a.no_progress_bar)
        manifest.append({"file": out.name, "title": plan["title"], "hook_text": plan["hook_text"],
                         "description": plan["description"], "hashtags": plan["hashtags"],
                         "ending": plan["ending"], "mood": plan["mood"], "format": plan.get("format", a.style),
                         "music": Path(track).name if track else "", "music_credit": credit,
                         "check_before_posting": plan["warn"],
                         "duration": round(plan["duration"], 1)})
    (out_dir / "clips.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Done. {len(manifest)} clips in {out_dir}/")
    summary("### Clips made\n" + "\n".join(
        f"- [{m['format']}] {m['title']} ({m['duration']:.0f}s, mood {m['mood']}, music: {m['music'] or 'none'})"
        + (f"  **CHECK BEFORE POSTING: {m['check_before_posting']}**" if m["check_before_posting"] else "")
        for m in manifest))
    if a.upload:
        upload_all(out_dir, a.privacy, a.interval_hours, daily, a.state_file)


if __name__ == "__main__":
    main()
