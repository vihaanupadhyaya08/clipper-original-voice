#!/usr/bin/env python3
"""
ClipForge: long video in -> several vertical Shorts.
Gemini finds the most gripping moments, writes narration, and speaks it.

Usage:
    python clipforge.py movie.mp4
    python clipforge.py movie.mp4 --max-shorts 8 --target 45 --voice Puck
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import random
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

from google import genai
from google.genai import types

try:
    from beds import make_bed   # generated, royalty-free background music
except Exception:               # beds.py missing: ClipForge still works, just without generated music
    make_bed = None

ANALYSIS_MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite"]
TTS_MODELS = [
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts",
]
# Exponential backoffs + jitter so 429/503 quota windows recover
RETRY_WAITS = [5, 15, 30, 60]

# Hard limits so a frozen network call can never hang the whole job
UPLOAD_TIMEOUT = 600   # seconds: uploading one part of the movie to Gemini
ASK_TIMEOUT = 900      # seconds: Gemini watching one part
TTS_TIMEOUT = 60       # seconds: one voice line (per model)
SPEAK_BUDGET = 420     # seconds: give up on one voice line after this long in total
SMALL_TIMEOUT = 60     # seconds: tiny calls (file status, delete)

T0 = time.monotonic()
TTS_FREEZES = {}  # model -> how many times it froze

# ElevenLabs "Adam" (deep, confident American narrator). Used when ELEVENLABS_API_KEY is set.
ELEVEN_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "pNInz6obpgDQGcFmaJgB")
ELEVEN_MODEL = os.environ.get("ELEVENLABS_MODEL", "eleven_multilingual_v2")
ELEVEN_OFF = {"value": False}  # switched on if the key is wrong or the credits run out

OUT = {"w": 1080, "h": 1080}   # output frame: square by default (1:1)
SRC = {"w": 1920, "h": 1080}   # the movie's own frame size, read at start
VOICE_DEPTH = {"value": 0.94}  # 1.0 = off. Lowers the Gemini voice a little so it sounds deeper
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}
MOOD_LIST = ("dark", "tense", "action", "emotional")

CAP_FONT = "Montserrat"
CAP_GOLD = "&H0000D7FF&"      # highlight colour for narration words (gold)
CAP_RED = "&H002D5BFF&"       # highlight colour for the movie's own quoted lines


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- helpers
def with_timeout(fn, seconds, *args, **kwargs):
    """Run fn, but give up after `seconds` instead of waiting forever."""
    box = {}

    def target():
        try:
            box["value"] = fn(*args, **kwargs)
        except Exception as e:
            box["error"] = e

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(seconds)
    if th.is_alive():
        raise TimeoutError(f"timed out after {seconds}s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def run(cmd, cwd=None, timeout_sec=300):
    try:
        r = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        log(f"Command timed out after {timeout_sec}s: {' '.join(cmd[:6])}")
        raise RuntimeError(f"Command timed out: {' '.join(cmd[:4])} ...")
    if r.returncode != 0:
        log(r.stderr[-1500:])
        raise RuntimeError(f"Command failed: {' '.join(cmd[:4])} ...")
    return r.stdout


def to_seconds(ts):
    """'MM:SS' or 'HH:MM:SS' (or a number) -> seconds."""
    if isinstance(ts, (int, float)):
        return float(ts)
    s = 0.0
    for p in str(ts).strip().split(":"):
        s = s * 60 + float(p)
    return s


def hms(t):
    t = int(t)
    return f"{t // 3600:02}:{(t % 3600) // 60:02}:{t % 60:02}"


def video_duration(path):
    out = run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1", str(path)
    ], timeout_sec=60)
    return float(out.strip())


def video_size(path):
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=width,height", "-of", "csv=p=0", str(path)], timeout_sec=60)
    w, h = out.strip().split(",")[:2]
    return int(w), int(h)


def set_aspect(name):
    OUT["w"], OUT["h"] = (1080, 1080) if name == "square" else (1080, 1920)


def crop_filter(dur, focus):
    """Crop the movie frame to the output shape, sliding so the main point of interest stays centred.
    focus = (x at the start of the scene, x at the end), each from 0 (left edge) to 1 (right edge)."""
    sw, sh = SRC["w"], SRC["h"]
    ar = OUT["w"] / OUT["h"]
    f0, f1 = focus if focus else (0.5, 0.5)
    if sw / sh >= ar:  # movie is wider than the frame: slide left/right
        ch = sh - (sh % 2)
        cw = min(sw, int(ch * ar) // 2 * 2)
        span = sw - cw
        if span <= 0:
            crop = f"crop={cw}:{ch}:0:0"
        else:
            x = (f"max(0,min({span},{sw}*({f0:.4f}+({f1 - f0:.4f})*min(t/{max(dur, 0.2):.3f},1))"
                 f"-{cw / 2:.1f}))")
            crop = f"crop={cw}:{ch}:x='{x}':y={(sh - ch) // 2}"
    else:              # movie is narrower than the frame: keep the middle
        cw = sw - (sw % 2)
        ch = min(sh, int(cw / ar) // 2 * 2)
        crop = f"crop={cw}:{ch}:0:{(sh - ch) // 2}"
    return f"{crop},scale={OUT['w']}:{OUT['h']},setsar=1"


def caption_layout():
    if OUT["h"] > OUT["w"]:   # 9:16
        return {"ph": 1920, "cap_size": 96, "cap_margin": 620, "hook_size": 112, "hook_margin": 300}
    return {"ph": 1080, "cap_size": 84, "cap_margin": 150, "hook_size": 92, "hook_margin": 70}


def transient(msg):
    msg = str(msg)
    return any(k in msg for k in (
        "429", "500", "503", "504", "RESOURCE_EXHAUSTED",
        "UNAVAILABLE", "overloaded", "high demand", "DEADLINE",
        "timed out", "Timeout", "timeout"
    ))


def sleep_with_jitter(base_wait):
    delay = base_wait + random.uniform(0.5, 2.5)
    log(f"  waiting {delay:.1f}s and retrying...")
    time.sleep(delay)


def make_proxy(src, dst, start, dur):
    """Fast low-fps proxy of one part of the movie for Gemini to watch."""
    run([
        "ffmpeg", "-y", "-ss", f"{start:.2f}", "-t", f"{dur:.2f}", "-i", str(src),
        "-vf", "scale=-2:360,fps=2", "-c:v", "libx264", "-crf", "34", "-preset", "ultrafast",
        "-c:a", "aac", "-b:a", "48k", "-ac", "1", str(dst)
    ], timeout_sec=600)


# ---------------------------------------------------------------- analysis
def ask(client, model, contents, lowres):
    kw = {"response_mime_type": "application/json"}
    if lowres:
        kw["media_resolution"] = types.MediaResolution.MEDIA_RESOLUTION_LOW
    resp = with_timeout(
        client.models.generate_content, ASK_TIMEOUT,
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(**kw),
    )
    return resp.text


def generate_json(client, contents):
    last, lowres = None, True
    for model in ANALYSIS_MODELS:
        for idx, wait in enumerate([0] + RETRY_WAITS):
            if wait:
                sleep_with_jitter(wait)
            try:
                return ask(client, model, contents, lowres)
            except Exception as e:
                last = e
                if lowres and "esolution" in str(e):
                    lowres = False
                    try:
                        return ask(client, model, contents, False)
                    except Exception as e2:
                        last = e2
                log(f"  {model} failed: {str(last)[:150]}")
                if not transient(last):
                    break
                if model == ANALYSIS_MODELS[0] and idx >= 2:
                    break
    raise last


def wait_for_file_active(client, file_obj, max_wait=180):
    deadline = time.monotonic() + max_wait
    poll = 2.0
    while file_obj.state.name == "PROCESSING":
        if time.monotonic() >= deadline:
            raise TimeoutError("timed out waiting for uploaded video to finish processing")
        time.sleep(poll)
        poll = min(6.0, poll * 1.25)
        file_obj = with_timeout(client.files.get, SMALL_TIMEOUT, name=file_obj.name)
    return file_obj


def analyse_chunk(client, proxy, offset, length, idx, total_chunks, per_chunk, target, style):
    log(f"Uploading part {idx}/{total_chunks} to Gemini...")
    f = with_timeout(client.files.upload, UPLOAD_TIMEOUT, file=str(proxy))
    try:
        f = wait_for_file_active(client, f)
        if f.state.name != "ACTIVE":
            log("  Gemini could not process this part - skipping it.")
            return []

        shape = "square" if OUT["h"] <= OUT["w"] else "tall vertical strip"
        prompt = f"""You are a viral short-form video editor.
This video is part {idx} of {total_chunks} of a longer movie. It starts at {hms(offset)} of the full film.
All timestamps you give must be relative to THIS clip, in MM:SS format.

Find up to {per_chunk} of the most gripping, self-contained moments in this part
(action, conflict, emotion, twists, big reveals, funny moments). Skip slow parts, credits and filler.
If nothing in this part is interesting, return an empty list.

THE HOOK DECIDES EVERYTHING. Viewers swipe away within 2 seconds unless the start grabs them:
- Scene 1 is a COLD OPEN of 3 to 6 seconds: the single most shocking, frightening or intriguing image or moment
  of the whole Short. It is allowed to come from LATER in the footage than the other scenes (it is the only scene
  allowed to be out of order).
- Its narration is ONE short sentence of at most 12 words that makes the viewer NEED to know what happens:
  a bold claim, a threat or a question. NEVER start with "In this scene", "Here", "Meet", "This is", or a description
  of the setting or the people.
- "hook_text": 3 to 6 words shown huge on screen during the first 2.5 seconds, for example "NOBODY SURVIVED THIS"
  or "DON'T LOOK AT ITS FACE".
- After the cold open the story starts from the beginning of the moment and builds fast. Cut every bit of dead air.
- The last scene ends on a cliffhanger or on a line that flows straight back into the hook, so people watch again.

Each moment becomes ONE vertical Short of about {target} seconds made of 4 to 7 scenes.
The narrator talks through the Short. There are two kinds of scene:
- "narrate": 3 to 20 seconds. The narrator speaks over it. Write the narration in the style of: {style}.
  Natural spoken English, punchy, no emojis, about 2.5 words per second. Build curiosity without spoiling the ending.
- "original": 2 to 8 seconds. The narrator PAUSES and only the movie's own dialogue is heard, then the narrator continues.
  Be VERY strict: use it only for a line that is truly iconic, powerful or unforgettable (a legendary one-liner,
  the peak of a speech, a line people quote). If no line is that good, use NO "original" scene at all.
  Most Shorts should have none or one, never more than two.
  The scene covers ONLY the line itself: start just before the line begins and end right after it finishes.
  Put the exact words of the line in "line".
  Put it directly between two "narrate" scenes from the same stretch of footage: the narrate scene before it ends
  exactly when the line starts, and the narrate scene after it starts exactly when the line ends, so the footage
  runs without a jump. The narration before the line should set it up in one short sentence and never repeat it.
Every scene also has "focus": [x_start, x_end], the horizontal position of the MAIN POINT OF INTEREST in the frame
at the start and at the end of the scene, from 0 (left edge) to 100 (right edge): the face, character, creature or
action the viewer must see (the one the narration or the line is about). The video is cropped to a {shape} around it,
so be accurate. Use the same number twice if it does not move. Never leave the point of interest near an edge unless
it really is there.
Moments must NOT overlap each other.
Give each Short a score from 1 to 10 for how likely it is to keep viewers watching.

Return ONLY JSON: an object with key "shorts", a list of objects with keys:
  "title" (under 60 characters. It must create curiosity or stakes with one concrete detail and must NOT be a
           plain summary. Good: "The Thing They Should Never Have Opened". Bad: "Tactical Squad Neutralizes Cult Leader"),
  "hook_text" (3 to 6 words, see above),
  "mood" (exactly one of "dark", "tense", "action", "emotional": the feeling of the background music),
  "description" (2 short sentences plus 3 hashtags, include #shorts),
  "score" (1-10),
  "scenes" (the cold open first, then the rest; each an object with "type" ("narrate" or "original"), "start", "end" in MM:SS,
            "focus" [x_start, x_end] from 0 to 100, "narration" for narrate scenes, "line" for original scenes)."""

        text = generate_json(client, [f, prompt])
    finally:
        try:
            with_timeout(client.files.delete, SMALL_TIMEOUT, name=f.name)
        except Exception:
            pass

    try:
        data = json.loads(text)
    except Exception:
        log("  Could not read Gemini's answer for this part - skipping it.")
        return []
    items = data if isinstance(data, list) else data.get("shorts", [])

    out = []
    for sh in items:
        scenes = []
        for sc in sh.get("scenes", []):
            try:
                s = max(0.0, to_seconds(sc["start"]))
                e = min(length, to_seconds(sc["end"]))
            except Exception:
                continue
            kind = str(sc.get("type") or sc.get("mode") or "narrate").lower()
            original = kind.startswith("orig")
            narr = str(sc.get("narration", "")).strip()
            line = str(sc.get("line", "")).strip()
            if original:
                if e - s < 1.5:
                    continue
                e = min(e, s + 10)  # a pause for one line, never a whole scene
            elif e - s < 3 or not narr:
                continue
            focus = None
            try:
                raw = sc.get("focus")
                vals = [float(v) for v in (raw if isinstance(raw, (list, tuple)) else [raw])]
                if vals:
                    scale = 1.0 if max(vals) <= 1.0 else 100.0
                    focus = (min(1.0, max(0.0, vals[0] / scale)), min(1.0, max(0.0, vals[-1] / scale)))
            except Exception:
                focus = None
            scenes.append({"start": s + offset, "end": e + offset, "original": original,
                           "narration": narr, "line": line, "focus": focus})
        if not scenes:
            continue
        try:
            score = float(sh.get("score", 5))
        except Exception:
            score = 5.0
        mood = str(sh.get("mood", "dark")).strip().lower()
        out.append({
            "title": str(sh.get("title", "")).strip(),
            "description": str(sh.get("description", "")).strip(),
            "hook_text": str(sh.get("hook_text", "")).strip(),
            "mood": mood if mood in MOOD_LIST else "dark",
            "score": score,
            "scenes": scenes,
        })
    log(f"  found {len(out)} moments in part {idx}")
    return out


def overlaps(a, b):
    return any(x["start"] < y["end"] and y["start"] < x["end"] for x in a for y in b)


def select_shorts(candidates, max_shorts):
    chosen = []
    for c in sorted(candidates, key=lambda c: c["score"], reverse=True):
        if any(overlaps(c["scenes"], k["scenes"]) for k in chosen):
            continue
        chosen.append(c)
        if len(chosen) >= max_shorts:
            break
    return chosen


# ---------------------------------------------------------------- voice
def eleven_enabled():
    return bool(os.environ.get("ELEVENLABS_API_KEY", "").strip()) and not ELEVEN_OFF["value"]


def tts_eleven(text, out_wav, work):
    """ElevenLabs text-to-speech (Adam). Returns the length of the audio in seconds."""
    url = (f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE_ID}"
           f"?output_format=mp3_44100_128")
    body = json.dumps({
        "text": text,
        "model_id": ELEVEN_MODEL,
        "voice_settings": {"stability": 0.45, "similarity_boost": 0.8,
                           "style": 0.35, "use_speaker_boost": True},
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "xi-api-key": os.environ["ELEVENLABS_API_KEY"].strip(),
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    })
    with urllib.request.urlopen(req, timeout=TTS_TIMEOUT) as r:
        audio = r.read()
    mp3 = Path(out_wav).with_suffix(".mp3")
    mp3.write_bytes(audio)
    try:
        run(["ffmpeg", "-y", "-i", str(mp3), "-ar", "24000", "-ac", "1", str(out_wav)],
            cwd=work, timeout_sec=60)
    finally:
        mp3.unlink(missing_ok=True)
    with wave.open(str(out_wav), "rb") as w:
        return w.getnframes() / w.getframerate()


def deepen_voice(wav_path, factor):
    """Lower the pitch a little (keeping the speed) and add some body, for a deeper narrator sound."""
    if factor >= 0.999:
        return
    wav_path = Path(wav_path)
    tmp = wav_path.with_name(wav_path.stem + "_deep.wav")
    af = (f"asetrate={int(24000 * factor)},aresample=24000,atempo={1 / factor:.4f},"
          "equalizer=f=170:t=q:w=1:g=2.5,acompressor=threshold=0.1:ratio=3:attack=5:release=80")
    run(["ffmpeg", "-y", "-i", str(wav_path), "-af", af, "-ar", "24000", "-ac", "1", str(tmp)],
        timeout_sec=60)
    tmp.replace(wav_path)


def tts_new(client, model, text, voice, style):
    """Gemini 3.8 TTS models (Interactions API). Returns WAV bytes."""
    interaction = client.interactions.create(
        model=model,
        input=[{
            "type": "user_input",
            "content": [{
                "type": "text",
                "text": text,
                "annotations": [{"type": "speech_metadata", "style": style}],
            }],
        }],
        response_format={"type": "audio"},
        generation_config={"speech_config": [{"voice": voice}]},
    )
    return base64.b64decode(interaction.output_audio.data)


def tts_old(client, model, text, voice, style):
    """Older TTS models (generate_content). Returns raw 16-bit PCM, 24 kHz, mono."""
    resp = client.models.generate_content(
        model=model,
        contents=f"Say this in a {style} voice, with natural pacing and emotion: {text}",
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                )
            ),
        ),
    )
    return resp.candidates[0].content.parts[0].inline_data.data


def tts(client, text, voice, style, out_wav):
    msgs = []
    if eleven_enabled():
        try:
            return with_timeout(tts_eleven, TTS_TIMEOUT + 15, text, out_wav, Path(out_wav).parent)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "ignore")[:160]
            except Exception:
                pass
            log(f"  ElevenLabs error {e.code}: {detail}")
            if e.code in (401, 402, 403) or "quota" in detail.lower():
                ELEVEN_OFF["value"] = True
                log("  ElevenLabs is not usable right now (key or credits) - using the Gemini voice instead.")
            else:
                msgs.append(f"elevenlabs: {e.code}")
        except Exception as e:
            log(f"  ElevenLabs failed: {str(e)[:150]}")
            msgs.append(f"elevenlabs: {str(e)[:150]}")
    for model in list(TTS_MODELS):
        try:
            if "3.8" in model:
                data = with_timeout(tts_new, TTS_TIMEOUT, client, model, text, voice, style)
            else:
                data = with_timeout(tts_old, TTS_TIMEOUT, client, model, text, voice, style)

            if data[:4] == b"RIFF":
                Path(out_wav).write_bytes(data)
            else:
                with wave.open(str(out_wav), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(24000)
                    w.writeframes(data)

            try:
                deepen_voice(out_wav, VOICE_DEPTH["value"])
            except Exception as e:
                log(f"  (voice depth skipped: {str(e)[:100]})")

            with wave.open(str(out_wav), "rb") as w:
                dur = w.getnframes() / w.getframerate()

            if model in TTS_MODELS:
                TTS_MODELS.remove(model)
                TTS_MODELS.insert(0, model)
            return dur
        except Exception as e:
            msgs.append(f"{model}: {str(e)[:150]}")
            log(f"  Voice model {model} failed: {str(e)[:150]}")
            if isinstance(e, TimeoutError):
                TTS_FREEZES[model] = TTS_FREEZES.get(model, 0) + 1
                if TTS_FREEZES[model] >= 2 and model in TTS_MODELS:
                    TTS_MODELS.remove(model)
                    TTS_MODELS.append(model)
                    log(f"  {model} keeps freezing - moved to the back of the list.")
    raise RuntimeError(" | ".join(msgs))


def speak(client, text, voice, style, out_wav):
    last = None
    deadline = time.monotonic() + SPEAK_BUDGET
    for wait in [0, 5, 20, 45]:
        if wait:
            sleep_with_jitter(wait)
        if time.monotonic() > deadline:
            break
        try:
            return tts(client, text, voice, style, out_wav)
        except Exception as e:
            last = e
            if not transient(e):
                break
    raise last or TimeoutError("voice line took too long")


# ---------------------------------------------------------------- video
def ass_time(t):
    cs = int(round(max(0.0, t) * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    sec, cs = divmod(rem, 100)
    return f"{h}:{m:02}:{sec:02}.{cs:02}"


def clean_word(w):
    return w.replace("{", "").replace("}", "").replace("\\", "").upper()


def chunk_words(words, max_words=3, max_chars=14):
    chunks, cur = [], []
    for w in words:
        cur.append(w)
        text = " ".join(cur)
        if len(cur) >= max_words or len(text) >= max_chars or w.endswith((".", "!", "?", ",", ":", ";")):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def write_ass(text, duration, path, highlight=CAP_GOLD, hook=None):
    """Catchy captions: big bold words, a few at a time, the spoken word lights up and each
    group pops in. Word timing is spread by word length across the length of the scene."""
    words = [clean_word(w) for w in text.split() if clean_word(w)]
    lay = caption_layout()
    head = (
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: {lay['ph']}\n"
        "ScaledBorderAndShadow: yes\nWrapStyle: 0\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Cap,{CAP_FONT},{lay['cap_size']},&H00FFFFFF,&H0000D7FF,&H00000000,&H96000000,-1,0,0,0,100,100,1,0,1,10,5,2,70,70,{lay['cap_margin']},1\n"
        f"Style: Hook,{CAP_FONT},{lay['hook_size']},&H0000D7FF,&H0000D7FF,&H00000000,&H96000000,-1,0,0,0,100,100,1,0,1,12,6,8,60,60,{lay['hook_margin']},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    hook_line = ""
    if hook:
        lines_h = textwrap.wrap(" ".join(clean_word(w) for w in hook.split()), 13) or [""]
        end_h = min(2.6, max(0.8, duration - 0.2))
        hook_line = (f"Dialogue: 1,{ass_time(0)},{ass_time(end_h)},Hook,,0,0,0,,"
                     "{\\fad(0,220)\\fscx80\\fscy80\\t(0,140,\\fscx108\\fscy108)\\t(140,260,\\fscx100\\fscy100)}"
                     + "\\N".join(lines_h) + "\n")
    if not words or duration <= 0:
        Path(path).write_text(head + hook_line, encoding="utf-8")
        return
    weights = [len(w) + 2 for w in words]
    total = float(sum(weights))
    times, t = [], 0.0
    for w in weights:
        d = duration * w / total
        times.append((t, t + d))
        t += d
    lines, idx = [], 0
    for chunk in chunk_words(words):
        first = True
        for k in range(len(chunk)):
            st, en = times[idx + k]
            shown = []
            for m, w in enumerate(chunk):
                shown.append(f"{{\\c{highlight}}}{w}{{\\r}}" if m == k else w)
            pop = "{\\fscx86\\fscy86\\t(0,110,\\fscx106\\fscy106)\\t(110,200,\\fscx100\\fscy100)}" if first else ""
            first = False
            lines.append(f"Dialogue: 0,{ass_time(st)},{ass_time(en)},Cap,,0,0,0,,{pop}{' '.join(shown)}")
        idx += len(chunk)
    Path(path).write_text(head + hook_line + "\n".join(lines) + "\n", encoding="utf-8")


def ensure_fonts():
    """Best effort: install the Montserrat font for the captions (skipped if it is not possible)."""
    try:
        have = subprocess.run(["fc-list"], capture_output=True, text=True, timeout=20).stdout.lower()
        if "montserrat" in have or not (shutil.which("sudo") and shutil.which("apt-get")):
            return
        log("Installing the caption font (Montserrat)...")
        subprocess.run(["sudo", "-n", "apt-get", "install", "-y", "-qq", "fonts-montserrat"],
                       capture_output=True, timeout=180)
        subprocess.run(["fc-cache", "-f"], capture_output=True, timeout=60)
    except Exception:
        pass


def build_segment(src, start, dur, wav, srt, out, work, captions, orig_volume, focus=None):
    vf = crop_filter(dur, focus)
    if captions:
        vf += f",subtitles={srt.name}"
    cmd = ["ffmpeg", "-y", "-ss", f"{start:.2f}", "-t", f"{dur:.2f}", "-i", str(src)]
    if wav is None:  # original dialogue scene: no narrator, movie audio at full volume
        # lift quiet movie dialogue so the line is clearly heard over the music
        fc = f"[0:v]{vf}[v];[0:a]volume={orig_volume},dynaudnorm=f=250:g=9:p=0.9:m=8[a]"
    else:
        cmd += ["-i", str(wav)]
        fc = (
            f"[0:v]{vf}[v];"
            f"[0:a]volume={orig_volume}[a0];[1:a]volume=1.4[a1];"
            f"[a0][a1]amix=inputs=2:duration=first:normalize=0[a]"
        )
    cmd += ["-filter_complex", fc, "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-r", "30",
            "-c:a", "aac", "-ar", "44100", "-ac", "2", "-t", f"{dur:.2f}", str(out)]
    run(cmd, cwd=work, timeout_sec=300)


# ---------------------------------------------------------------- music
def list_tracks(root):
    root = Path(root) if root else None
    if not root or not root.exists():
        return []
    if root.is_file():
        return [root]
    skip = {"clipper_work", "output", "work_in", ".git", ".github", "__pycache__"}
    return [f for f in root.rglob("*")
            if f.is_file() and f.suffix.lower() in AUDIO_EXTS and not (set(f.parts) & skip)]


def choose_music(args, mood, dur, work):
    """Pick the music for one Short. Returns (path, label) or (None, reason).
    auto: your own track for this mood (folder music/<mood>/ or a file with the mood in its name),
          otherwise a generated bed that fits the mood.
    mine: any track you uploaded.   generated: always a generated bed.   off: no music."""
    source = args.music_source
    if source == "off":
        return None, "music is switched off"
    if source in ("auto", "mine"):
        tracks = list_tracks(args.music)
        hits = [t for t in tracks if mood in t.stem.lower() or mood in t.parent.name.lower()]
        if hits:
            return random.choice(sorted(hits)).resolve(), f"your {mood} track"
        if source == "mine" and tracks:
            return random.choice(sorted(tracks)).resolve(), "your track"
    if source in ("auto", "generated"):
        if make_bed is None:
            return None, "beds.py is missing from the repo"
        bed = work / f"bed_{mood}_{int(dur)}.wav"
        if not bed.exists():
            make_bed(mood, dur + 4, bed)
        return bed.resolve(), f"generated {mood} music"
    return None, "no music file found"


def add_music(video_in, music, out_file, work, volume):
    """Loop the music under the whole Short. It ducks (gets quiet) while anyone speaks
    and comes back up in the gaps, so the dialogue stays clear and nothing feels empty."""
    dur = video_duration(video_in)
    try:
        mlen = video_duration(music)
    except Exception:
        mlen = 0.0
    off = random.uniform(0, max(0.0, mlen - dur - 2)) if mlen > dur + 4 else 0.0
    fade_at = max(0.0, dur - 1.5)
    fc = (
        f"[1:a]aformat=sample_rates=44100:channel_layouts=stereo,volume={volume}[m];"
        f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo,asplit=2[v1][v2];"
        f"[m][v1]sidechaincompress=threshold=0.015:ratio=1.6:attack=30:release=400:makeup=1[duck];"
        f"[v2][duck]amix=inputs=2:duration=first:normalize=0,"
        f"afade=t=out:st={fade_at:.2f}:d=1.5[a]"
    )
    run([
        "ffmpeg", "-y", "-i", str(video_in),
        "-stream_loop", "-1", "-ss", f"{off:.2f}", "-t", f"{dur + 2:.2f}", "-i", str(music),
        "-filter_complex", fc, "-map", "0:v", "-map", "[a]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{dur:.2f}", str(out_file)
    ], cwd=work, timeout_sec=300)


def smooth_scenes(scenes):
    """Make the footage around an 'original line' run without a jump or a repeat:
    the scene before it ends where the line starts, the scene after starts where it ends."""
    for i, sc in enumerate(scenes):
        if not sc.get("original"):
            continue
        if i > 0 and not scenes[i - 1].get("original"):
            prev = scenes[i - 1]
            if abs(prev["end"] - sc["start"]) <= 3.0 and sc["start"] - prev["start"] >= 3.0:
                prev["end"] = sc["start"]
                prev["tight"] = True   # narration must finish before the line starts
        if i + 1 < len(scenes) and not scenes[i + 1].get("original"):
            nxt = scenes[i + 1]
            if abs(nxt["start"] - sc["end"]) <= 3.0 and nxt["end"] - sc["end"] >= 3.0:
                nxt["start"] = sc["end"]


def fit_wav(wav, ndur, window, work):
    """Speed the narration up a little (at most 1.35x) so it is finished before the line starts."""
    room = window - 0.25
    if ndur <= room or room < 1.0:
        return wav, ndur
    rate = min(ndur / room, 1.35)
    fitted = wav.with_name(wav.stem + "_fit.wav")
    run(["ffmpeg", "-y", "-i", str(wav), "-filter:a", f"atempo={rate:.3f}",
         "-t", f"{room:.2f}", str(fitted)], cwd=work, timeout_sec=60)
    return fitted, min(ndur / rate, room)


def process_scene(client, src, sc, n, j, work, args, total_len):
    if sc.get("original"):
        log(f"  scene {j + 1}: {hms(sc['start'])} - NARRATOR PAUSES FOR THIS LINE: {sc.get('line', '')}")
    else:
        log(f"  scene {j + 1}: {hms(sc['start'])} - {sc['narration']}")
    wav = work / f"s{n}_{j}.wav"
    srt = work / f"s{n}_{j}.ass"
    seg = work / f"seg{n}_{j}.mp4"
    if seg.exists() and seg.stat().st_size > 0:
        log(f"  scene {j + 1}: already rendered, skipping.")
        return j, seg
    time.sleep(0.5 * j)  # avoid bursting the voice quota from parallel workers
    try:
        start = max(0.0, sc["start"])
        end = min(total_len, sc["end"])
        if sc.get("original"):
            dur = min(max(end - start, 1.0), total_len - start)
            line = sc.get("line", "")
            write_ass(line, dur, srt, CAP_RED)
            build_segment(src, start, dur, None, srt, seg, work,
                          (not args.no_captions) and bool(line), args.dialogue_volume,
                          sc.get("focus"))
        else:
            ndur = speak(client, sc["narration"], args.voice, args.style, wav)
            window = end - start
            if sc.get("tight"):
                wav, ndur = fit_wav(wav, ndur, window, work)
                dur = min(window, total_len - start)  # never run into the line that follows
            else:
                dur = min(max(window, ndur + 0.4), total_len - start)
            write_ass(sc["narration"], ndur, srt, hook=sc.get("hook_text"))
            build_segment(src, start, dur, wav, srt, seg, work, not args.no_captions, args.orig_volume,
                          sc.get("focus"))
        log(f"  scene {j + 1}: done")
        return j, seg
    finally:
        wav.unlink(missing_ok=True)
        wav.with_name(wav.stem + "_fit.wav").unlink(missing_ok=True)
        srt.unlink(missing_ok=True)


def build_short(client, src, short, n, work, out_file, args, total_len):
    smooth_scenes(short["scenes"])
    if short.get("hook_text") and short["scenes"] and not short["scenes"][0].get("original") \
            and not args.no_captions:
        short["scenes"][0]["hook_text"] = short["hook_text"]
    rendered = {}
    max_workers = max(1, min(len(short["scenes"]), os.cpu_count() or 2, 2))
    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = [
            pool.submit(process_scene, client, src, sc, n, j, work, args, total_len)
            for j, sc in enumerate(short["scenes"])
        ]
        for fut in as_completed(futures):
            j, seg = fut.result()
            rendered[j] = seg
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)  # do not keep working on a lost cause
        raise
    else:
        pool.shutdown(wait=True)

    ordered_segs = [rendered[j] for j in sorted(rendered)]
    list_path = work / f"list{n}.txt"
    joined = work / f"joined{n}.mp4"
    try:
        list_path.write_text("".join(f"file '{p.name}'\n" for p in ordered_segs))
        run([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path.name,
            "-c", "copy", str(joined)
        ], cwd=work, timeout_sec=180)
        mood = short.get("mood", "dark")
        try:
            music, label = choose_music(args, mood, video_duration(joined), work)
        except Exception as e:
            music, label = None, f"music could not be prepared: {str(e)[:100]}"
        if music:
            try:
                add_music(joined, music, out_file, work, args.music_volume)
                log(f"  music added: {label} (mood: {mood})")
            except Exception as e:
                log(f"  could not add music ({str(e)[:120]}) - saving without it.")
                shutil.copy(joined, out_file)
        else:
            log(f"  NO MUSIC: {label} - saving without music.")
            shutil.copy(joined, out_file)
    finally:
        joined.unlink(missing_ok=True)
        list_path.unlink(missing_ok=True)
        for seg in ordered_segs:
            seg.unlink(missing_ok=True)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--target", type=int, default=45, help="length of each Short in seconds")
    ap.add_argument("--max-shorts", type=int, default=6, help="most Shorts to make from this movie")
    ap.add_argument("--chunk-min", type=float, default=10, help="minutes of movie Gemini watches at once")
    ap.add_argument("--voice", default="Orus",
                    help="Gemini voice: Kore, Puck, Charon, Fenrir, Aoede, Leda, Orus, Zephyr...")
    ap.add_argument("--style", default="deep, calm, ominous cinematic narrator", help="narration/voice style")
    ap.add_argument("--aspect", default="square", choices=["square", "vertical"],
                    help="square = 1:1 (1080x1080), vertical = 9:16 (1080x1920)")
    ap.add_argument("--no-captions", action="store_true")
    ap.add_argument("--orig-volume", type=float, default=0.15, help="movie audio volume under the voice")
    ap.add_argument("--dialogue-volume", type=float, default=1.0,
                    help="volume of the movie's own dialogue in 'original line' scenes")
    ap.add_argument("--music", default="music",
                    help="folder with your own tracks (default: the music/ folder)")
    ap.add_argument("--music-source", default="auto", choices=["auto", "mine", "generated", "off"],
                    help="auto = your track for the mood, else a generated one; mine = any of your tracks; "
                         "generated = always generated; off = no music")
    ap.add_argument("--voice-depth", type=float, default=0.94,
                    help="make the Gemini voice deeper: 0.94 = a little, 1.0 = off")
    ap.add_argument("--music-volume", type=float, default=0.35,
                    help="background music level when nobody is speaking")
    ap.add_argument("--time-budget-min", type=float, default=0,
                    help="stop starting new Shorts after this many minutes (0 = no limit)")
    ap.add_argument("--out-dir", default="output")
    args = ap.parse_args()

    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("Set the GEMINI_API_KEY environment variable first.")
    if not shutil.which("ffmpeg"):
        sys.exit("FFmpeg not found. Install it and try again.")

    if eleven_enabled():
        log(f"Voice: ElevenLabs Adam (voice id {ELEVEN_VOICE_ID}), Gemini voice {args.voice} as backup")
    else:
        log(f"Voice: Gemini {args.voice} (no ELEVENLABS_API_KEY set)")
    VOICE_DEPTH["value"] = args.voice_depth
    own = list_tracks(args.music)
    log(f"Music: source '{args.music_source}', {len(own)} of your own track(s) found, "
        f"generated music {'available' if make_bed else 'NOT available (beds.py missing)'}")
    if not args.no_captions:
        ensure_fonts()

    src = Path(args.video).resolve()
    work = Path("clipper_work").resolve()
    work.mkdir(exist_ok=True)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(exist_ok=True)
    total_len = video_duration(src)
    SRC["w"], SRC["h"] = video_size(src)
    set_aspect(args.aspect)
    log(f"Movie length: {hms(total_len)}  |  movie frame {SRC['w']}x{SRC['h']}  ->  "
        f"{args.aspect} {OUT['w']}x{OUT['h']} cropped around the main point of interest")

    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=types.HttpOptions(api_version="v1beta"),
    )

    chunk_s = max(60.0, args.chunk_min * 60)
    ranges, t = [], 0.0
    while t < total_len - 1:
        dur = min(chunk_s, total_len - t)
        if dur >= 90 or not ranges:
            ranges.append((t, dur))
        t += chunk_s
    per_chunk = max(2, math.ceil(args.max_shorts * 1.5 / len(ranges)))
    log(f"Watching the movie in {len(ranges)} part(s), up to {per_chunk} moments per part.")

    candidates_cache = work / "candidates.json"
    if candidates_cache.exists():
        candidates = json.loads(candidates_cache.read_text(encoding="utf-8"))
        log(f"Loaded {len(candidates)} cached candidate moments.")
    else:
        candidates = []
        for i, (offset, length) in enumerate(ranges, 1):
            proxy = work / f"proxy{i}.mp4"
            try:
                make_proxy(src, proxy, offset, length)
                candidates += analyse_chunk(
                    client, proxy, offset, length, i, len(ranges),
                    per_chunk, args.target, args.style
                )
            except Exception as e:
                log(f"  Part {i} failed: {str(e)[:200]}")
            finally:
                proxy.unlink(missing_ok=True)
            if i < len(ranges):
                time.sleep(10)
        if candidates:
            candidates_cache.write_text(json.dumps(candidates, ensure_ascii=False, indent=2),
                                        encoding="utf-8")

    chosen = select_shorts(candidates, args.max_shorts)
    log(f"\nMaking {len(chosen)} Short(s).  (elapsed {int((time.monotonic() - T0) / 60)} min)")
    if not chosen:
        sys.exit("Gemini did not find any usable moments.")

    made = 0
    for n, short in enumerate(chosen, 1):
        if args.time_budget_min and (time.monotonic() - T0) > args.time_budget_min * 60:
            log(f"\nTime budget of {args.time_budget_min:g} min reached - stopping with {made} Short(s).")
            break
        log(f"\nShort {n}/{len(chosen)} (score {short['score']}): {short['title']}  "
            f"(elapsed {int((time.monotonic() - T0) / 60)} min)")
        out_file = out_dir / f"short_{n:02}.mp4"
        if out_file.exists() and out_file.stat().st_size > 0:
            log(f"  Short {n} already exists, skipping.")
            made += 1
            continue
        try:
            build_short(client, src, short, n, work, out_file, args, total_len)
        except Exception as e:
            log(f"  Short {n} failed and was skipped: {str(e)[:200]}")
            out_file.unlink(missing_ok=True)
            continue
        meta = {
            "title": short["title"],
            "description": short["description"],
            "score": short["score"],
            "scenes": [f"{hms(s['start'])}-{hms(s['end'])}" for s in short["scenes"]],
        }
        out_file.with_suffix(".json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        made += 1
        log(f"  Short {n} saved.")

    if not made:
        sys.exit("No Short could be finished.")
    log(f"\nDone! {made} Short(s) saved in {out_dir}")


if __name__ == "__main__":
    main()
