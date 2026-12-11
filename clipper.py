#!/usr/bin/env python3
"""Long video (movie/series/podcast) -> short 9:16 story clips with a strong hook,
rising suspense, a cliffhanger ending and catchy subtitles -> optional YouTube upload.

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
MAX_GAP = 2.5                     # don't join consecutive sentences across a bigger silence
HOOK_SECONDS = 3.2                # how long the on-screen hook text stays
FADE_OUT = 0.5                    # fade to black on the cliffhanger

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
TOKEN_URL = "https://oauth2.googleapis.com/token"
UPLOAD_URL = ("https://www.googleapis.com/upload/youtube/v3/videos"
              "?uploadType=resumable&part=snippet,status")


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
    return units


# ----------------------------------------------------------------------- Gemini
def fmt_time(s):
    m, sec = divmod(int(s), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02}:{sec:02}"


def transcript_text(units):
    return "\n".join(f"[{u['id']}] ({fmt_time(u['start'])}, {u['end'] - u['start']:.1f}s) {u['text']}"
                     for u in units)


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
        for attempt in range(2):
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
                log(f"Gemini ({m}) attempt {attempt + 1} failed: {msg[:200]}")
                if "HTTP 404" in msg or "NOT_FOUND" in msg:
                    break                      # model retired: try the next one
                time.sleep(20 if "429" in msg else 3)
    if fatal:
        sys.exit(f"Gemini failed on every model: {err}")
    return None


def analyse_story(units, model):
    """Pass 1: understand the whole story so scenes can be connected sensibly."""
    prompt = f"""You are a story analyst. Below is the transcript of a movie, series or video, one spoken sentence per line: [id] (time, duration) text.

List the key story beats in order (about 15-30 for a feature film). For each beat give:
{{"first_id": int, "last_id": int, "summary": "what happens, naming who is involved", "tension": 1-10, "kind": "setup|conflict|threat|twist|reveal|emotional|funny|cliffhanger"}}
Also give "premise": one sentence describing the whole story.

Return ONLY JSON: {{"premise": "...", "beats": [...]}}

TRANSCRIPT:
{transcript_text(units)}"""
    res = ask_gemini(prompt, model, fatal=False)
    if isinstance(res, dict) and res.get("beats"):
        beats = "\n".join(
            f"- ids {b.get('first_id')}-{b.get('last_id')} [{b.get('kind')}, tension {b.get('tension')}]: {b.get('summary')}"
            for b in res["beats"] if isinstance(b, dict))
        return f"Premise: {res.get('premise', '')}\n{beats}"
    return "(no story outline available)"


def compose_clips(units, outline, n, lo, hi, model):
    """Pass 2: build mini-stories: hook -> context -> escalation -> cliffhanger."""
    prompt = f"""You are a top short-form editor (YouTube Shorts / TikTok) making a gripping trailer-style clip from a movie, series or video.

STORY OUTLINE (so you understand the whole story):
{outline}

Build {n} different clips. Each clip is an ordered list of sentence ids, played in the order you give, and MUST follow this structure:
1. HOOK (first 1-2 sentences, under 5 seconds): the most gripping line in the story: a shock, threat, accusation, secret, impossible question or twist. It may come from late in the film. Never start with greetings or small talk.
2. CONTEXT (1-3 sentences): just enough from EARLIER scenes so a stranger understands who is involved and what is at stake. You may combine up to 3 different scenes. Make sure the clip explains who "he/she/they" are.
3. ESCALATION (1-3 sentences): rising stakes, conflict, lies being exposed, time running out.
4. CLIFFHANGER (last 1-2 sentences): END on an unresolved moment: an unanswered question, a threat hanging, a door about to open, a decision not yet revealed. NEVER include the answer or resolution. Stop right before the payoff so viewers must watch the full film.

Rules:
- Total length per clip: {lo}-{hi} seconds (add up the durations).
- Use only ids from the transcript. Never invent ids. Different clips must use different sentences.
- Prefer scenes with strong dialogue and emotion. Skip credits, filler, exposition dumps.
- Each clip must make sense on its own, with a clear beginning, middle and a hanging end.

Return ONLY a JSON array:
[{{"title": "catchy title under 70 characters, no spoilers", "hook_text": "3-7 word ALL CAPS teaser shown on screen, creates curiosity", "description": "one or two sentences that tease without spoiling", "hashtags": ["..."], "ids": [80, 81, 12, 13, 14, 45, 46, 47], "cliffhanger": "the unanswered question the clip ends on"}}]
Write title, hook_text and description in the language of the dialogue.

TRANSCRIPT:
{transcript_text(units)}"""
    res = ask_gemini(prompt, model)
    return res if isinstance(res, list) else []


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


def review_clips(units, picks, model):
    """Pass 3: a critic scores each clip and trims or reorders it (never adds)."""
    blocks = []
    for k, p in enumerate(picks):
        p["ids"] = valid_ids(p.get("ids"), units)
        body = "\n".join(f"[{i}] {units[i]['text']}" for i in p["ids"])
        blocks.append(f"CLIP {k} - {p.get('title', '')}\n{body}")
    prompt = f"""Review these clips as a ruthless short-form editor. Each clip lists sentences in play order.

For each clip judge:
- hook: does the very first line grab attention in 2 seconds?
- sense: could a stranger who has not seen the film follow it?
- cliffhanger: does the LAST sentence leave a question, threat or reveal hanging, with no resolution?

You may fix a clip ONLY by reordering or dropping sentences already in it (for example drop the last sentences if they resolve the suspense, move the strongest line to the start, drop confusing sentences). Never add new ids.

Return ONLY a JSON array with one item per clip:
[{{"index": 0, "score": 1-10, "ids": [ordered ids to keep]}}]

{chr(10).join(blocks)}"""
    res = ask_gemini(prompt, model, fatal=False)
    if not isinstance(res, list):
        return picks
    for r in res:
        try:
            p = picks[int(r["index"])]
            p["score"] = float(r.get("score", 5))
            new = valid_ids(r.get("ids"), units)
            if new and set(new) <= set(p["ids"]):
                p["ids"] = new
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
    return runs


def plan_clips(units, picks, n, lo, hi, duration):
    plans, used = [], set()
    for p in sorted(picks, key=lambda p: -float(p.get("score", 5))):
        ids = valid_ids(p.get("ids"), units)
        if not ids:
            continue
        runs = make_runs(ids, units, duration)
        total = sum(r["end"] - r["start"] for r in runs)
        title = str(p.get("title", "clip"))[:80]
        if not (lo * 0.6 <= total <= hi * 1.2):
            log(f"Skipping '{title}': {total:.0f}s is outside {lo}-{hi}s")
            continue
        if len(set(ids) & used) > 0.3 * len(ids):
            log(f"Skipping '{title}': overlaps a better clip")
            continue
        used |= set(ids)
        tags = [str(t).lstrip("#") for t in (p.get("hashtags") or []) if str(t).strip()]
        plans.append({"title": title, "hook_text": str(p.get("hook_text") or title),
                      "description": str(p.get("description", "")), "hashtags": tags,
                      "cliffhanger": str(p.get("cliffhanger", "")),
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


def build_ass(units, runs, hook_text, size):
    W, H, fs, outline, margin_v, hook_mv, wrap = size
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
                     "{\\fad(120,250)}" + wrapped)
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
def render(src, plan, units, out_path, vertical, music=None, music_vol=0.18):
    if vertical:                       # W, H, font, outline, sub margin, hook margin, hook wrap
        size = (1080, 1920, 84, 7, 520, 260, 16)
        fit = "crop='min(iw,ih*9/16)':ih,scale=1080:1920,setsar=1"
    else:
        size = (1280, 720, 52, 4, 60, 50, 30)
        fit = ("scale=1280:720:force_original_aspect_ratio=decrease,"
               "pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1")
    runs = plan["runs"]
    total = sum(r["end"] - r["start"] for r in runs)
    fade_at = max(total - FADE_OUT, 0)
    src, out_path = Path(src).resolve(), Path(out_path).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "subs.ass").write_text(
            build_ass(units, runs, plan["hook_text"], size), encoding="utf-8")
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
        video = f"[cv]{fit},ass=subs.ass,fade=t=out:st={fade_at:.2f}:d={FADE_OUT}[v]"
        if music:                      # music ducks (gets quieter) while people speak
            k = len(runs)
            audio = [f"[ca]asplit=2[dlg][sc]",
                     f"[{k}:a:0]aresample=48000,atrim=duration={total:.2f},"
                     f"volume={music_vol},asetpts=PTS-STARTPTS[mus]",
                     "[mus][sc]sidechaincompress=threshold=0.02:ratio=10:attack=10:release=400[duck]",
                     "[dlg][duck]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[mix]",
                     f"[mix]afade=t=out:st={fade_at:.2f}:d={FADE_OUT}[a]"]
        else:
            audio = [f"[ca]afade=t=out:st={fade_at:.2f}:d={FADE_OUT}[a]"]
        graph = ";".join(parts + [cat, video] + audio)
        cmd += ["-filter_complex", graph, "-map", "[v]", "-map", "[a]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                "-movflags", "+faststart", str(out_path)]
        subprocess.run(cmd, cwd=tmp, check=True)


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "clip"


# ----------------------------------------------------------------------- YouTube
def access_token():
    try:
        r = http_json(TOKEN_URL, form={"client_id": os.environ["YT_CLIENT_ID"],
                                       "client_secret": os.environ["YT_CLIENT_SECRET"],
                                       "refresh_token": os.environ["YT_REFRESH_TOKEN"],
                                       "grant_type": "refresh_token"})
    except KeyError as e:
        sys.exit(f"Missing {e}. Set YT_CLIENT_ID, YT_CLIENT_SECRET and YT_REFRESH_TOKEN.")
    return r["access_token"]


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


def upload_all(out_dir, privacy, interval_hours):
    manifest = json.loads((out_dir / "clips.json").read_text(encoding="utf-8"))
    token = access_token()
    now = datetime.now(timezone.utc)
    for i, c in enumerate(manifest):
        if c.get("youtube_url"):
            continue
        when = None
        if interval_hours > 0:
            when = (now + timedelta(hours=interval_hours * (i + 1))).strftime("%Y-%m-%dT%H:%M:%SZ")
        desc = (c["description"] + "\n\n" + " ".join("#" + t for t in c["hashtags"]) + " #Shorts").strip()
        log(f"Uploading {c['file']} ...")
        try:
            vid = upload_video(out_dir / c["file"], c["title"], desc, c["hashtags"],
                               privacy, when, token)
            c["youtube_url"] = f"https://youtu.be/{vid}"
            log("  ->", c["youtube_url"])
        except Exception as e:
            log(f"  upload failed: {e}")
        (out_dir / "clips.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    log("Note: YouTube keeps uploads from new API projects private. "
        "Set them to public in YouTube Studio if needed.")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?")
    ap.add_argument("--clips", type=int, default=3, help="how many clips to make")
    ap.add_argument("--out-dir", default="clips")
    ap.add_argument("--model", default="base", help="whisper: tiny/base/small/medium")
    ap.add_argument("--language", default=None, help="e.g. en (default: auto)")
    ap.add_argument("--from", dest="t_from", default=None, help="start, e.g. 0:20:00")
    ap.add_argument("--to", dest="t_to", default=None, help="end, e.g. 0:50:00")
    ap.add_argument("--gemini-model", default="gemini-3.5-flash",
                    help="falls back to other models automatically if this one is retired")
    ap.add_argument("--min-sec", type=int, default=30)
    ap.add_argument("--max-sec", type=int, default=75)
    ap.add_argument("--landscape", action="store_true", help="keep 16:9 instead of 9:16")
    ap.add_argument("--music", default=None, help="background music file (mp3/m4a/wav), looped and ducked under speech")
    ap.add_argument("--music-volume", type=float, default=0.18, help="music loudness, 0.05 quiet - 0.4 loud")
    ap.add_argument("--upload", action="store_true", help="upload clips to YouTube when done")
    ap.add_argument("--upload-dir", help="upload clips made earlier from this folder")
    ap.add_argument("--privacy", default="private", choices=["private", "unlisted", "public"])
    ap.add_argument("--interval-hours", type=float, default=0,
                    help="schedule uploads this many hours apart (0 = upload now)")
    a = ap.parse_args()

    if a.upload_dir:
        return upload_all(Path(a.upload_dir), a.privacy, a.interval_hours)
    if not a.video:
        ap.error("give a video file (or use --upload-dir)")
    src = Path(a.video).resolve()
    if not src.exists():
        sys.exit(f"File not found: {src}")
    if a.music and not Path(a.music).exists():
        sys.exit(f"Music file not found: {a.music}")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = get_transcript(src, a.model, a.language, hms(a.t_from), hms(a.t_to))
    units = make_units(data["words"])
    if not units:
        sys.exit("No speech found in this video.")
    log(f"{len(units)} sentences.")

    log("1/3 Reading the whole story...")
    outline = analyse_story(units, a.gemini_model)
    log("2/3 Building hook -> suspense -> cliffhanger clips...")
    picks = compose_clips(units, outline, a.clips + 2, a.min_sec, a.max_sec, a.gemini_model)
    if not picks:
        sys.exit("Gemini returned no clips. Try again.")
    log("3/3 Reviewing and tightening them...")
    picks = review_clips(units, picks, a.gemini_model)

    plans = plan_clips(units, picks, a.clips, a.min_sec, a.max_sec, data["duration"])
    if not plans:
        sys.exit("No usable clips. Try again or change --min-sec/--max-sec.")
    if len(plans) < a.clips:
        log(f"Only {len(plans)} usable clips (asked for {a.clips}).")

    manifest = []
    for n, plan in enumerate(plans, 1):
        out = out_dir / f"clip_{n:02d}_{slug(plan['title'])}.mp4"
        log(f"[{n}/{len(plans)}] {plan['title']} ({plan['duration']:.0f}s, score {plan['score']})")
        render(src, plan, units, out, not a.landscape, a.music, a.music_volume)
        manifest.append({"file": out.name, "title": plan["title"], "hook_text": plan["hook_text"],
                         "description": plan["description"], "hashtags": plan["hashtags"],
                         "cliffhanger": plan["cliffhanger"],
                         "duration": round(plan["duration"], 1)})
    (out_dir / "clips.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Done. {len(manifest)} clips in {out_dir}/")
    if a.upload:
        upload_all(out_dir, a.privacy, a.interval_hours)


if __name__ == "__main__":
    main()
