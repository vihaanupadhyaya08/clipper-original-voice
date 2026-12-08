#!/usr/bin/env python3
"""Long video -> short 9:16 story clips with catchy subtitles -> YouTube.

Works on a phone (Termux) and on Colab. Only the standard library is needed,
plus ffmpeg and a speech-to-text engine (whisper.cpp on phone, faster-whisper on Colab).

  python clipper.py movie.mp4 --clips 5            # make clips
  python clipper.py movie.mp4 --clips 5 --upload   # make clips and upload them
  python clipper.py --login                        # one-time YouTube sign-in
  python clipper.py --login --manual               # same, for Codespaces/Colab
  python clipper.py --upload-dir clips             # upload clips made earlier
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

START_PAD, END_PAD = 0.08, 0.20   # seconds of breathing room around speech
MAX_GAP = 2.5                     # don't join consecutive sentences across a bigger silence

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
UPLOAD_URL = ("https://www.googleapis.com/upload/youtube/v3/videos"
              "?uploadType=resumable&part=snippet,status")
SCOPE = "https://www.googleapis.com/auth/youtube.upload"
CONFIG_DIR = Path.home() / ".subtitle-clipper"


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------- http utils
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


# ------------------------------------------------------------------ audio/ASR
def hms(s):
    """'90' / '1:30' / '1:30:00' -> seconds."""
    if s in (None, ""):
        return None
    parts = [float(x) for x in str(s).split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def probe_duration(src):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(src)], capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        sys.exit("Could not read the video (is ffmpeg/ffprobe installed?)")


def extract_wav(src, wav, start, length):
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    if length:
        cmd += ["-t", f"{length:.3f}"]
    cmd += ["-i", str(src), "-vn", "-ac", "1", "-ar", "16000", str(wav)]
    subprocess.run(cmd, check=True)


def find_whisper_cpp():
    for c in (shutil.which("whisper-cli"), shutil.which("whisper-cpp"),
              str(Path.home() / "whisper.cpp/build/bin/whisper-cli")):
        if c and Path(c).exists():
            return c
    return None


def run_whisper_cpp(binary, wav, model_size, language, offset):
    model = os.environ.get("WHISPER_CPP_MODEL") or str(
        Path.home() / f"whisper.cpp/models/ggml-{model_size}.bin")
    if not Path(model).exists():
        sys.exit(f"Whisper model not found: {model}\nRun setup_termux.sh or set WHISPER_CPP_MODEL.")
    with tempfile.TemporaryDirectory() as tmp:
        prefix = str(Path(tmp) / "out")
        cmd = [binary, "-m", model, "-f", str(wav), "-oj", "-of", prefix,
               "-ml", "1", "-sow", "-l", language or "auto",
               "-t", str(min(os.cpu_count() or 4, 4))]
        log("Transcribing with whisper.cpp (slow on a phone: use short ranges)...")
        subprocess.run(cmd, check=True)
        data = json.loads(Path(prefix + ".json").read_text(encoding="utf-8", errors="replace"))
    words = []
    for it in data.get("transcription", []):
        txt = it.get("text", "")
        t = txt.strip()
        if not t or (t[0] in "[(" and t[-1] in "])"):      # [BLANK_AUDIO], (music)
            continue
        s = it["offsets"]["from"] / 1000 + offset
        e = it["offsets"]["to"] / 1000 + offset
        if not re.search(r"\w", t):                        # lone punctuation
            if words:
                words[-1][0] += t
                words[-1][2] = e
        elif txt[:1].isspace() or not words:
            words.append([t, s, e])
        else:                                              # sub-word piece
            words[-1][0] += t
            words[-1][2] = e
    return [[w, round(s, 3), round(e, 3)] for w, s, e in words]


def run_faster_whisper(wav, model_size, language, offset):
    from faster_whisper import WhisperModel
    try:
        import ctranslate2
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:
        device = "cpu"
    log(f"Transcribing with faster-whisper on {device}...")
    model = WhisperModel(model_size, device=device,
                         compute_type="float16" if device == "cuda" else "int8")
    segs, _ = model.transcribe(str(wav), language=language, word_timestamps=True,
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


def get_transcript(src, engine, model_size, language, t_from, t_to):
    duration = probe_duration(src)
    start = t_from or 0.0
    end = min(t_to or duration, duration)
    use_fw = False
    if engine in ("auto", "faster-whisper"):
        try:
            import faster_whisper  # noqa: F401
            use_fw = True
        except ImportError:
            if engine == "faster-whisper":
                sys.exit("pip install faster-whisper")
    cpp = None if use_fw else find_whisper_cpp()
    if not use_fw and not cpp:
        sys.exit("No speech-to-text engine found.\n"
                 "Phone: bash setup_termux.sh   |   Colab/PC: pip install faster-whisper")
    model_size = model_size or ("small" if use_fw else "base")
    tag = re.sub(r"[^a-z0-9.]+", "-", f"{'fw' if use_fw else 'cpp'}-{model_size}-{start:.0f}-{end:.0f}")
    cache = src.with_name(f"{src.name}.{tag}.transcript.json")
    if cache.exists():
        log(f"Using cached transcript: {cache.name} (delete it to redo)")
        return json.loads(cache.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        extract_wav(src, wav, start, end - start if (t_from or t_to) else None)
        words = (run_faster_whisper(wav, model_size, language, start) if use_fw
                 else run_whisper_cpp(cpp, wav, model_size, language, start))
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


# --------------------------------------------------------------------- Gemini
def fmt_time(s):
    m, sec = divmod(int(s), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02}:{sec:02}"


def build_prompt(units, n, lo, hi):
    lines = "\n".join(
        f"[{u['id']}] ({fmt_time(u['start'])}, {u['end'] - u['start']:.1f}s) {u['text']}"
        for u in units)
    return f"""You are an editor making viral short-form clips (YouTube Shorts) from the transcript of a movie, series or video.

Each line is one spoken sentence: [id] (timestamp, duration) text.

Pick {n} different clips. For each clip choose a list of sentence ids:
- The FIRST id must be the most gripping line (shock, conflict, a question, a joke, an emotional moment) so viewers stop scrolling. It may come from later in the story; it plays first.
- Then add the sentences that give just enough context, in story order, so the clip makes sense on its own.
- End on a payoff, punchline or cliffhanger.
- Total length per clip: {lo}-{hi} seconds (add up the durations).
- Use 2-6 groups of consecutive ids. Never invent ids. Clips must not reuse the same sentences.
- Prefer strong dialogue. Avoid credits, filler and small talk.

Return ONLY a JSON array, no commentary:
[{{"title": "...", "description": "...", "hashtags": ["..."], "ids": [12, 13, 14, 80, 81]}}]
"title" is a catchy title under 70 characters, "description" is one or two sentences. Write both in the language of the dialogue.

TRANSCRIPT:
{lines}"""


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    a, b = text.find("["), text.rfind("]")
    return json.loads(text[a:b + 1])


def ask_gemini(prompt, model_name):
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY (free key: aistudio.google.com/apikey)\n"
                 "  export GEMINI_API_KEY=your_key")
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.5}}
    err = None
    for attempt in range(3):
        try:
            r = http_json(GEMINI_URL.format(model=model_name), data=body,
                          headers={"x-goog-api-key": key})
            parts = r["candidates"][0]["content"]["parts"]
            return parse_json("".join(p.get("text", "") for p in parts))
        except Exception as e:
            err = e
            log(f"Gemini attempt {attempt + 1} failed: {e}")
            time.sleep(10 if "429" in str(e) else 3)
    sys.exit(f"Gemini failed: {err}")


# ------------------------------------------------------------------- planning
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
    for p in picks:
        ids = []
        for i in p.get("ids", []):
            try:
                i = int(i)
            except (TypeError, ValueError):
                continue
            if 0 <= i < len(units) and i not in ids:
                ids.append(i)
        if not ids:
            continue
        runs = make_runs(ids, units, duration)
        total = sum(r["end"] - r["start"] for r in runs)
        title = str(p.get("title", "clip"))[:80]
        if not (lo * 0.8 <= total <= hi * 1.2):
            log(f"Skipping '{title}': {total:.0f}s is outside {lo}-{hi}s")
            continue
        if len(set(ids) & used) > 0.3 * len(ids):
            log(f"Skipping '{title}': overlaps an earlier clip")
            continue
        used |= set(ids)
        tags = [str(t).lstrip("#") for t in (p.get("hashtags") or []) if str(t).strip()]
        plans.append({"title": title, "description": str(p.get("description", "")),
                      "hashtags": tags, "runs": runs, "duration": total})
        if len(plans) == n:
            break
    return plans


# ------------------------------------------------------------------ subtitles
def ass_time(t):
    cs = int(round(max(0.0, t) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02}:{s:02}.{cs:02}"


def clean(raw):
    return re.sub(r"[{}\\]", "", raw).strip(".,;:\"“”()[]…—-").upper()


def build_ass(units, runs, W, H, fs, outline, margin_v):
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

    groups, cur = [], []                       # 3 words max on screen
    for w in dw:
        if cur and (w["brk"] or len(cur) >= 3 or w["t0"] - cur[-1]["t1"] > 0.6):
            groups.append(cur)
            cur = []
        cur.append(w)
    if cur:
        groups.append(cur)

    head = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {W}\nPlayResY: {H}\nWrapStyle: 2\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, "
        "Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, "
        "MarginV, Encoding\n"
        f"Style: Default,Arial,{fs},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,"
        f"-1,0,0,0,100,100,0,0,1,{outline},2,2,40,40,{margin_v},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text\n")
    pop = "{\\fscx115\\fscy115\\t(0,90,\\fscx100\\fscy100)}"
    lines = []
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


# --------------------------------------------------------------------- render
def render(src, plan, units, out_path, vertical, lowres):
    if vertical and lowres:
        W, H, fs, outline, mv = 720, 1280, 56, 5, 340
    elif vertical:
        W, H, fs, outline, mv = 1080, 1920, 84, 7, 520
    else:
        W, H, fs, outline, mv = 1280, 720, 52, 4, 60
    if vertical:
        fit = f"crop='min(iw,ih*9/16)':ih,scale={W}:{H},setsar=1"
    else:
        fit = (f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
               f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1")
    runs = plan["runs"]
    src, out_path = Path(src).resolve(), Path(out_path).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "subs.ass").write_text(
            build_ass(units, runs, W, H, fs, outline, mv), encoding="utf-8")
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        for r in runs:
            cmd += ["-ss", f"{r['start']:.3f}", "-t", f"{r['end'] - r['start']:.3f}",
                    "-i", str(src)]
        parts = [f"[{k}:v:0]setpts=PTS-STARTPTS[v{k}];"
                 f"[{k}:a:0]aresample=48000,asetpts=PTS-STARTPTS[a{k}]"
                 for k in range(len(runs))]
        cat = ("".join(f"[v{k}][a{k}]" for k in range(len(runs)))
               + f"concat=n={len(runs)}:v=1:a=1[cv][ca]")
        graph = ";".join(parts + [cat, f"[cv]{fit},ass=subs.ass[v]"])
        cmd += ["-filter_complex", graph, "-map", "[v]", "-map", "[ca]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                "-movflags", "+faststart", str(out_path)]
        subprocess.run(cmd, cwd=tmp, check=True)


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "clip"


# -------------------------------------------------------------------- YouTube
def find_client_secret():
    for d in (Path.cwd(), Path(__file__).resolve().parent, CONFIG_DIR):
        p = d / "client_secret.json"
        if p.exists():
            c = json.loads(p.read_text())
            c = c.get("installed") or c.get("web") or c
            return c["client_id"], c["client_secret"]
    sys.exit("client_secret.json not found. See README: 'Set up YouTube upload'.")


def login(manual=False):
    cid, secret = find_client_secret()
    done = {}
    srv = None
    if manual:      # for Codespaces/Colab, where the browser can't reach this machine
        redirect = "http://127.0.0.1:8080"
    else:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                if "code" in q or "error" in q:
                    done["code"] = q.get("code", [None])[0]
                    done["error"] = q.get("error", [None])[0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"<h2>Signed in. Go back to the terminal.</h2>")

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        redirect = f"http://127.0.0.1:{srv.server_port}"
    url = AUTH_URL + "?" + urllib.parse.urlencode({
        "client_id": cid, "redirect_uri": redirect, "response_type": "code",
        "scope": SCOPE, "access_type": "offline", "prompt": "consent"})
    log("\nOpen this link in your browser and allow access:\n\n" + url + "\n")
    if manual:
        log("The next page will say it can't connect. That's expected.\n"
            "Copy the FULL address from the browser's address bar and paste it here.")
        q = urllib.parse.parse_qs(urllib.parse.urlparse(input("Address: ").strip()).query)
        done["code"], done["error"] = q.get("code", [None])[0], q.get("error", [None])[0]
        done.setdefault("x", 1)
    else:
        if shutil.which("termux-open-url"):
            subprocess.run(["termux-open-url", url])
        while not done:
            srv.handle_request()
    if done.get("error") or not done.get("code"):
        sys.exit(f"Sign-in failed: {done.get('error') or 'no code found in that address'}")
    r = http_json(TOKEN_URL, form={"code": done["code"], "client_id": cid,
                                   "client_secret": secret, "redirect_uri": redirect,
                                   "grant_type": "authorization_code"})
    if "refresh_token" not in r:
        sys.exit("No refresh token returned. Remove the app at "
                 "myaccount.google.com/permissions and run --login again.")
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    (CONFIG_DIR / "token.json").write_text(json.dumps(
        {"refresh_token": r["refresh_token"], "client_id": cid, "client_secret": secret}))
    log("Saved. You can now use --upload.")


def access_token():
    p = CONFIG_DIR / "token.json"
    if not p.exists():
        sys.exit("Not signed in to YouTube. Run: python clipper.py --login")
    t = json.loads(p.read_text())
    r = http_json(TOKEN_URL, form={"client_id": t["client_id"],
                                   "client_secret": t["client_secret"],
                                   "refresh_token": t["refresh_token"],
                                   "grant_type": "refresh_token"})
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
    log("Note: YouTube may keep uploads from new API projects private. "
        "Set them to public in YouTube Studio if needed.")


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?")
    ap.add_argument("--clips", type=int, default=5, help="how many clips to make")
    ap.add_argument("--out-dir", default="clips")
    ap.add_argument("--engine", default="auto", choices=["auto", "faster-whisper", "whispercpp"])
    ap.add_argument("--model", default=None, help="tiny/base/small/medium (default: base on phone, small on Colab)")
    ap.add_argument("--language", default=None, help="e.g. en (default: auto)")
    ap.add_argument("--from", dest="t_from", default=None, help="only use the video from here, e.g. 0:20:00")
    ap.add_argument("--to", dest="t_to", default=None, help="...until here, e.g. 0:50:00")
    ap.add_argument("--gemini-model", default="gemini-2.5-flash")
    ap.add_argument("--min-sec", type=int, default=25)
    ap.add_argument("--max-sec", type=int, default=70)
    ap.add_argument("--landscape", action="store_true", help="keep 16:9 instead of 9:16")
    ap.add_argument("--lowres", action="store_true", help="720x1280 output (faster on a phone)")
    ap.add_argument("--upload", action="store_true", help="upload clips to YouTube when done")
    ap.add_argument("--upload-dir", help="upload clips made earlier from this folder")
    ap.add_argument("--privacy", default="private", choices=["private", "unlisted", "public"])
    ap.add_argument("--interval-hours", type=float, default=0,
                    help="schedule uploads this many hours apart (0 = upload now)")
    ap.add_argument("--login", action="store_true", help="one-time YouTube sign-in")
    ap.add_argument("--manual", action="store_true", help="with --login: paste the redirect address (Codespaces/Colab)")
    a = ap.parse_args()

    if a.login:
        return login(a.manual)
    if a.upload_dir:
        return upload_all(Path(a.upload_dir), a.privacy, a.interval_hours)
    if not a.video:
        ap.error("give a video file (or use --login / --upload-dir)")
    if shutil.which("termux-wake-lock"):          # keep the phone awake while working
        subprocess.run(["termux-wake-lock"])

    src = Path(a.video).resolve()
    if not src.exists():
        sys.exit(f"File not found: {src}")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = get_transcript(src, a.engine, a.model, a.language, hms(a.t_from), hms(a.t_to))
    units = make_units(data["words"])
    if not units:
        sys.exit("No speech found in this video.")
    log(f"{len(units)} sentences. Asking Gemini to pick the best clips...")

    picks = ask_gemini(build_prompt(units, a.clips + 3, a.min_sec, a.max_sec), a.gemini_model)
    plans = plan_clips(units, picks, a.clips, a.min_sec, a.max_sec, data["duration"])
    if not plans:
        sys.exit("Gemini returned no usable clips. Try again or change --min-sec/--max-sec.")
    if len(plans) < a.clips:
        log(f"Only {len(plans)} usable clips (asked for {a.clips}).")

    manifest = []
    for n, plan in enumerate(plans, 1):
        out = out_dir / f"clip_{n:02d}_{slug(plan['title'])}.mp4"
        log(f"[{n}/{len(plans)}] {plan['title']} ({plan['duration']:.0f}s)")
        render(src, plan, units, out, not a.landscape, a.lowres)
        manifest.append({"file": out.name, "title": plan["title"],
                         "description": plan["description"], "hashtags": plan["hashtags"],
                         "duration": round(plan["duration"], 1)})
    (out_dir / "clips.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Done. {len(manifest)} clips in {out_dir}/")
    if a.upload:
        upload_all(out_dir, a.privacy, a.interval_hours)


if __name__ == "__main__":
    main()
