#!/usr/bin/env python3
"""video-edit-kit: one-command cleanup for talking-head and screen-recording videos.

    edit_video.py auto   INPUT.mp4 [--speed 1.4] [--min-pause 0.35] [--keep-pause 0.15] ...
    edit_video.py render WORKDIR   # re-render after editing WORKDIR/captions.srt
    edit_video.py cuts PLAN.json   # no speech: join the clips listed in the plan (see cuts() below)

`auto` runs these steps in order:
  1. Clean audio   high-pass filter + RNNoise (ffmpeg `arnndn`)  -> audio_clean.wav
  2. Transcribe    faster-whisper with word timestamps           -> words.json (cached)
  3. Plan cuts     shrink long pauses to --keep-pause; snap cut points to real speech energy
  4. Captions      one-line cues on the final (sped-up) timeline -> captions.srt, captions.ass
  5. Render        cut, speed up, burn in captions, normalise loudness
                                                                 -> <name>_edited.mp4, poster.jpg

Working files go in <input folder>/<name>_edit/. The edited video and the poster are written
next to the input. The original file is never modified.

To fix caption wording, edit captions.srt (change the text, keep the timestamps) and run `render`.
"""
import argparse, json, re, shutil, subprocess, sys, wave
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parent
RNN_MODEL = KIT / "models" / "bd.rnnn"
VOCAB_FILE = KIT / "vocab.local.json"      # optional private override, not tracked by git
if not VOCAB_FILE.exists():
    VOCAB_FILE = KIT / "vocab.json"
VOCAB = json.loads(VOCAB_FILE.read_text())

HOP = 0.010          # energy analysis hop, seconds
LEAD, TRAIL = 0.15, 0.30   # seconds of room kept before the first word and after the last
MAX_CH = 46          # max characters per caption line (narrow enough to clear a webcam overlay)
FONT, SIZE, MARGIN_V = "Fira Sans", 46, 14


def run(cmd, capture=False):
    print("+", " ".join(str(c) for c in cmd)[:220], flush=True)
    return subprocess.run([str(c) for c in cmd], check=True, text=True,
                          capture_output=capture)


def probe_fps(path):
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=r_frame_rate", "-of", "default=nw=1:nk=1", path], capture=True).stdout.strip()
    num, _, den = out.partition("/")
    return float(num) / float(den or 1)


def probe_duration(path):
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=nw=1:nk=1", path], capture=True).stdout
    return float(out.strip())


# ── 1. audio ────────────────────────────────────────────────────────────────
def clean_audio(src, out, highpass=80, mix=1.0):
    run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vn", "-ac", "1", "-ar", "48000",
         "-af", f"highpass=f={highpass},arnndn=m={RNN_MODEL}:mix={mix}", out])


def load_wav(path):
    with wave.open(str(path)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        return a, w.getframerate()


def energy_db(path):
    a, sr = load_wav(path)
    win, hop = int(0.020 * sr), int(HOP * sr)
    a = np.pad(a, (0, win))
    frames = np.lib.stride_tricks.sliding_window_view(a, win)[::hop]
    return 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)


# ── 2. transcription ────────────────────────────────────────────────────────
def transcribe(wav, model_name):
    from faster_whisper import WhisperModel
    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=8)
    # decode with ffmpeg ourselves: faster-whisper's own decoder (PyAV) breaks across PyAV versions
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), "-f", "f32le", "-ac", "1",
                          "-ar", "16000", "-"], check=True, capture_output=True).stdout
    audio = np.frombuffer(raw, dtype=np.float32)
    segs, info = model.transcribe(
        audio, language="en", word_timestamps=True, beam_size=5,
        initial_prompt=VOCAB["prompt"], condition_on_previous_text=True,
        vad_filter=True, vad_parameters=dict(min_silence_duration_ms=300, speech_pad_ms=200))
    words = []
    for seg in segs:
        for w in seg.words:
            t = w.word.strip()
            if t:
                words.append({"w": t, "s": round(w.start, 3), "e": round(w.end, 3)})
    return words


# ── 3. cut plan ─────────────────────────────────────────────────────────────
def plan_cuts(words, E, duration, min_pause, keep_pause):
    """Return [(start, end)] source-time segments to keep."""
    speech_level = np.percentile(E, 90)
    thr = speech_level - 32            # frames quieter than this are "silence"
    n = len(E)
    idx = lambda t: min(max(int(t / HOP), 0), n - 1)

    def tail_edge(t, limit):           # where the word's sound really stops
        i = idx(t)
        if E[i] < thr:                 # whisper overshot -> walk back to the last loud frame
            lo = idx(max(t - 0.4, 0))
            while i > lo and E[i] < thr:
                i -= 1
            return (i + 1) * HOP
        hi = idx(limit)                # whisper undershot -> walk forward while still loud
        while i < hi and E[i] >= thr:
            i += 1
        return i * HOP

    def onset_edge(t, limit):          # where the next word's sound really starts
        i = idx(t)
        if E[i] < thr:                 # whisper started early -> walk forward to first loud frame
            hi = idx(min(t + 0.4, duration))
            while i < hi and E[i] < thr:
                i += 1
            return i * HOP
        lo = idx(limit)                # whisper started late -> walk back while still loud
        while i > lo and E[i] >= thr:
            i -= 1
        return (i + 1) * HOP

    segs, cur = [], max(0.0, onset_edge(words[0]["s"], 0) - LEAD)
    for a, b in zip(words, words[1:]):
        tail = tail_edge(a["e"], b["s"])
        onset = onset_edge(b["s"], a["e"])
        if onset - tail >= min_pause:
            segs.append((cur, tail + keep_pause / 2))
            cur = onset - keep_pause / 2
    segs.append((cur, min(duration, tail_edge(words[-1]["e"], duration) + TRAIL)))
    return [(round(s, 3), round(e, 3)) for s, e in segs if e - s > 0.05]


def make_mapper(segs, speed):
    table, cum = [], 0.0
    for s, e in segs:
        table.append((s, e, cum))
        cum += e - s

    def to_final(t):
        best = None
        for s, e, c in table:
            if s <= t <= e:
                return (c + t - s) / speed
            d = min(abs(t - s), abs(t - e))
            if best is None or d < best[0]:
                best = (d, (c + (0 if t < s else e - s)) / speed)
        return best[1]
    return to_final, cum / speed


# ── 4. captions ─────────────────────────────────────────────────────────────
def fix_text(text):
    for pat, rep in VOCAB["fixes"]:
        text = re.sub(pat, rep, text)
    return text


WEAK_END = {"a", "an", "the", "to", "of", "and", "or", "with", "for", "in", "on", "our", "your", "is", "we", "i", "if", "that", "at", "by"}


def split_sentence(sent):
    """Split one sentence (list of words) into balanced one-line chunks <= MAX_CH, preferring clause breaks."""
    text_len = lambda ws: len(" ".join(x["w"] for x in ws))
    k = -(-text_len(sent) // MAX_CH)
    if k <= 1:
        return [sent]
    target, chunks, i = text_len(sent) / k, [], 0
    while i < len(sent):
        if text_len(sent[i:]) <= MAX_CH:
            chunks.append(sent[i:]); break
        best = None
        for j in range(i + 1, len(sent)):
            n = text_len(sent[i:j])
            if n > MAX_CH:
                break
            last = sent[j - 1]["w"]
            score = abs(n - target) - (6 if re.search(r"[,;:]$", last) else 0) \
                + (8 if last.lower().strip(",.") in WEAK_END else 0)
            if best is None or score < best[0]:
                best = (score, j)
        chunks.append(sent[i:best[1]]); i = best[1]
    return chunks


def build_cues(words, to_final):
    sentences, cur = [], []
    for w in words:
        cur.append(w)
        if re.search(r"[.!?]$", w["w"]):
            sentences.append(cur); cur = []
    if cur:
        sentences.append(cur)
    cues = [c for sent in sentences for c in split_sentence(sent)]
    out = []
    for i, c in enumerate(cues):
        start = to_final(c[0]["s"]) - 0.08
        end = to_final(c[-1]["e"]) + 0.15
        if i + 1 < len(cues):
            end = min(end, to_final(cues[i + 1][0]["s"]) - 0.02)
        if out:
            start = max(start, out[-1][1] + 0.01)
        end = max(end, start + 0.6)
        out.append((max(start, 0), end, fix_text(" ".join(x["w"] for x in c))))
    return out


def ts(t, comma=True):
    t = max(t, 0)
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d}{',' if comma else '.'}{int(round((s % 1) * 1000)) % 1000:03d}"


def write_srt(cues, path):
    path.write_text("\n\n".join(f"{i}\n{ts(s)} --> {ts(e)}\n{txt}"
                                for i, (s, e, txt) in enumerate(cues, 1)) + "\n", encoding="utf-8")


def srt_to_ass(srt_path, ass_path, height=1080):
    scale = height / 1080
    blocks = re.split(r"\n\s*\n", srt_path.read_text(encoding="utf-8").strip())
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{FONT},{SIZE},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,0,0,{MARGIN_V},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"""
    def t(x):
        h, m, rest = x.strip().split(":")
        s, ms = rest.replace(".", ",").split(",")
        return f"{int(h)}:{m}:{s}.{int(ms) // 10:02d}"
    lines = [head]
    for b in blocks:
        p = b.strip().split("\n")
        if len(p) < 3:
            continue
        a, c = p[1].split("-->")
        text = " ".join(x.strip() for x in p[2:]).replace("{", "(").replace("}", ")")
        lines.append(f"Dialogue: 0,{t(a)},{t(c)},Cap,,0,0,0,,{text}")
    ass_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ── 5. render ───────────────────────────────────────────────────────────────
def render(work, cfg):
    src, speed = cfg["source"], cfg["speed"]
    srt_to_ass(work / "captions.srt", work / "captions.ass")
    fade = 0.008

    # snap every cut to the source frame grid so audio and video lengths match exactly (no drift)
    fps = probe_fps(src)
    frames = [(round(s * fps), round(e * fps)) for s, e in cfg["segments"]]
    frames = [(a, b) for a, b in frames if b > a]
    segs = [(round(a / fps, 6), round(b / fps, 6)) for a, b in frames]

    # audio: cut (with 8 ms fades so joins never click) -> speed -> gentle compression
    parts, labels = [], []
    for i, (s, e) in enumerate(segs):
        parts.append(f"[0:a]atrim={s}:{e},asetpts=PTS-STARTPTS,afade=t=in:d={fade},"
                     f"afade=t=out:st={max(e - s - fade, 0):.3f}:d={fade}[a{i}]")
        labels.append(f"[a{i}]")
    parts.append("".join(labels) + f"concat=n={len(segs)}:v=0:a=1,atempo={speed},"
                 "acompressor=threshold=-26dB:ratio=2.5:attack=8:release=120:makeup=2[a]")
    (work / "audio.filtergraph").write_text(";\n".join(parts))
    run(["ffmpeg", "-v", "error", "-y", "-i", work / "audio_clean.wav",
         "-filter_complex_script", work / "audio.filtergraph", "-map", "[a]",
         "-ar", "48000", work / "audio_assembled.wav"])

    # loudness: two-pass EBU R128 to -16 LUFS (a common target for web video), true peak -1.5 dB
    tgt = "I=-16:TP=-1.5:LRA=9"
    out = run(["ffmpeg", "-hide_banner", "-i", work / "audio_assembled.wav", "-af",
               f"loudnorm={tgt}:print_format=json", "-f", "null", "-"], capture=True).stderr
    m = json.loads(out[out.rindex("{"):])
    ln = (f"loudnorm={tgt}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
          f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
          f"offset={m['target_offset']}:linear=true")
    run(["ffmpeg", "-v", "error", "-y", "-i", work / "audio_assembled.wav", "-af", ln,
         "-ar", "48000", work / "audio_final.wav"])

    # video: keep only the wanted frames (one streaming `select` — many trim+concat branches stalled on
    # 1080p60) -> renumber at a constant rate -> speed -> 60 fps -> burn captions
    keep = "+".join(f"between(n,{a},{b - 1})" for a, b in frames)
    (work / "video.filtergraph").write_text(
        f"[0:v]select='{keep}',setpts=N/FRAME_RATE/TB,setpts=PTS/{speed},fps=60,ass=captions.ass[vout]")
    out_mp4 = work.parent / f"{Path(src).stem}_edited.mp4"
    part = out_mp4.with_name(out_mp4.stem + ".part.mp4")      # only renamed into place once complete
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", src, "-i", work / "audio_final.wav",
           "-filter_complex_script", "video.filtergraph", "-map", "[vout]", "-map", "1:a",
           "-c:v", "libx264", "-preset", "slow", "-crf", str(cfg["crf"]), "-pix_fmt", "yuv420p",
           "-profile:v", "high", "-c:a", "aac", "-b:a", "160k", "-ac", "2", "-shortest", part]
    subprocess.run([str(c) for c in cmd], check=True, cwd=work)
    run(["ffmpeg", "-v", "error", "-y", "-i", part, "-c", "copy", "-movflags", "+faststart", out_mp4])
    part.unlink()

    # poster: a clean frame (no captions) 0.8 s after the first kept segment starts
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{segs[0][0] + 0.8}", "-i", src, "-frames:v", "1",
         "-vf", "scale=1280:-2", "-q:v", "4", out_mp4.with_name("poster.jpg")])
    mb = out_mp4.stat().st_size / 1e6
    print(f"\nDone: {out_mp4}  ({probe_duration(out_mp4):.1f}s, {mb:.1f} MB)")
    return out_mp4


# ── cuts: footage with nobody talking ───────────────────────────────────────
def probe_colour(path):
    """The colour tags a video carries, under the names the `setparams` filter uses for them."""
    names = {"color_range": "range", "color_space": "colorspace", "color_primaries": "color_primaries",
             "color_transfer": "color_trc"}
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=" + ",".join(names),
               "-of", "json", path], capture=True).stdout
    stream = json.loads(out)["streams"][0]
    return {names[k]: v for k, v in stream.items() if k in names and v not in ("unknown", "reserved")}


def cuts(plan_file):
    """Join the stretches of video listed in a JSON plan. Nothing is transcribed, so silent recordings work.

    {"out": "final.mp4", "size": [1080, 1920], "fps": 30, "crf": 18, "audio": "mix.wav",
     "clips": [{"src": "raw.mp4", "from": 12.0, "seconds": 2.5, "take": 1.5, "speed": 1,
                "vf": "crop=...", "over": ["title.png"]}]}

    Paths are relative to the plan's folder. Without "seconds" the whole source is used. "take" uses less
    footage than "seconds" and holds the last picture. "vf" is applied before fitting into "size"; give one
    for HDR footage, with the tone mapping in it. "over" pictures are laid on top, full frame.
    """
    plan_file = Path(plan_file).resolve()
    plan = json.loads(plan_file.read_text())
    base = plan_file.parent
    W, H = plan.get("size", [1080, 1920])
    fps, crf = plan.get("fps", 30), plan.get("crf", 18)
    out = base / plan.get("out", f"{plan_file.stem}.mp4")
    work = base / f"{out.stem}_parts"
    work.mkdir(exist_ok=True)

    parts = []
    for i, c in enumerate(plan["clips"]):
        src = base / c["src"]
        start, speed = c.get("from", 0), c.get("speed", 1)
        seconds = c.get("seconds") or (probe_duration(src) - start) / speed
        mix = max(1, round(probe_fps(src) * speed / fps))     # source frames that share one output frame
        chain = ["setpts=(PTS-STARTPTS)/" + str(speed), f"fps={fps * mix}"]
        colour = probe_colour(src)
        if mix > 1:     # mostly the newest frame with a trace of the rest: evens out the stutter of a filmed
            weights = " ".join(["1"] * (mix - 1) + ["3"])      # screen better than dropping, with little ghosting
            chain += [f"tmix=frames={mix}:weights='{weights}'", f"framestep={mix}"]
            if colour:  # tmix drops the colour tags, and without them zscale cannot convert HDR footage
                chain.append("setparams=" + ":".join(f"{k}={v}" for k, v in colour.items()))
        vf, matrix = c.get("vf"), ""
        if vf:
            chain.append(vf)
        else:
            matrix = f":in_color_matrix={'bt601' if colour.get('colorspace') in ('bt470bg', 'smpte170m') else 'bt709'}"
        chain += [f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos{matrix}", "format=gbrp",
                  f"pad={W}:{H}:-1:-1", "tpad=stop=-1:stop_mode=clone"]

        inputs = ["-ss", start, "-t", c.get("take", seconds + 0.2) * speed, "-i", src]
        graph, last = f"[0:v]{','.join(chain)}[v0]", "v0"
        for n, picture in enumerate(c.get("over", []), 1):
            inputs += ["-loop", "1", "-framerate", fps, "-i", base / picture]
            graph += f";[{last}][{n}:v]overlay=format=gbrp[v{n}]"
            last = f"v{n}"
        graph += f";[{last}]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[out]"

        part = work / f"{i:03d}.mp4"
        run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", graph, "-map", "[out]", "-an",
             "-frames:v", round(seconds * fps), "-c:v", "libx264", "-preset", "slow", "-crf", crf,
             "-profile:v", "high", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
             part])
        parts.append(part)

    listing = work / "parts.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in parts))
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", listing]
    if plan.get("audio"):
        cmd += ["-i", base / plan["audio"], "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k",
                "-ar", "48000", "-shortest"]
    partial = out.with_name(out.stem + ".part.mp4")
    run(cmd + ["-c:v", "copy", "-movflags", "+faststart", partial])
    partial.replace(out)
    shutil.rmtree(work)
    print(f"\nDone: {out}  ({probe_duration(out):.1f}s, {out.stat().st_size / 1e6:.1f} MB)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("auto", help="clean, transcribe, cut, caption and render a video")
    a.add_argument("input", help="path to the source video (constant frame rate)")
    a.add_argument("--speed", type=float, default=1.4, help="playback speed of the result (default: %(default)s)")
    a.add_argument("--min-pause", type=float, default=0.35,
                   help="pauses at least this long are shortened, in seconds (default: %(default)s)")
    a.add_argument("--keep-pause", type=float, default=0.15,
                   help="length a shortened pause is reduced to, in seconds (default: %(default)s)")
    a.add_argument("--model", default="large-v3-turbo", help="faster-whisper model (default: %(default)s)")
    a.add_argument("--crf", type=int, default=20,
                   help="x264 quality; lower is better and larger (default: %(default)s)")
    a.add_argument("--no-render", action="store_true", help="stop after writing the cut plan and captions")
    a.add_argument("--retranscribe", action="store_true", help="ignore the cached words.json and transcribe again")
    r = sub.add_parser("render", help="re-render from an existing work folder, e.g. after editing captions.srt")
    r.add_argument("workdir", help="the <name>_edit folder created by `auto`")
    c = sub.add_parser("cuts", help="join the clips listed in a JSON plan (footage without speech)")
    c.add_argument("plan", help="path to the plan file")
    args = ap.parse_args()

    if args.cmd == "cuts":
        cuts(args.plan)
        return

    if args.cmd == "render":
        work = Path(args.workdir).resolve()
        render(work, json.loads((work / "settings.json").read_text()))
        return

    src = Path(args.input).resolve()
    work = src.parent / f"{src.stem}_edit"
    work.mkdir(exist_ok=True)
    dur = probe_duration(src)

    if not (work / "audio_clean.wav").exists():
        clean_audio(src, work / "audio_clean.wav")
    if args.retranscribe or not (work / "words.json").exists():
        (work / "words.json").write_text(json.dumps(transcribe(work / "audio_clean.wav", args.model), indent=1))
    words = json.loads((work / "words.json").read_text())

    segs = plan_cuts(words, energy_db(work / "audio_clean.wav"), dur, args.min_pause, args.keep_pause)
    fps = probe_fps(src)               # snap to the frame grid so captions line up with the render exactly
    segs = [(round(round(s * fps) / fps, 6), round(round(e * fps) / fps, 6)) for s, e in segs]
    segs = [(s, e) for s, e in segs if e > s]
    to_final, final_dur = make_mapper(segs, args.speed)
    cues = build_cues(words, to_final)
    if (work / "captions.srt").exists():      # keep hand edits: the old file is saved, not lost
        (work / "captions.srt").replace(work / "captions.previous.srt")
    write_srt(cues, work / "captions.srt")
    cfg = {"source": str(src), "speed": args.speed, "crf": args.crf, "segments": segs}
    (work / "settings.json").write_text(json.dumps(cfg, indent=1))
    (work / "render.sh").write_text(
        f'#!/usr/bin/env bash\n# Fix wording in captions.srt (keep the times), then run this.\n'
        f'"{KIT}/.venv/bin/python" "{KIT}/edit_video.py" render "$(dirname "$0")"\n')
    (work / "render.sh").chmod(0o755)
    kept = sum(e - s for s, e in segs)
    print(f"\nsource {dur:.1f}s -> kept {kept:.1f}s ({dur - kept:.1f}s of pauses removed, {len(segs)} segments)"
          f" -> {final_dur:.1f}s at {args.speed}x, {len(cues)} caption cues")
    if not args.no_render:
        render(work, cfg)


if __name__ == "__main__":
    sys.exit(main())
