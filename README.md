# video-edit-kit

Turn a raw talking-head or screen recording into a tight, captioned, loudness-normalised MP4 with one command.
It removes background noise, trims dead air, speeds the video up, burns in captions and levels the audio.
Your original file is never modified.

```bash
.venv/bin/python edit_video.py auto /path/to/raw.mp4
```

## Requirements

- **ffmpeg** built with `libass`, `arnndn` and `libx264` (developed and tested on Linux)
- [**uv**](https://docs.astral.sh/uv/) (creates the Python 3.12 environment) and **curl**
- The **Fira Sans** font, used for the captions. Without it, libass falls back to another font.

## Setup

```bash
git clone <this-repo-url> video-edit-kit
cd video-edit-kit
./setup.sh
```

`setup.sh` creates `.venv`, installs the Python dependencies and downloads the RNNoise model to `models/`.
It is safe to re-run.

## Usage

### `auto`: edit a video from start to finish

```bash
.venv/bin/python edit_video.py auto INPUT.mp4 [options]
```

| Option | Default | Description |
|---|---|---|
| `--speed` | `1.4` | Playback speed of the result. Pitch is preserved. |
| `--min-pause` | `0.35` | Pauses at least this long (seconds) are shortened. |
| `--keep-pause` | `0.15` | Length (seconds) a shortened pause is reduced to. |
| `--model` | `large-v3-turbo` | faster-whisper model used for transcription. |
| `--crf` | `20` | x264 quality. Lower is better and gives larger files. |
| `--no-render` | off | Stop after writing the cut plan and captions, without rendering. |
| `--retranscribe` | off | Ignore the cached `words.json` and transcribe again. |

### `render`: re-render after fixing captions

```bash
.venv/bin/python edit_video.py render /path/to/<name>_edit
```

Use this after hand-editing `captions.srt`. It reuses the cut plan and transcript, so it skips transcription.
The generated `render.sh` in the work folder runs the same command.

### `cuts`: join clips from silent recordings

```bash
.venv/bin/python edit_video.py cuts PLAN.json
```

For screen recordings or filmed screens with no speech, where `auto` has nothing to transcribe. You list the
stretches to keep; the kit joins them into one vertical video (1080×1920, 30 fps unless the plan says otherwise).

```json
{"out": "final.mp4", "audio": "sounds.wav",
 "clips": [{"src": "raw.mp4", "from": 12.0, "seconds": 2.5, "over": ["title.png"]},
           {"src": "raw.mp4", "from": 40.0, "seconds": 3.0, "vf": "crop=1080:1920:0:0"}]}
```

Source frames that share one output frame (60 fps footage made into 30 fps) are blended, mostly the newest with
a trace of the others, instead of dropped. That hides some of the stutter you get when a camera films a screen. `cuts()` in `edit_video.py` lists every setting.
Nothing is cleaned, captioned or loudness-levelled: the only sound is the `audio` file you give it.

## Output

`auto` and `render` write next to the source video:

| File | Description |
|---|---|
| `<name>_edited.mp4` | The final video: cut, sped up, captioned, with `+faststart` for web playback. |
| `poster.jpg` | A caption-free frame, 1280 px wide, for use as a `<video>` poster image. |
| `<name>_edit/captions.srt` | **Edit caption wording here** and keep the timestamps. |
| `<name>_edit/render.sh` | Re-renders the video after you edit `captions.srt`. |
| `<name>_edit/words.json` | Cached word timestamps, so re-runs skip transcription. |
| `<name>_edit/settings.json` | The cut plan and settings that `render` reads. |

The work folder also holds intermediate audio and filtergraph files, which are safe to delete.

## How it works

1. **Clean the audio.** An 80 Hz high-pass filter, then RNNoise (`arnndn`, with the model in `models/bd.rnnn`).
   On one test recording this lowered the noise floor from −54 to −74 dBFS (SNR 23 → 41 dB) and left the
   voice level unchanged.
2. **Transcribe.** faster-whisper (`large-v3-turbo`, CPU, int8) produces word-level timestamps. A 3-minute clip
   took about 40 seconds in testing. `vocab.json` supplies a spelling prompt and regex fixes for names and jargon.
3. **Cut pauses.** Gaps of at least `--min-pause` shrink to `--keep-pause`. Cut points are snapped to measured
   speech energy rather than trusting Whisper's word times alone, so word starts and ends are not clipped.
   Each join gets an 8 ms fade to avoid clicks.
4. **Speed up.** Video uses `setpts` and audio uses `atempo`, which preserves pitch. Output is 60 fps.
5. **Caption.** One line per cue, at most 46 characters, bottom-centre, Fira Sans Bold with an outline.
   Line breaks follow sentence and clause boundaries.
6. **Normalise loudness.** Two-pass EBU R128 to −16 LUFS with a true peak of −1.5 dB.

## Customising the vocabulary

Whisper often mishears names and technical terms, so `vocab.json` has two parts:

- `prompt`: text passed to Whisper as a spelling hint. List the names and terms you expect to say.
- `fixes`: `[regex, replacement]` pairs applied to each caption line after transcription.

The entries in `vocab.json` are placeholders, so replace them with your own names and terms.

To keep a private vocabulary out of version control, put it in `vocab.local.json`, which is gitignored. If that
file exists, the kit uses it instead of `vocab.json`.

## Notes and limitations

- **`auto` overwrites `captions.srt`.** The previous version is kept as `captions.previous.srt`. After hand-editing
  captions, run `render`, not `auto`.
- **Check proper nouns in the SRT.** Whisper can mishear names even with a prompt.
- **`vocab.json` fixes work per caption line.** A phrase split across two lines needs a manual fix in the SRT.
- **Constant frame rate only.** The source must have a constant frame rate. OBS recordings normally do.
- **Why transcription uses ffmpeg for decoding.** PyAV 19.1 breaks faster-whisper's built-in audio decoder
  (a `metadata_errors` `TypeError`), so the kit decodes audio with ffmpeg and passes the samples to Whisper.
- **Why cuts use a single `select` filter.** Cutting with many `trim` and `concat` branches stalled on 1080p60
  footage. One streaming `select` on frame numbers works, with cuts snapped to the frame grid.
- **Safe rendering.** The encode writes `*.part.mp4` and renames it to `*_edited.mp4` only when it finishes,
  so an interrupted render is never mistaken for a finished one.
- **`render.sh` contains absolute paths** to this checkout. If you move the repo, run `render` directly.
