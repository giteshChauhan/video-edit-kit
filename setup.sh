#!/usr/bin/env bash
# Set up video-edit-kit: create the Python environment and download the noise-reduction model.
# Safe to re-run. Requires ffmpeg (built with libass, arnndn and libx264), uv and curl.
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
mkdir -p models
# RNNoise speech model used by ffmpeg's arnndn filter (https://github.com/GregorR/rnnoise-models)
[ -s models/bd.rnnn ] || curl -sSL -o models/bd.rnnn \
  https://raw.githubusercontent.com/GregorR/rnnoise-models/master/beguiling-drafter-2018-08-30/bd.rnnn
echo "Setup complete. Try: .venv/bin/python edit_video.py auto /path/to/video.mp4"
