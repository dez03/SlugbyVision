# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

SlugbyVision is a YOLOv8-based computer vision pipeline for detecting rugby players in game footage (St. Mary's game film). It's a single-class detector (`player`, class 0) — no team/position/ball classification yet. There is no application/server; it's a set of standalone scripts run individually.

## Environment

- Python 3.11, Windows, virtualenv in `venv/`.
- Activate: `venv\Scripts\activate` (PowerShell/cmd) — this repo is developed on both Windows and macOS, so scripts avoid OS-specific path assumptions where possible.
- `requirements.txt` is UTF-16 encoded and is a raw `pip freeze` of a much broader environment (includes unrelated packages like Django, boto3, azure-storage-blob — likely pulled in via a Label Studio install, since Label Studio itself is Django-based). When adding a dependency, add it manually rather than regenerating this file with `pip freeze`.
- No test suite, linter, or build step currently exists in this repo.

## Pipeline / data flow

Scripts are run directly (`python <script>.py`); each has its inputs/outputs hardcoded in an `if __name__ == "__main__":` block at the bottom rather than taking CLI args. Update paths there before running.

1. **`preprocessing/extract_frames.py`** — samples N evenly-spaced frames (default 200) from a raw match video (`data/raw/stmarys_raw.mp4`) into `data/frames_to_label/`, named `frame_{idx:04d}_t{MM}m{SS}s.jpg`.
2. Frames are labeled externally in **Label Studio** (bounding boxes, single `player` class), then exported in YOLO format.
3. **`preprocessing/organize_dataset.py`** — matches Label Studio's exported label `.txt` files to the corresponding source images by filename stem, splits into train/val (80/20 by default, `random_seed=42`), and copies both into a YOLO-expected directory layout:
   ```
   datasets/<name>/images/{train,val}/
   datasets/<name>/labels/{train,val}/
   datasets/<name>/data.yaml
   ```
   `data.yaml` is generated with `nc: 1`, `names: {0: player}`. A training script (`train_model.py`, referenced in this script's own next-steps output) does not exist yet.
4. **`detect_players.py`** (repo root) — runs inference on a full video with `ultralytics.YOLO`, using the pretrained `yolov8n.pt` checkpoint in the repo root (COCO weights, `classes=[0]` filters to the "person" class — this is not yet the fine-tuned rugby-player model that the training pipeline above would produce). Writes an annotated `.mp4` with bounding boxes via `results[0].plot()`, printing progress every 30 frames.

## Data directory layout

- `data/raw/` — full-length source match footage (gitignored, large `.mp4`).
- `data/frames_to_label/` — frames extracted for labeling (gitignored).
- `data/labeled_frames/` / `data/labeled_images/` — a Label Studio export already completed for a subset of frames; label `.txt` and image `.jpg` files share a UUID-prefixed filename (e.g. `2ee4c707-frame_0000_t00m00s`).
- Note: `detect_players.py`'s default `INPUT_VIDEO_PATH` (`data/raw/St.Marys1min.mp4`) does not match the actual raw filename used by `extract_frames.py` (`data/raw/stmarys_raw.mp4`) — check which file actually exists in `data/raw/` before running.
