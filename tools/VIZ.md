# tools.viz: look at run results on their images

`tools/viz.py` draws the answers of one or more runs on the images they were given, as either:
- **`html`**: one self-contained page (images embedded). One frame at a time, with prev/next buttons and arrow keys.
- **`video`**: one frame per test item, shown for 1/fps seconds. MP4 if `ffmpeg` is installed, otherwise an animated GIF.

It works for the pilot's box runs and for the bag point runs (prompts A and B). It needs only Python 3 and Pillow, so it runs the same on the **Thor host** (`python3`) and on the **laptop** (`python`). Run it from the `vla_lab/` folder.

Don't run it inside the Docker image: the NGC image has its own `tools` package, which hides this one there.

## What you see

- Every run, and every seed of a run, gets its own colour, shown in the legend. A **line** is a path (exploratory path runs). Supervisor runs show the chosen action (`turn_search`, `go_to`, `arrived_turn`) instead of found / not found.
  - **circle** = the model's point (point runs)
  - **solid box** = the model's box
  - **dashed box or dashed circle** = an object the model says to keep away from (`avoid`)
- With `--objects`, the correct box is **dashed green**. With `--gt all`, the image's other labelled objects (e.g. the red box) are dotted green.
- Under each frame: the item id and category, the instruction, and one line per run:
  - `found` / `not found` / `unreadable` (no JSON) / `cut off` (hit the token limit)
  - `no depth` and `stop (x, y) m` when the run folder has a `located.jsonl` from `vlm.locate`. The stop point is in metres from the robot: x forward, y to the left.
- Frames are in test-list order. For the bags that is time order: keyframe 0, 1, 2 …, with the three instructions of a keyframe one after another.

## Commands

```
python3 -m tools.viz html  RUN_DIR [RUN_DIR ...] --out FILE.html [options]
python3 -m tools.viz video RUN_DIR [RUN_DIR ...] --out FILE.mp4  [--fps 2] [options]
```

| option | meaning |
|---|---|
| `RUN_DIR …` | one or more run folders (each has `results.jsonl`; `located.jsonl` is used if present) |
| `--out` | output file. For `video`: `.mp4` gives MP4 (or a GIF if no ffmpeg is found); `.gif` always gives a GIF |
| `--manifest` | test list. Default: the one the first run used (its `config.json`) |
| `--images` | image folder. Default: the one the first run used |
| `--objects` | `objects.json`: draw the correct boxes |
| `--gt target\|all` | with `--objects`: only the item's target (default), or every labelled object in the image |
| `--filter KEY=VALUE` | keep only matching items; repeat to combine. Keys: `category` (exact; comma list allowed), `instruction`, `image`, `item` (case-insensitive text match) |
| `--labels A B …` | names for the runs, one per run folder, in order (default: model, mode and prompt) |
| `--title` | page title (default: the output file name) |
| `--frame-info JSON` | per-frame facts printed under each frame, from a `{image stem: {key: value}}` file, e.g. `data/bags_v2/frame_labels.json` (phase, bag and red-box visibility) |
| `--fps` | `video` only: frames per second (default 2) |
| `--ffmpeg` | `video` only: path to ffmpeg, if it is not found automatically (see Video) |

## Examples

**Bag runs, prompt A vs prompt B, one page and one video per bag** (as rendered on 2026-11-24):
```
A=runs/bags_v2_A/qwen3.5-9b_nothink/20261124_115700
B=runs/bags_v2_B/qwen3.5-9b_nothink/20261124_122746
python3 -m tools.viz html  $A $B --labels "A point on bag" "B floor point" --objects data/bags_v2/objects.json --gt all \
    --filter image=v06_ --title "bag v06: A vs B" --out runs/bags_v2_viz/v06.html
python3 -m tools.viz video $A $B --labels "A point on bag" "B floor point" --objects data/bags_v2/objects.json --gt all \
    --filter image=v06_ --fps 2 --out runs/bags_v2_viz/v06.mp4
```
Use `--filter image=d07_` for the second bag. To show only the avoid instruction: add `--filter category=avoid`.

**Only one instruction, all keyframes of both bags:**
```
python3 -m tools.viz video $A $B --filter category=target_go --fps 3 --out runs/bags_v2_viz/target_go.gif
```

**Pilot (box runs), thinking off with 3 seeds vs thinking on, only the "absent" and "spatial" items:**
```
python3 -m tools.viz html runs/qwen3.5-9b_nothink/20261119_124238 runs/qwen3.5-9b_think/20261119_124938 \
    --objects data/objects.json --filter category=absent,spatial --out runs/viz/pilot_absent_spatial.html
```

**One image of the pilot as a slow video:**
```
python3 -m tools.viz video runs/qwen3.5-9b_nothink/20261119_124238 --objects data/objects.json \
    --filter image=img_018 --fps 1 --out runs/viz/img_018.gif
```

## Where to run it

- **Laptop:** pull the run folders first, then run with `python` (not `python3`) in Git Bash or PowerShell:
  ```
  bash tools/pull_from_thor.sh runs/bags_v2_A/qwen3.5-9b_nothink/20261124_115700
  python -m tools.viz html runs/bags_v2_A/qwen3.5-9b_nothink/20261124_115700 --out runs/viz/a.html
  start runs\viz\a.html          (PowerShell / cmd; in Git Bash: start runs/viz/a.html)
  ```
- **Thor host:** `ssh thor 'cd ~/vla_lab && python3 -m tools.viz html … --out runs/viz/x.html'`, then copy the result to the laptop with `bash tools/pull_from_thor.sh runs/viz/x.html`.

## In the HTML page

- **→ / PageDown / Space**: next frame. **← / PageUp**: previous frame. **Home / End**: first / last frame.
- The address ends in `#N` (frame N); open `page.html#40` to jump to frame 40.

## Video

- **MP4 (H.264)** when ffmpeg is found. Both machines have it since 2026-11-24:
  - Thor: a static build (ffmpeg 7.0.2, johnvansickle.com, MD5 checked) in `~/.local/bin/ffmpeg`, no root needed
  - laptop: `winget install Gyan.FFmpeg` (ffmpeg 9.1)
- Where the tool looks for ffmpeg, in order:
  1. `--ffmpeg PATH`
  2. the environment variable `VIZ_FFMPEG`
  3. `ffmpeg` on the PATH
  4. `~/.local/bin/ffmpeg`, which a plain `ssh thor '…'` command doesn't have on its PATH
  5. winget's install folder, for laptop shells opened before the install
- **GIF:** written with Pillow when no ffmpeg is found, or when `--out` ends in `.gif`.
- MP4 is about 8× smaller: the bag videos are 1.7–2.2 MB as MP4, 14–17 MB as GIF.
- Every frame has the same size: the legend on top, the image, then a text bar with the instruction and one line per run.

To reinstall ffmpeg on the Thor, e.g. after a factory reset:
```
D=~/.cache/ffmpeg_dl && mkdir -p $D && cd $D
curl -sSLO https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-arm64-static.tar.xz
curl -sSLO https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-arm64-static.tar.xz.md5
md5sum -c ffmpeg-release-arm64-static.tar.xz.md5
tar -xJf ffmpeg-release-arm64-static.tar.xz && mkdir -p ~/.local/bin && cp ffmpeg-*-static/ff{mpeg,probe} ~/.local/bin/
```

## Tests

`tests/test_viz.py`, run on the Thor host with `python3 -m pytest tests/test_viz.py -q`.
