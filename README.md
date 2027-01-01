# lineart — Image → Qwen-Image-Edit → line drawing → plotter SVG

English | [简体中文](README.zh-CN.md)

One pipeline, one job: **feed in any picture, let Qwen-Image-Edit-2511 redraw it as a minimal black-and-white line drawing, then turn that into an SVG a pen-plotter robot can draw.**

- Full loop: phone upload → line drawing → a DexArm robot arm draws it on paper, after someone confirms
- Two backends: Alibaba Cloud Model Studio (default, paid) or a local ComfyUI
- Local model: `Qwen-Image-Edit-2511` FP8 + the 4-step Lightning LoRA, running on a local ComfyUI
- Prompts, style presets and sampling settings all live in one file: `configs/qwen_edit.yaml`
- VRAM: runs on 8 GiB (`--lowvram --cache-none`, about 40 s per image at 4 steps)

> The older SD 1.5 / FLUX / Qwen2.5-VL prompting pipeline has been moved to `attic/`. It is no longer maintained and is not part of the dependencies.

---

## From photo to paper

```
phone (QR code) ──► upload service ──► line drawing (cloud or a LAN GPU PC) ──► plotter SVG
                                                                                  │ confirm on the big screen or phone
                                                          DexArm ◄── G-code over USB serial
```

| Part | What it does | Docs |
| --- | --- | --- |
| DexArm driver | Scales the SVG to millimetres, generates G-code and streams it over serial; refuses to draw anything outside the allowed area, lifts the pen on Ctrl+C | [docs/dexarm.md](docs/dexarm.md) |
| Kiosk | Watches for new photos, generates the drawing, draws only after confirmation | `scripts/kiosk.py` |
| Upload and big screen | QR login, per-visitor isolation, rate limit, progress display | [portrait_upload/](portrait_upload/README.md) |
| LAN drawing service | One GPU PC serves the other machines, and can take turns on the GPU with another service | [docs/service.md](docs/service.md) |

These documents are in Chinese.

---

## Quick start

The steps below use the local model. For the cloud backend, copy `.env.example` to `.env`, fill in the key and skip step 1; photos are then sent to Alibaba Cloud.

```powershell
# 1. Start ComfyUI (in a separate window, keep it running)
powershell -File scripts\comfy_qwen.ps1

# 2. Check that models, disk space and ComfyUI are ready
python scripts\qwen_edit.py --doctor --backend comfy

# 3. Make one drawing (it first describes the picture, then builds the edit instruction)
python scripts\qwen_edit.py C:\path\to\image.png --backend comfy

# 4. Change style / write your own instruction / fix the seed
python scripts\qwen_edit.py image.png --style pencil_sketch
python scripts\qwen_edit.py image.png -p "Keep only the cat's face and leave everything else blank"
python scripts\qwen_edit.py image.png --seed 1795579591
```

Outputs (by default in `out/<date-time>/qwen_edit/`):

| File | Description |
| --- | --- |
| `<name>.png` | Grayscale image straight from Qwen |
| `<name>_line.png` | Pure black-and-white image, binarized with `output.binarize_threshold` (used for tracing) |
| `<name>_plotter.svg` | Centerline SVG for plotting: one `path` per stroke, no background rectangle (stroke width and minimum stroke length: `output.svg_*`) |
| `<name>_vector.svg` | High-fidelity vector SVG that keeps line weights, solid eyes and white highlights; good for viewing, scaling and layout |
| `<name>.json` | The full instruction, seed, steps, models and timing used for this run |

PNG only, no SVG: add `--no-svg`.

**The subject keywords are extracted automatically.** By default a local Qwen2.5-VL 3B model looks at the input and returns structured JSON (`subject / features / pose / expression`), which is filled into the `{subject}` slot of the instruction. Each new picture gets its own description, so there is no need to hand-write a placeholder like "a cat".
Results are cached in `work/describe/<image name>.json` (0 s the second time for the same picture; the first run takes an extra ten seconds or so).
Every run prints the subject keywords, features and where they came from (also on a cache hit), so nothing is skipped silently.
To see only the extracted keywords without generating: `python scripts\qwen_edit.py image.png --keywords`.
To skip extraction add `--no-describe`; if the keywords are wrong, re-extract with `--refresh-keys`.

---

## Where the subject comes from

```
input ──Qwen2.5-VL 3B──> work/describe/<image>.json ──> {subject} ──> Qwen-Image-Edit ──> PNG / line art / SVG
```

A failed extraction never stops generation. To check the extraction on its own:

```powershell
python -m lineart.describe image.png -o work\describe\image.json
```

---

## Tuning the prompt

Edit only the `prompt:` section of `configs/qwen_edit.yaml`; nothing else needs to change.

```yaml
prompt:
  style: cute_coloring_page      # default style; change this one line to restyle a whole batch
  template: >-                   # Chinese skeleton; {subject}/{style}/{tags} are substituted
    将图1的{subject}转为可爱、清爽的卡通人物线稿，纯白背景。
    ...
  max_style_tags: 5              # at most this many English style tags appended at the end
  presets:
    cute_coloring_page:
      label: 简笔画卡通
      style_tokens: [minimal line art, white background, few lines, ...]
```

Four built-in presets: `cute_coloring_page` (default, chibi-style simple drawing), `clean_anime_lineart`, `pencil_sketch`, `ghibli_lineart`.

Lessons learned (all measured; unit = share of dark pixels):

- **Reducing detail only works if you also constrain line width.** Saying only "as few lines as possible" makes the model draw fewer but thicker lines, and ink coverage actually rises from 12% to 19%. Adding "thin lines, even width, no thick lines" brings it down to 10%.
- Words such as `striped` or `detailed` in the subject description get drawn literally; filter them out with `subject_skip_words`.
- With the same prompt, ink coverage varies between 12% and 21% across seeds, so **fix the seed first** when comparing prompts (the default is fixed at 1795579591).

---

## Converting to SVG (robot plotting)

`qwen_edit.py` calls `src/lineart/plotter.py` automatically after generating. You can also run it on its own:

```powershell
# Plotter mode: centerlines, one path per stroke, automatic stroke width
python scripts\png2svg.py image.png --plotter

# Just a vector outline (solid fills)
python scripts\png2svg.py image.png

# With a self-check: rasterize back and compare IoU against the input
python scripts\png2svg.py image.png --plotter --check
```

Generation writes both SVGs: use `_vector.svg` for viewing and layout, and `_plotter.svg` for a robot drawing along the centerlines.

`--plotter` thins the image with Zhang-Suen, walks the skeleton edges, splits strokes at junctions, and keeps shared nodes and closed loops. Stroke width is estimated per stroke, so fine hair lines do not inherit the width of thick outlines. No extra hole contours are added, which avoids stray lines across white areas. Centerlines still cannot fully represent solid regions such as thick black eyes; use `_vector.svg` when you need the original look.

---

## Project layout

```
lineart/
├─ configs/qwen_edit.yaml     # the only config: models, sampling, prompts, presets
├─ docs/qwen_edit_2511.md     # setup guide in Chinese (download / launch / nodes / troubleshooting)
├─ scripts/
│  ├─ qwen_edit.py            # generation entry point
│  ├─ png2svg.py              # PNG → SVG (fill / centerline / plotter)
│  ├─ comfy_qwen.ps1          # launch ComfyUI with 8 GB VRAM settings
│  ├─ download_qwen_edit.ps1  # download the 4 model files from ModelScope
│  └─ setup.ps1               # install dependencies + self-check
├─ src/lineart/
│  ├─ comfy.py                # ComfyUI HTTP client
│  ├─ describe.py             # Qwen2.5-VL subject extraction
│  ├─ plotter.py              # binary image → SVG (fill / centerline / plotter)
│  ├─ dashscope.py            # cloud backend
│  ├─ dexarm.py               # SVG → G-code, serial driver, drawing limits
│  ├─ kiosk.py                # photo queue and confirmation
│  ├─ service.py              # LAN drawing service
│  └─ gpu_turn.py             # share one GPU with another service
├─ portrait_upload/           # phone upload and big-screen UI
├─ tests/                     # offline tests: prompts, SVG, arm, kiosk, service
├─ attic/                     # retired SD15 / FLUX / prompting pipeline, archive only
└─ out/<date-time>/qwen_edit/ # outputs of each run
```

---

## FAQ

**The first image is very slow / out of VRAM**
19 GiB of weights plus an 8.7 GiB encoder do not fit in 8 GiB of VRAM; `--cache-none` makes them take turns. The launch arguments **must not include `--disable-dynamic-vram`** (it causes an immediate OOM). Leave the Windows page file on "automatically managed".

**The style changed after switching seeds**
The seed decides expression and composition, and ink coverage differs by 5–9 percentage points between seeds. For a consistent series, fix `sampling.seed`.

**I want fewer lines**
Try in this order: lower `max_style_tags` to 3 → remove adjectives from the subject → add "keep only the outer contour" to the template. Don't just ask for "as few lines as possible": the lines get thicker.

---

## Tests

```powershell
$env:PYTHONPATH="$PWD\src"
Get-ChildItem tests\test_*.py | ForEach-Object { python $_.FullName }
```

84 test cases; no internet, no model loading, no ComfyUI and no robot arm needed.
