# lineart：图片 → 特征 → 提示词 → 线稿

给一张图（人或猫都行），自动提取「画的是什么、什么姿势、穿什么」这些特征，拼成提示词，
再生成一张只保留线稿的黑白图。

## 默认流程

`run` 使用 FLUX.2 Klein 4B 直接编辑原图，保留主体的动作和构图，生成白底简笔画。
每次运行在 `out/<运行时间>/images/` 同时输出 PNG 和 `*_plotter.svg`，质检结果写入 `report.csv`。

```powershell
.\scripts\lineart.ps1 run --input "C:\path\to\photo.jpg" --rebuild-prompt
```

编辑指令在 `configs/lineart.yaml` 的 `generate.profiles.flux_klein.edit_prompt`。
`--rebuild-prompt` 强制重新出图，`--seed` 可以覆盖默认种子 42。
默认用 0.52 百万像素、4 步采样，已在 8 GB 显存的笔记本上验证。

按 [ComfyUI 官方说明](https://docs.comfy.org/tutorials/flux/flux-2-klein) 安装模型。

- `models/diffusion_models/flux-2-klein-4b-fp8.safetensors`
- `models/text_encoders/qwen_3_4b.safetensors`
- `models/vae/flux2-vae.safetensors`

下文的提词与 ControlNet 参数适用于手动选择的 SD1.5 或 SDXL 配置。

## 为什么不是「一句话就生成」

只给提示词，形状一定跑：模型只会画「一只坐着的猫」，不会画「你这只猫坐成这个角度」。
所以链路被拆成两半，各管一件事：

| 通道 | 管什么 | 手段 |
| --- | --- | --- |
| 提示词 | 内容 + 风格 | `lineart, monochrome, white background` + 主体/姿势/服装描述 |
| 控制图 | 结构 | 原图抽出来的线稿，用 ControlNet 硬约束 |

两个通道都对，图才对。这也是为什么本仓库不做「图生图」——`denoise` 调低会把颜色和阴影一起带进来，
线稿是要求「画面里只有线」的任务，参考图只能当结构用，不能当像素用。

## 快速开始

```powershell
# 0) 装依赖（只动 pip，不碰 torch；torch 必须是 cu128 版）
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1

# 1) 下 VLM 权重（3B，8G 卡够用；也可以跳过，首次运行自动下）
python scripts\download_vlm.py

# 2) 启动 ComfyUI（另一个窗口）
cd <你的ComfyUI目录>
python main.py --listen 127.0.0.1 --port 8188

# 3) 把模型文件名写进配置（见下一节）
notepad configs\lineart.yaml

# 4) 一把梭
.\scripts\lineart.ps1 run --input D:\pics\cats
```

产物在 `out/<日期-时间>/images/<名字>.png`，质检报告在 `out/<日期-时间>/report.csv`，每步中间结果在 `work/<名字>/`。
每次 `run` 都会新开一个带启动时间的目录（如 `out/20261124-143134/`），历史批次互不覆盖；
想给一次运行起名字/续跑就加 `--run-name <名字>`，单独跑 `postprocess` / `eval` 默认接着最近一次运行。

也可以分阶段跑（8G 显存推荐，跑完提词就把 VLM 卸掉）：

```powershell
.\scripts\lineart.ps1 run --input D:\pics --skip-extract     # 只跑后面的
.\scripts\lineart.ps1 extract  --unload-after                # 只提词，跑完释放显存
.\scripts\lineart.ps1 control                                # 只做控制图
.\scripts\lineart.ps1 generate --dry-run                     # 只构建工作流并校验，不提交
.\scripts\lineart.ps1 postprocess
.\scripts\lineart.ps1 eval --semantic
.\scripts\lineart.ps1 doctor                                 # 环境自检
```

## 转成 SVG（矢量）

成品是二值位图，想要能无限放大的矢量图用这个脚本（纯 cv2，不用装 potrace）：

```powershell
python scripts\png2svg.py out\20261124-152720\images\cat3.png            # 填充版 cat3.svg
python scripts\png2svg.py 输入.png 输出.svg --simplify 0.8 --smooth 0.6  # 调简化/圆滑
python scripts\png2svg.py 输入.png --check                               # 栅格化回来算 IoU 自检

# 中心线版：先细化成 1 像素骨架再描边，线条居中、可随便改线宽和颜色
python scripts\png2svg.py out\20261124-152720\images\cat3.png --centerline --check

# 绘画机器人走笔版：每笔一个 path，没有背景矩形
python scripts\png2svg.py 输入.png --plotter
```

三种模式的区别：

| 模式 | 命令 | 输出 | 适合 |
| --- | --- | --- | --- |
| 填充（默认） | `png2svg.py x.png` | 闭合轮廓 + `fill-rule="evenodd"`，黑底白孔 | 印刷、需要跟位图完全一致 |
| 中心线 | `--centerline` | 单条 `stroke` 路径，`fill="none"`，线宽自动估计 | 手绘简笔画、再编辑（改粗细/换色/上色） |
| 走笔 | `--plotter` | 中心线按笔画分成独立 `path`，无背景形状 | 按路径走笔的绘画机器人 |

参数：`--simplify` 越大点越少、拐角越硬；`--smooth` 是 Catmull-Rom 圆滑强度（0 = 纯折线）；
`--stroke` 让填充版输出成描边；`--centerline` 时可加 `--stroke-width 3` 固定线宽、
`--min-length 6` 过滤细化毛刺。注意中心线是**恒定线宽**表示：原图里超过约 6px 的实心黑块
（比如眼睛）自动细化时可能出现空洞和分叉。绘画机器人用单笔宽绘制时，可以将这些细节重描成清楚的线条。

## 另一条线：Qwen-Image-Edit-2511（FP8）

想要「一句话改图」（换风格 / 换背景 / 加物件 / 上色），用这条独立管线，和上面的 SD 线互不干扰
（不进 `work/`、不用 controlnet、不读 routing）：

```powershell
.\scripts\download_qwen_edit.ps1                # 从魔搭下 29 GiB 权重（实测 27 MB/s，约 20 分钟，可续传）
.\scripts\comfy_qwen.ps1                        # 专用参数启动 ComfyUI（8G 显存也能跑）
python scripts\qwen_edit.py --doctor            # 查 4 个模型文件是否就位
python scripts\qwen_edit.py 输入.png -p "改成水彩风格"
```

产物在 `out/<日期-时间>/qwen_edit/xxx.png`，同目录 `.json` 记录指令和种子。
下载 29 GiB 权重、页面文件、界面里搭工作流的完整步骤见 **[docs/qwen_edit_2511.md](docs/qwen_edit_2511.md)**。

## 目录结构

```
lineart/
├─ configs/
│  ├─ lineart.yaml             # SD 线：唯一需要改的文件
│  └─ qwen_edit.yaml           # Qwen-Image-Edit 线的配置
├─ docs/qwen_edit_2511.md      # Qwen-Image-Edit 部署到使用的完整教程
├─ src/lineart/
│  ├─ config.py                # YAML + 默认值 + ${ENV} 展开
│  ├─ extract.py               # 阶段1：本地 transformers / OpenAI 兼容端点
│  ├─ prompt.py                # 阶段1.5：特征 → 正负提示词（去色、字段取舍）
│  ├─ control.py               # 阶段2：opencv(xdog) / anime2sketch / 交给 ComfyUI
│  ├─ workflows.py             # 阶段3：用代码构建 ComfyUI API 图 + 离线校验
│  ├─ comfy.py                 # 阶段3：上传/提交/轮询/下载
│  ├─ postprocess.py           # 阶段4：二值化/去噪/线宽/放大
│  └─ evaluate.py              # 阶段5：线条纯度、结构 F1、空白率
├─ scripts/
│  ├─ setup.ps1                # 装依赖
│  ├─ lineart.ps1              # 命令行包装（自动设 PYTHONPATH）
│  ├─ png2svg.py               # 成品 PNG -> SVG 矢量图
│  ├─ qwen_edit.py             # 另一条线：Qwen-Image-Edit 一句话改图
│  ├─ comfy_qwen.ps1           # 跑大模型时专用的 ComfyUI 启动器（lowvram/cache-none）
│  └─ download_vlm.py          # 预下 Qwen2.5-VL
├─ tests/test_offline.py       # 21 个离线单测，不需要 GPU/模型/ComfyUI
├─ work/<job>/                 # src.png attributes.json prompt.json control.png raw.png workflow.json
└─ out/<日期-时间>/            # 一次运行一个目录：images/ 成品 + report.csv（run.json 记录输入与任务）
```

每个任务一个目录、每步单独落盘，好处是任何一步改参数都能只重跑那一步，不用重头来。

## 模型放哪

**提词模型（已就位）**：`models/Qwen2.5-VL-3B-Instruct/`（7GB，配置里写的是这个相对路径，
跟着仓库搬即可；填 HF 仓库名也能用，会自动下载到 HF 缓存）。

**出图模型**：放 ComfyUI 的 `models/` 下按类型放，文件名要和 `configs/lineart.yaml` 里一致。

| 文件 | 放到 | 从哪来 |
| --- | --- | --- |
| `dreamshaper_8.safetensors` | `models/checkpoints/` | huggingface.co/Lykon/DreamShaper |
| `control_v11p_sd15_lineart_fp16.safetensors` | `models/controlnet/` | huggingface.co/lllyasviel/ControlNet-v1-1 |
| `sd_xl_base_1.0.safetensors`（服务器用） | `models/checkpoints/` | huggingface.co/stabilityai/stable-diffusion-xl-base-1.0 |
| `controlnet-union-sdxl-1.0-promax.safetensors` | `models/controlnet/` | huggingface.co/xinsir/controlnet-union-sdxl-1.0 |

> 想要宫崎骏那种味，SD1.5 这一档建议换动漫底模（AnythingV5 / Counterfeit / MeinaMix 之类），
> 比写一堆 `ghibli` 关键词有效得多；把 `generate.profiles.sd15.base_model` 指过去即可。

自定义节点（`control.backend: none` 时才会用到预处理器）：

```powershell
cd ComfyUI\custom_nodes
git clone https://github.com/Fannovel16/comfyui_controlnet_aux
```

## 五个阶段

### 阶段 1：提特征（`extract.py`）

Qwen2.5-VL 读图，返回**严格 JSON**（不是自由 caption）：

```json
{
  "subject_type": "cat", "count": 1,
  "subject": "fluffy tabby cat, big round eyes, striped fur, alert expression",
  "framing": "close-up",
  "pose": "sitting, head tilted",
  "expression": "alert",
  "clothing": "", "accessories": "",
  "scene": "bedroom, wooden headboard, white sheets",
  "lighting": "",
  "notes": ""
}
```

输出是**关键词标签**（小写、逗号分隔），不是句子：SD 的 CLIP 吃标签比吃句子准，
而且句子里的虚词会白占 77 token 的预算。

关键取舍：**先结构化，再拼提示词**。直接拿 caption 当 prompt，里面全是「温暖的阳光」「浅景深」，
画成线稿后只会变成一堆杂线。

```yaml
extract:
  backend: transformers          # 或 openai（连 vLLM/LMDeploy，迁服务器用这个）
  model_id: models/Qwen2.5-VL-3B-Instruct   # 本地目录；填 HF 仓库名也行
  dtype: float16
  max_pixels: 921600             # 太大反而认不清，也慢
```

实测（RTX 5060 8G + 15G 内存）：3B fp16 加载约 7 秒，单图推理约 35 秒，权重会溢出到内存但能正常跑。

想人工改词：直接编辑 `work/<job>/prompt.json` 里的 `positive`，`generate` 阶段优先用它，
不会覆盖你的编辑（想重新生成就加 `--force` 或删掉该文件）。

### 阶段 1.5：拼提示词（`prompt.py`）

- `carry_over` 里的字段继承原图（subject / framing / pose / expression / clothing）
- `resample` 里的字段丢掉（scene / lighting —— 线稿不需要还原背景细节）
- `strip_colors: true` 自动剔除颜色词（`grey tabby → tabby`），否则模型会给你刷灰阶

#### 换画风只改一行：`style_preset`

```yaml
prompt:
  style_preset: ghibli_lineart    # 可选：ghibli_lineart / clean_anime_lineart / pencil_sketch / 空=用顶层兜底
  presets:
    ghibli_lineart:
      style_tokens: [studio ghibli style, cartoon lineart, clean bold outlines, monochrome, ...]
```

`presets.<名字>` 里的键会覆盖 `prompt` 顶层的 `style_tokens / quality_tokens / negative_tokens /
extra_positive / extra_negative`。想加自己的风格：在 `presets` 下新建一段，改 `style_preset` 指过去。
每个任务的成品带 `style_preset` 字段记录（写在 `work/<job>/prompt.json`），方便回溯是哪套风格出的。

`framing` 字段（full body / upper body / close-up / headshot / wide shot）由 VLM 判定，
写进提示词后能稳住构图，避免同一批图里有的半身有的全身。

### 阶段 2：结构控制图（`control.py`）

三种后端，按质量/成本排序：

| backend | 依赖 | 适用 |
| --- | --- | --- |
| `anime2sketch`（默认） | 另装仓库 + `netG.pth` | 动漫/插画，线最干净 |
| `opencv` | 无 | 兜底，XDoG 出线，真人照片略碎 |
| `none` | comfyui_controlnet_aux | 交给 ComfyUI 的 `LineArtPreprocessor` |

```yaml
control:
  backend: anime2sketch
  opencv:              # backend=opencv 时才用
    mode: xdog        # xdog | adaptive | pencil
    denoise: 1        # 中值滤波，去纹理噪点
    min_area: 12      # 小于这个面积的孤立点抹掉
    line_width: 0     # 正数加粗
```

用 Anime2Sketch 就 clone 它的仓库，权重放 `weights/netG.pth`，然后：

```yaml
control:
  backend: anime2sketch
  anime2sketch:
    repo: ~/Anime2Sketch-master
    python: python
    variant: default        # default=netG.pth, improved=improved.bin
    load_size: 1024
    gpu: "0"
```

> 坑：`test.py` 的 `--model` 是**变体名**不是权重路径，权重是相对仓库的 `weights/netG.pth`，
> 所以必须 `cwd=repo` 跑（代码里已处理）。另外 Anime2Sketch 输出的线很淡
> （实测 median=254、最暗 87、只有 0.03% 像素 <128），直接喂 ControlNet 等于没结构，
> 代码里会先做一次百分位拉伸把线拉黑。

### 阶段 3：生成（`workflows.py` + `comfy.py`）

工作流用代码建（节点 id/连线/参数在一处），不是打补丁改别人的 JSON。
默认 graph：

```
CheckpointLoaderSimple → [LoraLoader] → CLIPTextEncode(+/−)
LoadImage(控制图) → ControlNetLoader → [SetUnionControlNetType] → ControlNetApplyAdvanced
EmptyLatentImage → KSampler → VAEDecode → SaveImage
```

关键参数（`configs/lineart.yaml` 的 `generate.profiles`）：

| 参数 | 推荐 | 作用 |
| --- | --- | --- |
| `controlnet_strength` | 0.70–0.85 | 太低形状跑掉，太高线条发死 |
| `steps` | 30 | 25 以下线条容易断续 |
| `cfg` | 5.0 | 高于 7 线条变硬、出现噪线 |
| `sampler` / `scheduler` | `dpmpp_2m_sde` / `karras` | 线稿类最稳 |
| `denoise` | 1.0 | 文生图模式，不要降 |
| `controlnet_end` | 1.0 | 想让模型后期自由一点可降到 0.8 |

国内下不动权重就先 `$env:HF_ENDPOINT="https://hf-mirror.com"`。

### 阶段 4：后处理（`postprocess.py`）

顺序固定：**二值化 → 去噪 → 线宽 → 放大**。反过来做会把插值出来的灰边又放大一遍。

```yaml
postprocess:
  binarize: otsu      # otsu 自适应 / fixed 用 threshold
  despeckle: 3
  line_width: 0       # 想要粗线 +1，细线 -1
  close_gaps: 0       # 断线多就设 2~3
  upscale: 1          # 2 = 最近邻 2x + 锐化（别用双三次，会糊）
```

### 阶段 5：质检（`evaluate.py`）

`out/<日期-时间>/report.csv` 每行一张图：

- `line_purity` 线条纯度（非纯黑/纯白像素占比），越接近 0 越好
- `recall` / `precision` / `f1` 成品与控制图的结构重合度 —— 掉结构看 `recall`，自己乱加线看 `precision`
- `white_ratio` 空白率，太低说明糊成黑块，太高说明几乎没画

批跑时只看 `ok=false`+`reasons` 那几行，人工只复审失败样本。

## 8G 显存怎么调

这台机器是 RTX 5060 Laptop 8G（sm_120，必须 cu128 轮子）。

- **手动使用旧流程时，可设为 `profile: sd15`**。SDXL 底盘 fp16 6.6G + union ControlNet 2.5G 一起上必然溢出，
  一旦开始甩显存，单张要 20 分钟以上。
- **阶段 1 和阶段 3 别同时开**：提词跑完就 `--unload-after`，或者用上面的分阶段命令。
- 3B VLM 用 `device_map: auto` 会自己往内存溢；显存紧就显式限制：

```yaml
extract:
  max_memory:
    "0": 6GiB
    cpu: 32GiB
```

- 出图分辨率越小越快，512 起步调通再上 768。SD1.5 桶见 `imaging.SD15_BUCKETS`。

## 迁到算力服务器

只改配置，不动代码：

```yaml
extract:
  backend: openai                          # 用 vLLM 起 Qwen2.5-VL，或直连 7B
  openai:
    base_url: http://127.0.0.1:8000/v1
    model: Qwen/Qwen2.5-VL-7B-Instruct
generate:
  profile: sdxl                            # 显存够了换 SDXL + union
  comfy:
    base_url: http://<服务器>:8188
```

`work/` 里的中间产物可以整个拷过去接着跑（各阶段幂等，有产物就跳过）。

## 调不好对照表

| 现象 | 先改什么 |
| --- | --- |
| 形状完全不像原图 | `controlnet_strength` 调到 0.85；确认控制图和原图对齐（`control.resolution` 与生成桶一致） |
| 线条发死、像描图 | 降到 0.70；`controlnet_end: 0.85` |
| 画面出现灰色阴影/色块 | 提示词里加 `no shading`、`flat coloring`；确认 `prompt.strip_colors: true` |
| 线断断续续 | `steps` 加到 35；`postprocess.close_gaps: 2` |
| 背景全是碎线 | `control.opencv.min_area` 加大到 30；或换 `anime2sketch` |
| 画面太脏、噪点多 | 负词加 `noise, texture, sketchy, hatching`；`controlnet_strength` 降 0.05 |
| ComfyUI 报 missing node type | 装 `comfyui_controlnet_aux`（见上）；或检查 yaml 里的模型文件名是否与 `models/` 下完全一致 |
| 提交后 `node_errors` | `python -m lineart generate --dry-run` 先离线校验一遍连线 |

## 想更进一步

- **一步到位**：FLUX.1-Kontext-dev + 线稿 LoRA（`refcontrollineart` 触发词）能跳过控制图，但 12G 起。
- **纯文本提特征**：只要 `/prompt` 不用出图时，`control.backend: none` + 现成的 tagger 也行。
- **接 Web UI**：`workflows.build_workflow` 返回的就是 POST `/prompt` 的 payload，直接塞给任何前端。

## 测试

```powershell
python tests\test_offline.py
```

21 个用例覆盖：提示词拼装/去色/JSON 容错、尺寸桶不拉伸、工作流连线与 union 节点分支、
二值化与指标、配置合并与 `${ENV}` 展开。不需要 GPU、不需要模型、不需要 ComfyUI。

想跑通「除提词和出图之外」的整条链路（不需要显卡）：

```powershell
python scripts\make_smoke_image.py smoke_in          # 造一张带纹理的假照片
.\scripts\lineart.ps1 run --input smoke_in --skip-extract --skip-generate
```

会生成 `work/smoke_in.../control.png`，可以先肉眼确认控制图质量，再上真模型。
