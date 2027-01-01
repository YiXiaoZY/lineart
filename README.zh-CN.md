# lineart —— 图 → Qwen-Image-Edit → 简笔画 → 走笔 SVG

[English](README.md) | 简体中文

一条线路，只做一件事：**丢一张图进去，用 Qwen-Image-Edit-2511 把它重画成极简黑白线稿，再顺手转成机器人能照着画的 SVG。**

- 完整流程：手机上传 → 生成线稿 → 人工确认 → DexArm 机械臂画到纸上
- 两种出图方式：阿里百炼（默认，收费）或本地 ComfyUI
- 本地模型：`Qwen-Image-Edit-2511` FP8 + Lightning 4 步 LoRA，跑在本地 ComfyUI 上
- 提示词、风格预设、采样参数：全在 `configs/qwen_edit.yaml` 一个文件里
- 显存要求：8 GiB 可跑（`--lowvram --cache-none`，4 步约 40 秒 / 张）

> 早先的 SD15 / FLUX / Qwen2.5-VL 提词那条线已经整体挪到 `attic/`，不再维护，也不再进依赖。

---

## 从照片到纸上

```
手机扫码 ──► 上传服务 ──► 生成线稿（百炼或局域网算力主机） ──► 走笔 SVG
                                                            │ 大屏或手机上确认
                                     DexArm ◄── G-code（USB 串口）
```

| 部分 | 作用 | 说明 |
| --- | --- | --- |
| DexArm 驱动 | SVG 换算成毫米、生成 G-code、串口发送；超出允许范围就拒绝画，Ctrl+C 会先抬笔 | [docs/dexarm.md](docs/dexarm.md) |
| 自助机流程 | 监视新照片、生成线稿，确认后才画 | `scripts/kiosk.py` |
| 扫码上传和大屏 | 扫码登录、访客隔离、限流、进度显示 | [portrait_upload/](portrait_upload/README.md) |
| 局域网生图服务 | 一台算力主机给其他电脑用，可以和别的服务轮流用显卡 | [docs/service.md](docs/service.md) |

---

## 快速开始

下面用本地模型。用百炼的话看[下一节](#用阿里百炼出图花钱不占显卡)。

```powershell
# 1. 启动 ComfyUI（放在另一个窗口，保持开着）
powershell -File scripts\comfy_qwen.ps1

# 2. 检查模型/磁盘/ComfyUI 是否就绪
python scripts\qwen_edit.py --doctor --backend comfy

# 3. 出一张（会先看图抽主体关键词，再拼指令生图）
python scripts\qwen_edit.py C:\path\to\图.png --backend comfy

# 4. 换个风格 / 手写指令 / 固定种子
python scripts\qwen_edit.py 图.png --style pencil_sketch
python scripts\qwen_edit.py 图.png -p "只保留猫的脸，其余全部留白"
python scripts\qwen_edit.py 图.png --seed 1795579591
```

产物（默认落在 `out/<日期-时间>/qwen_edit/`）：

| 文件 | 说明 |
| --- | --- |
| `<名字>.png` | Qwen 直接出的灰度图 |
| `<名字>_line.png` | 按 `output.binarize_threshold` 二值化后的纯黑白图（描线用） |
| `<名字>_plotter.svg` | 走笔用中心线 SVG，每笔一个 `path`、无背景矩形（线宽/最短笔画见 `output.svg_*`） |
| `<名字>_vector.svg` | 保真矢量 SVG，保留线条粗细、实心眼睛及白色高光，适合查看、缩放和排版 |
| `<名字>.json` | 这次用的完整指令、种子、步数、模型、耗时 |

只要 PNG 不要 SVG：加 `--no-svg`。

**主体关键词是自动抽的**：默认先用本地 Qwen2.5-VL 3B 看原图，输出
`subject / features / pose / expression` 的结构化 JSON，再填进指令的 `{subject}`。
换一张图就自动换描述，不用手写「一只猫」这种占位。
缓存放在 `work/describe/<图名>.json`（同一张图第二次跑 0 秒；第一次多花十几秒）。
每次生成都会打印「主体关键词 / 特征 / 关键词来源」（缓存命中也打印），不会静默跳过。
只想看提词结果、不出图：`python scripts\qwen_edit.py 图.png --keywords`。
不想抽就加 `--no-describe`，抽错了用 `--refresh-keys` 重抽。

---

## 用阿里百炼出图（花钱，不占显卡）

```powershell
# 1. 把 .env.example 复制成 .env，填上北京地域的 Key，然后验证（不计费）
python scripts\qwen_edit.py --doctor --backend dashscope

# 2. 出一张（照片会发给阿里百炼）
python scripts\qwen_edit.py 图.png --backend dashscope

# 3. 新旧提示词对比，生成一页网页；不加 --yes 只报调用次数
python scripts\compare_api.py 照片文件夹 --yes
```

现在默认就用百炼；想换回本地模型：把 `configs/qwen_edit.yaml` 的 `backend` 改成 `comfy`，或临时加 `--backend comfy`。
百炼专用的提示词、出图尺寸和取线参数在同一文件的 `dashscope:` 节，不影响本地模型。
换模型改 `.env` 里的 `DASHSCOPE_IMAGE_MODEL`。
换了粗细不同的笔，要改 `dashscope.output` 里的 `svg_fill_pen`（笔尖宽度，像素；6 约等于 0.5 mm）。

---

## 主体怎么来的

```
原图 ──Qwen2.5-VL 3B──> work/describe/<图名>.json ──> {subject} ──> Qwen-Image-Edit ──> PNG/线稿/SVG
```

抽词失败不会中断生图。想单独看看抽得对不对：

```powershell
python -m lineart.describe 图.png -o work\describe\图.json
```

---

## 提示词怎么调

只改 `configs/qwen_edit.yaml` 的 `prompt:` 节，别处不用动。

```yaml
prompt:
  style: cute_coloring_page      # 默认风格，改这一行就换整批画风
  template: >-                   # 中文骨架，{subject}/{style}/{tags} 会被替换
    将图1的{subject}转为可爱、清爽的卡通人物线稿，纯白背景。
    ...
  max_style_tags: 5              # 末尾最多拼几个英文风格 tag
  presets:
    cute_coloring_page:
      label: 简笔画卡通
      style_tokens: [minimal line art, white background, few lines, ...]
```

内置四个预设：`cute_coloring_page`（默认，Q 版简笔画）、`clean_anime_lineart`、`pencil_sketch`、`ghibli_lineart`。

经验（都是实测出来的，单位=暗像素占比）：

- **减细节必须同时约束线宽**。只说「线条越少越好」，模型会把线画少但画粗，墨量反而从 12% 涨到 19%；补上「线要细、粗细均匀，不要粗线」才降到 10%。
- 主体描述里的 `striped`、`detailed` 这类词会被模型照字面画出来，用 `subject_skip_words` 滤掉。
- 同一个种子墨量能在 12%~21% 之间波动，比较提示词时**先固定种子**（默认已固定成 1795579591）。

---

## 转 SVG（机器人走笔）

`qwen_edit.py` 出图后会自动调用 `src/lineart/plotter.py`，也可以单独用：

```powershell
# 走笔模式：中心线、每笔一个 path、线宽自动估计
python scripts\png2svg.py 图.png --plotter

# 只是要个矢量轮廓（实心填充）
python scripts\png2svg.py 图.png

# 带自检：栅格化回来跟原图比 IoU
python scripts\png2svg.py 图.png --plotter --check
```

生成流程同时输出两种 SVG：查看和排版用 `_vector.svg`；机器人沿中心线画用 `_plotter.svg`。

`--plotter` 用 Zhang-Suen 细化后按骨架边遍历，在交叉点分笔，保留共享节点和闭环。自动线宽按分笔分别估算，避免细发丝继承粗轮廓线宽；不再额外补洞轮廓，防止跨白区的杂线。中心线仍无法完整表达粗黑眼睛等实心区域，需要保留原图外观时请用 `_vector.svg`。

---

## 目录结构

```
lineart/
├─ configs/qwen_edit.yaml     # 唯一的配置：模型、采样、提示词、预设
├─ docs/qwen_edit_2511.md     # 部署教程（下载/启动/节点/报错排查）
├─ scripts/
│  ├─ qwen_edit.py            # 生成入口
│  ├─ png2svg.py              # PNG → SVG（填充/中心线/走笔）
│  ├─ comfy_qwen.ps1          # 按 8G 显存参数启动 ComfyUI
│  ├─ download_qwen_edit.ps1  # 走魔搭下载 4 个模型文件
│  └─ setup.ps1               # 装依赖 + 自检
├─ src/lineart/
│  ├─ comfy.py                # ComfyUI HTTP 客户端
│  ├─ plotter.py              # 二值图 → SVG（填充/中心线/走笔）
│  ├─ dashscope.py            # 百炼出图
│  ├─ dexarm.py               # SVG → G-code、串口驱动、范围检查
│  ├─ kiosk.py                # 照片队列和确认
│  ├─ service.py              # 局域网生图服务
│  └─ gpu_turn.py             # 和别的服务轮流用显卡
├─ tests/                     # 离线测试：提示词、SVG、机械臂、自助机、服务
├─ portrait_upload/           # 扫码上传和现场大屏（见里面的 README.md）
├─ attic/                     # 已下线的 SD15/FLUX/提词线路，仅存档
└─ out/<日期-时间>/qwen_edit/ # 每次运行的产物
```

---

## 常见问题

**首次出图很慢 / 爆显存**
19 GiB 权重 + 8.7 GiB 编码器塞不进 8 GiB 显存，靠 `--cache-none` 让它们轮流驻留。启动参数里**不能有 `--disable-dynamic-vram`**（会直接 OOM）。页面文件保持「自动管理」即可。

**换种子后风格变了**
种子决定表情和构图，不同种子墨量差 5~9 个百分点。要稳定的系列图就固定 `sampling.seed`。

**想要更少的线**
按顺序试：`max_style_tags` 降到 3 → 删掉主体里的形容词 → 模板里再加一句「只保留外轮廓」。别只改「线条越少越好」，会变粗。

---

## 测试

```powershell
$env:PYTHONPATH="$PWD\src"
Get-ChildItem tests\test_*.py | ForEach-Object { python $_.FullName }
```

84 个用例，不联网、不加载模型，不需要 ComfyUI 和机械臂。
