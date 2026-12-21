# Qwen-Image-Edit-2511（FP8）完整部署教程

> 新机器从零部署请先看 [项目 README](../README.md)：下载 → 启动 ComfyUI → 出图 → 转走笔 SVG。
> 下文是先前整理的专项参考，包含原机器固定路径。内存能否容纳模型、下载速度、生成耗时等历史估计不视为已验证结论；
> 尤其不能保证 8 GB 显存 + 16 GB 内存能稳定运行，也不能保证动态显存开关与 OOM 存在必然关系。
> 安装、硬件建议和命令路径以主 README 为准；使用 Conda 时给 comfy_qwen.ps1 显式传入 -Python。

给一张图 + 一句话（中英文都行）→ 出一张改过的图。这条线和 `lineart` 的 SD15/SDXL 线**互不干扰**：
不进 `work/`、不读 `route_config`、不用 controlnet，只走 ComfyUI 的 HTTP 接口。

> 本机实测环境：RTX 5060 Laptop 8 GB / 内存 15.3 GB / C 盘剩余 417 GB / ComfyUI 0.46.0。

---

## 0. 先看清代价（这一步别跳过）

| 东西 | 大小 |
| --- | --- |
| 主模型 `qwen_image_edit_2511_fp8mixed` | **19.1 GiB** |
| 文本+视觉编码器 `qwen_2.5_vl_7b_fp8_scaled` | **8.7 GiB** |
| VAE `qwen_image_vae` | 0.25 GiB |
| 4 步加速 LoRA（强烈建议） | 0.85 GiB |
| **合计下载** | **约 29 GiB** |

显存 8 GiB + 内存 15.3 GiB ≈ 23.3 GiB，主模型 19.1 GiB **装得下但很挤**：

- 编码器（8.7 GiB）和主模型（19.1 GiB）不能同时驻留 → 必须让 ComfyUI 编码完就卸载（启动加 `--cache-none`）。
- 剩下的 19.1 GiB 里约 7 GiB 进显存、12 GiB 进内存，还要留 2~3 GiB 给 Windows 和激活值 → **一定要有足够大的页面文件**（第 3 步）。
- 不加 4 步 LoRA 要跑 20 步，每步都要把权重从内存搬进显存，慢到没法用；**加闪电 LoRA 跑 4 步**是 8 GB 卡上唯一现实的用法。

预期速度（1MP、4 步、无其它程序）：**单张 1~4 分钟**。第一次还要多等 10~30 秒读盘。
如果你只是想快速试效果、不能接受这个速度，直接跳到最后「备选方案：GGUF Q4」。

> **本机实测（2026-11-25，RTX 5060 Laptop 8 GB + 15.3 GB 内存）**
> 下载 28.89 GiB：**14.9 分钟**（魔搭，均速约 33 MB/s）。
> 首张出图：**40.9 秒**（4 步、1184×888、含 19 GiB 权重从磁盘加载），
> 输出非白像素 11.7%、纯 256 级灰度（不是二值图），`--doctor` 全 OK。
> 也就是说这条线**完全可用**，比预估乐观得多。

---

## 1. 确认 ComfyUI 版本够新

Qwen-Image-Edit 需要 ComfyUI ≥ 0.3.60，本机 0.46.0 已经带齐节点（`TextEncodeQwenImageEditPlus` 等）。先自检：

```powershell
cd path\to\lineart
& "$env:USERPROFILE\.conda\envs\anime2sketch\python.exe" scripts\qwen_edit.py --doctor
```

现在会显示 4 个模型全部「缺失」，这是正常的，下一步下载。

---

## 2. 下载模型（约 29 GiB）

选哪个源（2026-11-25 在本机实测，同一个文件各取 48 MB）：

| 源 | 单连接速度 | 下 28.9 GiB 约 |
| --- | --- | --- |
| **魔搭 ModelScope**（推荐） | **27 MB/s** | **约 20 分钟** |
| hf-mirror.com | 2.2 MB/s | 约 4 小时 |
| huggingface.co | 2.3 MB/s | 约 4 小时 |

（hf-mirror 开 4 个连接并行总吞吐也只有 3.9 MB/s，多线程救不了。）

一条命令搞定，脚本自带断点续传 + 大小校验 + 直接放进 ComfyUI：

```powershell
.\scripts\download_qwen_edit.ps1              # 下 4 个文件到 ComfyUI\models\ 对应目录
.\scripts\download_qwen_edit.ps1 -CheckOnly   # 只看还差多少，不下载
```

手动下也行，就是这 4 个地址（`-C -` 续传，`-o` 指到目标目录）：

| 文件 | 大小 | 放到 |
| --- | --- | --- |
| `https://modelscope.cn/models/Comfy-Org/Qwen-Image-Edit_ComfyUI/resolve/master/split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors` | 19.12 GiB | `models\diffusion_models\` |
| `https://modelscope.cn/models/Comfy-Org/Qwen-Image_ComfyUI/resolve/master/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors` | 8.74 GiB | `models\text_encoders\` |
| `https://modelscope.cn/models/Comfy-Org/Qwen-Image_ComfyUI/resolve/master/split_files/vae/qwen_image_vae.safetensors` | 242 MiB | `models\vae\` |
| `https://modelscope.cn/models/lightx2v/Qwen-Image-Edit-2511-Lightning/resolve/master/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors` | 810 MiB | `models\loras\` |

```powershell
$c = "$env:USERPROFILE\Documents\ComfyUI"
curl.exe -L -C - -o "$c\models\vae\qwen_image_vae.safetensors" "https://modelscope.cn/models/Comfy-Org/Qwen-Image_ComfyUI/resolve/master/split_files/vae/qwen_image_vae.safetensors"
```

断网/取消都能重跑同一条命令接着下。下完再跑一次 `--doctor`，
四个文件都应该是 `OK`，合计约 28.9 GiB：

```powershell
& "$env:USERPROFILE\.conda\envs\anime2sketch\python.exe" scripts\qwen_edit.py --doctor
```

> 想换 int8 版本更快一点？把 `qwen_image_edit_2511_fp8mixed` 换成
> `qwen_image_edit_2511_int8_convrot.safetensors`（同一个魔搭仓库同目录，19.09 GiB），
> 再把 `configs/qwen_edit.yaml` 里的 `models.unet` 改掉即可。
>
> 内网只放行 HuggingFace 的话，`hf download` + `$env:HF_ENDPOINT="https://hf-mirror.com"` 的老办法仍然有效，只是要等 4 小时。

---

## 3. 页面文件（8 GB 卡的关键）

19.1 GiB 权重超出「显存 + 内存」的部分要靠页面文件顶住。先看是哪种模式：

```powershell
Get-CimInstance Win32_ComputerSystem | Select-Object AutomaticManagedPagefile
Get-CimInstance Win32_PageFileUsage | Select-Object AllocatedBaseSize, PeakUsage
```

- `AutomaticManagedPagefile = True`（**本机就是这种**，现在 19.9 GB、峰值只用过 7.2 GB）
  → 一般不用动，缺多少 Windows 会自己扩；C 盘还剩 400+ GB，空间足够。
- `False`（固定大小，常见于手动「优化」过的机器）→ 建议改成初始 `32768` MB / 最大 `65536` MB 并重启。

想要确定性（避免采样中途临时扩页面文件，让那一两步特别慢）就手动固定成 32–64 GB：
`Win + R` → `sysdm.cpl` → 高级 → 性能「设置」→ 高级 → 虚拟内存「更改」→ 取消自动管理 →
C 盘 → 自定义大小 → 初始 `32768`、最大 `65536` → 设置 → 重启。**改这一步需要管理员权限。**

---

## 4. 启动 ComfyUI（这条线专用参数）

原来的启动参数里 `--disable-dynamic-vram` 会把「按需分块搬权重」关掉，跑 19 GB 模型必 OOM，
所以这条线用单独的命令（`scripts\comfy_qwen.ps1` 已经写好，直接跑）：

```powershell
cd path\to\lineart
.\scripts\comfy_qwen.ps1
```

它等价于：

```powershell
cd $env:USERPROFILE\Documents\ComfyUI
.\venv\Scripts\python.exe main.py --listen 127.0.0.1 --port 8188 `
    --lowvram --cache-none --reserve-vram 0.5 --preview-method none
```

参数含义：

| 参数 | 作用 |
| --- | --- |
| `--lowvram` | 只把当前要算的块放显存，其余留内存（8 GB 必开） |
| `--cache-none` | 用完立刻卸载，编码器和主模型才能轮流进内存 |
| `--reserve-vram 0.5` | 给 Windows/桌面留 0.5 GB，避免驱动被踢 |
| `--preview-method none` | 关掉采样预览，省一点显存 |

显存还是炸就换 `--novram`（更慢但更省）。启动后浏览器开 http://127.0.0.1:8188。

---

## 5. 第一次用：在界面里搭一遍工作流（推荐，看得见）

**省事路子**：右上「工作流」→「浏览模板」→ 搜 `qwen image edit 2511` → 加载官方模板 →
把模型下拉框换成你刚下的文件名 → 队列。先看效果再谈命令行。

**手搭路子**（13 个节点，照下表连线；节点搜索框里输入名字即可）：

| # | 节点 | 关键参数 |
| --- | --- | --- |
| 1 | Load Diffusion Model | `qwen_image_edit_2511_fp8mixed.safetensors`，weight_dtype = default |
| 2 | Load CLIP | `qwen_2.5_vl_7b_fp8_scaled.safetensors`，type = **qwen_image** |
| 3 | Load VAE | `qwen_image_vae.safetensors` |
| 4 | Load Image | 你的输入图 |
| 5 | Image Scale to Total Pixels | megapixels = **1.0**，lanczos，resolution_steps = 8 |
| 6 | LoraLoaderModelOnly | 4 步 LoRA，strength = 1.0 |
| 7 | ModelSamplingAuraFlow | shift = **3.1** |
| 8 | Text Encode Qwen Image Edit Plus | prompt 填指令；接 clip / vae / image1 |
| 9 | Conditioning Zero Out | 接 8 的 conditioning，当负向 |
| 10 | VAE Encode | pixels 接 5，vae 接 3 |
| 11 | KSampler | steps **4**、cfg **1.0**、euler、simple、denoise 1.0 |
| 12 | VAE Decode | samples 接 11 |
| 13 | Save Image | images 接 12 |

连线：

```
1 → 6 → 7 → 11.model
2 → 8.clip        3 → 8.vae、3 → 10.vae、3 → 12.vae
4 → 5 → 8.image1
5 → 10.pixels
8 → 11.positive   9 → 11.negative   10 → 11.latent_image
11 → 12 → 13
```

指令怎么写（2511 中英文都行，越具体越好）：

- 「把背景换成纯白，只保留猫，线条改成简洁卡通简笔画」
- 「把这张照片改成水彩风格，保留姿势」
- 「给猫戴一顶红色毛线帽」
- 多图：「把图1的猫放到图2的沙发上」（image1 + image2）

---

## 6. 命令行用（一条命令出图，结果自动进 out/）

提示词只有一处：`configs/qwen_edit.yaml` 的 `prompt:` 节。不加 `-p` 就按里面的模板 + 风格预设拼。

```powershell
cd path\to\lineart
$py = "$env:USERPROFILE\.conda\envs\anime2sketch\python.exe"

# 空跑：只校验节点/参数，不排队
& $py scripts\qwen_edit.py 猫.png --dry-run

# 出图：默认风格 + 自动二值化 + 自动出走笔 SVG
& $py scripts\qwen_edit.py 猫.png

# 只要 PNG，不要 SVG
& $py scripts\qwen_edit.py 猫.png --no-svg

# 换风格预设（全部在 configs/qwen_edit.yaml 的 presets 里）
& $py scripts\qwen_edit.py 猫.png --style pencil_sketch

# 手写指令时，配置那套就不管了
& $py scripts\qwen_edit.py 猫.png -p "改成水彩风格"

# 参考图最多再加 2 张
& $py scripts\qwen_edit.py 猫.png -p "把图1的猫放到图2的沙发上" --ref 沙发.png
```

拼出来的指令长这样（日志会原样打印，方便判断）：

```text
将图1的一只灰色虎斑猫（gray tabby cat），条纹毛、黄色眼睛、卷曲的尾巴、白色胸毛，
侧身坐着，好奇地看向一边转为可爱、清爽的卡通人物线稿，纯白背景。……画面要求：
minimal line art, unfilled outlines, white hair interior, plain unpatterned clothing, expressive curved eyelids。
```

开头那一段「一只灰色虎斑猫（gray tabby cat），条纹毛……」不是手写的，是**先看图抽出来的**（下一小节）。

### 6.1 先看图抽关键词，再拼指令

统一模板的毛病是：模型不知道图里是猫还是人，`{subject}` 只能填「主体」，泛化性差。
现在默认会先用本地 Qwen2.5-VL 3B 看一遍原图，输出结构化 JSON：

```json
{
  "subject": "一只灰色虎斑猫",
  "subject_type": "cat",
  "subject_en": "gray tabby cat",
  "features": ["条纹毛", "黄色眼睛", "卷曲的尾巴", "白色胸毛"],
  "pose": "侧身坐着",
  "expression": "好奇地看向一边"
}
```

再拼成「一只灰色虎斑猫（gray tabby cat），条纹毛、黄色眼睛……」填进 `{subject}`。
换一张图就自动换描述，不用手改提示词。

- 结果缓存在 `work/describe/<图名>.json`，同一张图第二次跑直接读缓存，不重复加载模型。
- 第一次会多花 10~60 秒（3B 权重 7 GB，部分层 offload 到 CPU）；之后命中缓存是 0 秒。
- 每次生成都会打印三行提词结果，缓存命中也打印（带「缓存」字样），不会静默：

  ```text
  [qwen] 主体关键词 一只灰色虎斑猫（gray tabby cat），条纹毛、黄色眼睛……
  [qwen] 特征     条纹毛、黄色眼睛、卷曲的尾巴、白色胸毛
  [qwen] 关键词来源 …\work\describe\OIP.json（缓存）
  ```

- 只想提词、不想出图：
  ```powershell
  & $py scripts\qwen_edit.py 猫.png --keywords
  ```

- 单独跑一次看抽得对不对：

  ```powershell
  & $py -m lineart.describe 猫.png -o work\describe\猫.json
  ```

- 不想抽词（比如你已经手写了 `-p`，或用 `--attrs` 指定了描述）：`--no-describe`。
- 抽错了想重抽：`--refresh-keys`。
- 抽词失败不会中断生图，退回「主体」占位并在 stderr 提示。

压细节的开关（都在 `configs/qwen_edit.yaml` 的 `prompt` 节）：

- `max_style_tags: 5`——只补前 5 条英文 tag，tag 越多模型越容易往画面里塞东西。
- `subject_skip_words`——主体描述里跟极简冲突的词直接删掉。比如 `striped fur` 会诱导模型画条纹，
  剔除后只剩 `fluffy fur`。
- `skip_tags`——风格词里的噪音 tag。`coloring book` 是有意丢的：实测「coloring book lineart」
  会把头发、衣服带成整片实心黑（墨量 35%，其中 32% 是粗黑块）。
- 模板本身——「线要细、粗细均匀」这句不能删。只写「线条越少越好」的话，线会变少但变粗，
  墨量反而更高（实测 19.7% vs 10.3%）。

产物：

```
out\<日期-时间>\qwen_edit\猫.png          # Qwen 出的灰度图
out\<日期-时间>\qwen_edit\猫_line.png     # 二值化后的纯黑白图（描线用）
out\<日期-时间>\qwen_edit\猫_plotter.svg  # 走笔中心线 SVG（每笔一个 path，逐笔线宽，无背景）
out\<日期-时间>\qwen_edit\猫.json         # 指令 / 种子 / 步数 / 耗时，方便复现
```

常用参数：

| 参数 | 说明 |
| --- | --- |
| `-p/--prompt` | 手写修改指令；省略时按 `configs/qwen_edit.yaml` 的模板自动拼（推荐） |
| `--style NAME` | 临时换风格预设：`cute_coloring_page` / `clean_anime_lineart` / `pencil_sketch` / `ghibli_lineart` |
| `--seed 42` | 换种子；默认用配置里锁定的 `1795579591`（「Q 版、黑白线稿、轮廓内留白」那一版） |
| `--svg` / `--no-svg` | 出图后是否转走笔 SVG（默认按 `output.svg`） |
| `output.svg_stroke_width` | 走笔 SVG 线宽；**0 = 逐笔按原图粗细自动**（默认，眼睛这种 12px 粗圈才盖得住）；想统一细线就写 3 |
| `output.svg_min_length` | 短于该长度的碎笔画直接丢弃（默认 12），减少机器人画小短线 |
| `output.clean_eyes` | 模型画出「空心眼圈 + 实心黑眼珠」时，把圈内那坨黑涂白（默认 false，保留原图的眼睑/虹膜） |
| `--steps 8` | 临时改步数（配合 `--no-lightning` 用 20 步） |
| `--megapixels 0.6` | 降分辨率换速度（8 GB 卡建议 0.6~1.0） |
| `--out D:\某处` | 指定输出目录 |
| `--keep` | 把提交的 workflow.json 也存下来，排查问题用 |
| `--describe` / `--no-describe` | 是否先看图抽主体关键词（默认按 `describe.enabled`，现在默认开） |
| `--refresh-keys` | 忽略 `work/describe` 缓存，重新抽一次关键词 |
| `--keywords` | 只抽关键词并打印 JSON 就退出（不用 ComfyUI、不生图），确认提词对不对 |
| `--dry-run` | 只校验节点/参数，不排队 |

全部配置在 `configs/qwen_edit.yaml`：模型名、步数、分辨率、提示词模板、风格预设、SVG 开关，
改这一个文件就够了。

---

## 7. 项目里只剩这一条线

2026-11-25 起，SD15 / SDXL / FLUX / Qwen2.5-VL 提词那整条线已经挪进 `attic/`（源码、配置、
旧文档、旧测试都在里面，需要考古可以直接翻）。现在仓库里只有：

| 部分 | 作用 |
| --- | --- |
| `scripts/qwen_edit.py` | 唯一的生成入口 |
| `configs/qwen_edit.yaml` | 唯一的配置（模型 / 采样 / 提示词 / 预设） |
| `src/lineart/comfy.py` | ComfyUI HTTP 客户端 |
| `src/lineart/plotter.py` | 二值 PNG → SVG（填充 / 中心线 / 走笔） |

不再需要 transformers / accelerate / torch：生成本身跑在 ComfyUI 里，这边只负责发请求和描线。

## 8. 常见问题

| 现象 | 原因 / 处理 |
| --- | --- |
| `CLIPLoader` 报 type 里没有 `qwen_image` | ComfyUI 太老，`git pull` 后重启 |
| 提交就报 `unet_name ... not in list` | 文件没放到 `models/diffusion_models/`，或名字写错（跑 `--doctor` 看） |
| 跑一半系统卡死 / `Allocation on device` | 页面文件不够（第 3 步）或没加 `--lowvram` |
| 出图糊、油画感、过饱和 | 用了 4 步 LoRA 但 cfg ≠ 1.0，或 steps 又调高了 |
| 图完全没变 | 指令太抽象；换成「把背景换成纯白」这种具体动作 |
| 第一张特别慢（几分钟） | 19 GB 权重第一次从磁盘读，第二张起正常 |
| 想更快 | `--megapixels 0.6`、关掉其它程序、换 int8 模型；再不行看下面 GGUF |

---

## 9. 备选方案：GGUF Q4（更省内存，稍慢一点点）

如果 FP8 实在跑不动，用社区 4-bit GGUF（约 13 GiB），代价是要装一个自定义节点：

```powershell
cd $env:USERPROFILE\Documents\ComfyUI\custom_nodes
git clone https://github.com/city96/ComfyUI-GGUF
& ..\venv\Scripts\python.exe -m pip install gguf
```

然后把 `unsloth/Qwen-Image-Edit-2511-GGUF` 里的 `Q4_K_M` 文件放到 `models/unet/`，
工作流里把 `Load Diffusion Model` 换成 `Unet Loader (GGUF)`，其余不变。

优点：内存占用从 19 GiB 降到 ~13 GiB，不容易触发页面文件。
缺点：多一个依赖，低比特量化对细节/文字渲染略有损失。

---

## 10. 许可证

Qwen-Image-Edit-2511 权重为 Apache-2.0（以 Qwen 官方仓库最新说明为准）；
商用前建议再看一眼 [Qwen-Image-Edit-2511 模型卡](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)。
