# 局域网生图服务

算力主机上跑 `scripts/serve.py`，局域网里的其他电脑（轻薄本）把照片发过来，拿回走笔 SVG。
ComfyUI 仍然只听本机，对外开放的只有这个服务（默认端口 8700）。

## 在算力主机上启动

```powershell
# 1. ComfyUI（另开一个窗口）
powershell -File scripts\comfy_qwen.ps1
# 2. 生图服务
python scripts\serve.py
```

启动时会打印局域网地址，例如 `http://192.168.1.100:8700`。
第一次启动 Windows 可能弹防火墙提示，要允许「专用网络」访问；没弹的话手动放行 8700 端口。

配置在 `configs/service.yaml`：端口、token、排队上限、照片保留多久（默认 24 小时后自动删除）。

## 在轻薄本上调用

```powershell
# 只生成，结果放 work\remote\<任务号>\
python scripts\remote_draw.py 照片.jpg --server http://192.168.1.100:8700
# 生成完直接画
python scripts\remote_draw.py 照片.jpg --server http://192.168.1.100:8700 --draw
```

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 服务状态、排队数、ComfyUI 是否在线 |
| POST | `/jobs?style=&seed=` | 请求体是图片原始字节，返回任务号 |
| GET | `/jobs/<id>` | `queued / running / done / failed`、排第几、可下载的文件 |
| GET | `/jobs/<id>/plotter.svg` | 走笔 SVG；还有 `vector.svg`、`result.png`、`line.png`、`input.png` |

设了 token 时，请求头要带 `X-Token`。
任务一张一张按顺序跑；手机照片会按 EXIF 摆正、去掉 EXIF（含定位）、最长边缩到 2048。

## 换到新主机

新主机上装好 ComfyUI 和模型、拷项目、跑 `serve.py`；轻薄本只改 `--server` 的地址。

## 和另一个占显存的服务轮流用显卡

主机只有一张 8GB 显卡、又放着别的 GPU 服务时，在 `configs/service.yaml` 填：

```yaml
comfy_dir: ~/Documents/ComfyUI   # 由本服务按需启动/关闭 ComfyUI，不用再手动开
pause_task: 计划任务名            # 生图期间停掉，空闲后自动启动回来
idle_release_s: 60               # 队列空了多久才让出显卡
```

来照片 → 停掉对方 → 等显存空出来 → 启动 ComfyUI → 生图；队列空 60 秒后关 ComfyUI、把对方启动回来。
生图失败或服务崩溃也会把对方启动回来；对方原本就没在运行时不会去启动它。实现见 `src/lineart/gpu_turn.py`。

开机自启和防火墙（管理员 PowerShell）：`scripts\install_service_task.ps1`，卸载加 `-Remove`。
日志：`work/service.log`、`work/comfy.log`、每张照片的 `work/jobs/<id>/log.txt`。
