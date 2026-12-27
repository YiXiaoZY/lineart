# DexArm 直连画图（不经过 Rotrics Studio）

`scripts/draw.py` 把 `_plotter.svg` 换算成毫米、生成 G-code，再通过 USB 串口直接发给机械臂。
配置在 `configs/dexarm.yaml`。**画之前先关掉 Rotrics Studio**，串口同时只能被一个程序占用。

## 安装

```powershell
pip install pyserial pyyaml numpy opencv-python
```

## 第一次现场标定

1. 机械臂装好笔夹，USB 连电脑，开电源。
2. 找串口：`python scripts\draw.py ports`，把 `COM?` 填进 `configs/dexarm.yaml` 的 `port`。
3. 回零：`python scripts\draw.py home`（到 X0 Y300 Z0）。
4. 找落笔高度：从高往低一点点试，笔尖**刚碰到**纸就停。
   ```powershell
   python scripts\draw.py move --z -30
   python scripts\draw.py move --z -38
   python scripts\draw.py move --z -40.5
   python scripts\draw.py pos
   ```
   把最后的 Z 填进 `pen.z_down`，`pen.z_up` 填比它高 8~10 mm 的值。
   笔夹有弹簧时，`z_down` 可以再往下 0.5~1 mm，线更连续。
5. 对纸：`python scripts\draw.py frame 某张_plotter.svg`，笔抬着沿画面外框走一圈，把纸摆到框下面。
6. 试笔：`python scripts\draw.py square --size 30`，看正方形是不是 30 mm、线是否连续。
7. 正式画：`python scripts\draw.py draw 某张_plotter.svg`。画完一张看朝向，不对就改 `paper.rotate`。

只想看效果、不碰机械臂：`python scripts\draw.py plan 某张_plotter.svg`，
会在 SVG 旁边生成 `.gcode` 和 `_dexarm.png` 预览（黑线 = 画，浅红 = 抬笔空走，蓝框 = 纸框，灰框 = 允许范围）。

## 安全

- 抬笔高度必须高于落笔高度；纸框和每一个笔画点都必须在 `limits` 的矩形
  （现场实测 X -42.5~42.5、Y 232~338）里，否则拒绝画。`move` 命令也按这个范围检查 X/Y。
- 画到一半按 Ctrl+C 会先抬笔再退出。机械臂异常时直接断电。
