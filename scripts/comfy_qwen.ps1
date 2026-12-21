<#
.SYNOPSIS
    Qwen-Image-Edit-2511 专用启动器（8 GB 显存 / 15 GB 内存也能跑）。

.DESCRIPTION
    和日常的 ComfyUI 启动参数不同：这里必须打开「按需分块搬权重」，
    所以不能带 --disable-dynamic-vram；并且用 --cache-none 让编码器和
    主模型轮流进出内存（19 GB 权重 → 8 GB 显存 + 内存 + 页面文件）。

.EXAMPLE
    .\scripts\comfy_qwen.ps1
    .\scripts\comfy_qwen.ps1 -NoVram      # 显存还是炸时再换这个
#>
param(
    [string]$Comfy = "$env:USERPROFILE\Documents\ComfyUI",
    [string]$Python = "",
    [int]$Port = 8188,
    [switch]$NoVram
)

$ErrorActionPreference = "Stop"
try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $env:PYTHONIOENCODING = "utf-8"
} catch { }

if (-not $Python) { $Python = Join-Path $Comfy "venv\Scripts\python.exe" }
if (-not (Test-Path $Python)) {
    throw "找不到 Python: ${Python}（确认 ComfyUI 目录，或指定 -Python）"
}
if (-not (Test-Path (Join-Path $Comfy "main.py"))) {
    throw "找不到 ${Comfy}\main.py"
}

$cliArgs = @(
    "main.py",
    "--listen", "127.0.0.1",
    "--port", "$Port",
    "--cache-none",
    "--reserve-vram", "0.5",
    "--preview-method", "none"
)
if ($NoVram) { $cliArgs += "--novram" } else { $cliArgs += "--lowvram" }

Write-Host "[comfy] $Python $($cliArgs -join ' ')" -ForegroundColor Cyan
Write-Host "[comfy] 启动后打开 http://127.0.0.1:$Port" -ForegroundColor Cyan
Push-Location $Comfy
try {
    # ComfyUI 的 INFO/WARN 日志走 stderr，在 Stop 模式下会被当成致命错误，这里放宽
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $Python @cliArgs
    $ErrorActionPreference = $prevEap
} finally {
    Pop-Location
}
