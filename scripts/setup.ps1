<#
.SYNOPSIS
    在 anime2sketch 环境里装好 lineart 的依赖（不重装 torch）。

.DESCRIPTION
    这台机器是 RTX 5060 Laptop 8G（sm_120），torch 必须是 cu128 轮子。
    已有的 %USERPROFILE%\.conda\envs\anime2sketch 里是 torch 2.9.1+cu128，
    所以本脚本只装纯 Python 依赖，绝不碰 torch，避免被换成 CPU 版。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
#>
param(
    [string]$Python = "$env:USERPROFILE\.conda\envs\anime2sketch\python.exe",
    [switch]$SkipTorchCheck
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Write-Host "== lineart 环境安装 ==" -ForegroundColor Cyan
Write-Host "项目根目录: $Root"
Write-Host "Python: $Python"

if (-not (Test-Path $Python)) {
    throw "找不到 Python: $Python（先用 conda create -n anime2sketch python=3.11 建环境）"
}

& $Python --version
if ($LASTEXITCODE -ne 0) { throw "Python 不可用" }

# 1. torch / cuda 自检
if (-not $SkipTorchCheck) {
    Write-Host "`n[1/3] 检查 torch + CUDA ..." -ForegroundColor Yellow
    & $Python -c @"
import torch
print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print('gpu', torch.cuda.get_device_name(0), round(p.total_memory/1024**3, 1), 'GiB', p.major, p.minor)
"@
    if ($LASTEXITCODE -ne 0) {
        Write-Host "torch 不可用，按官方索引安装 cu128 版本：" -ForegroundColor Red
        Write-Host "  & `"$Python`" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128"
    }
}

# 2. 纯 Python 依赖（不含 torch）
Write-Host "`n[2/3] 安装依赖 ..." -ForegroundColor Yellow
& $Python -m pip install --upgrade pip
& $Python -m pip install -r (Join-Path $Root "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "依赖安装失败" }

# 3. 自检
Write-Host "`n[3/3] doctor 自检（ComfyUI 未启动时显示“未连接”属正常）..." -ForegroundColor Yellow
$env:PYTHONPATH = Join-Path $Root "src"
& $Python scripts\qwen_edit.py --doctor

Write-Host "`n== 完成 ==" -ForegroundColor Green
Write-Host "下一步："
Write-Host "  1) 启动 ComfyUI，把 models 放好（见 README 的“模型放哪”一节）"
Write-Host "  2) 提示词/风格改 configs\qwen_edit.yaml"
Write-Host "  3) $Python scripts\qwen_edit.py <你的图片>"
