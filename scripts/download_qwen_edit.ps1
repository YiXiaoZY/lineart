<#
.SYNOPSIS
    从魔搭（ModelScope）下载 Qwen-Image-Edit-2511 FP8 全套 4 个文件到 ComfyUI。

.DESCRIPTION
    实测（2026-11-25）本机单连接速度：魔搭 27 MB/s，hf-mirror 2.2 MB/s，
    huggingface.co 2.3 MB/s —— 所以默认走魔搭。断点续传：中断后重跑同一条命令即可。

.EXAMPLE
    .\scripts\download_qwen_edit.ps1
    .\scripts\download_qwen_edit.ps1 -CheckOnly      # 只看还差多少，不下载
#>
param(
    [string]$Comfy = "$env:USERPROFILE\Documents\ComfyUI",
    [string]$Staging = "$env:TEMP\qwen_dl",
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $env:PYTHONIOENCODING = "utf-8"
} catch { }

$files = @(
    [pscustomobject]@{
        Repo = "Comfy-Org/Qwen-Image-Edit_ComfyUI"
        Path = "split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors"
        Dest = "models\diffusion_models"
        Note = "主模型 fp8mixed"
    },
    [pscustomobject]@{
        Repo = "Comfy-Org/Qwen-Image_ComfyUI"
        Path = "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"
        Dest = "models\text_encoders"
        Note = "文本/图像编码器 Qwen2.5-VL 7B fp8"
    },
    [pscustomobject]@{
        Repo = "Comfy-Org/Qwen-Image_ComfyUI"
        Path = "split_files/vae/qwen_image_vae.safetensors"
        Dest = "models\vae"
        Note = "VAE"
    },
    [pscustomobject]@{
        Repo = "lightx2v/Qwen-Image-Edit-2511-Lightning"
        Path = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
        Dest = "models\loras"
        Note = "4 步闪电 LoRA"
    }
)

function Format-Size([double]$bytes) {
    if ($bytes -ge 1GB) { return "{0:N2} GiB" -f ($bytes / 1GB) }
    if ($bytes -ge 1MB) { return "{0:N1} MiB" -f ($bytes / 1MB) }
    return "{0:N0} B" -f $bytes
}

function Get-RemoteSize([string]$url) {
    # 魔搭的 HEAD 不带 content-length，用 Range 请求读 Content-Range
    $hdr = curl.exe -sL --max-time 40 -r 0-0 -D - -o NUL $url
    $m = ($hdr | Select-String -Pattern "content-range:\s*bytes\s+\d+-\d+/(\d+)" -CaseSensitive:$false | Select-Object -Last 1)
    if ($m) { return [int64]$m.Matches[0].Groups[1].Value }
    return 0
}

New-Item -ItemType Directory -Force -Path $Staging | Out-Null

$need = 0
$todo = @()
Write-Host "== 源：魔搭 ModelScope ==" -ForegroundColor Cyan
foreach ($f in $files) {
    $name = Split-Path $f.Path -Leaf
    $destDir = Join-Path $Comfy $f.Dest
    $dest = Join-Path $destDir $name
    $tmp = Join-Path $Staging $name
    $url = "https://modelscope.cn/models/$($f.Repo)/resolve/master/$($f.Path)"

    if (Test-Path $dest) {
        $have = (Get-Item $dest).Length
        Write-Host ("[已有] {0,-58} {1,10}" -f $name, (Format-Size $have)) -ForegroundColor Green
        continue
    }
    $part = if (Test-Path $tmp) { (Get-Item $tmp).Length } else { 0 }
    $remote = Get-RemoteSize $url
    $left = if ($remote -gt 0) { $remote - $part } else { 0 }
    $need += $left
    $todo += [pscustomobject]@{ File = $f; Name = $name; Url = $url; Dest = $dest; Tmp = $tmp; Have = $part; Remote = $remote }
    Write-Host ("[待下] {0,-58} 已 {1,10} / 共 {2,10}" -f $name, (Format-Size $part), (Format-Size $remote)) -ForegroundColor Yellow
}

if ($CheckOnly) {
    Write-Host ("还差 {0}" -f (Format-Size $need)) -ForegroundColor Cyan
    return
}
if ($todo.Count -eq 0) {
    Write-Host "全部就位，无需下载。" -ForegroundColor Green
    return
}

$sw = [System.Diagnostics.Stopwatch]::StartNew()
foreach ($t in $todo) {
    $destDir = Split-Path $t.Dest -Parent
    New-Item -ItemType Directory -Force -Path $destDir | Out-Null
    Write-Host ("`n== 下载 {0}（{1}） ==" -f $t.Name, (Format-Size $t.Remote)) -ForegroundColor Cyan
    # -C - 断点续传；--retry-all-errors 应对连接中断
    # curl 的进度条走 stderr，在 $ErrorActionPreference=Stop 下会被当成错误中止，所以先放宽
    $errLog = Join-Path $Staging "_curl.log"
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & curl.exe -sS -L --fail -C - --retry 10 --retry-delay 5 --retry-all-errors --max-time 14400 -o $t.Tmp $t.Url 2>> $errLog
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($code -ne 0) {
        Write-Host "[失败] $($t.Name) curl exit=$code，重跑本脚本可续传（详见 $errLog）" -ForegroundColor Red
        continue
    }
    $got = (Get-Item $t.Tmp).Length
    if ($t.Remote -gt 0 -and $got -ne $t.Remote) {
        Write-Host "[大小不符] $($t.Name) 本地 $got / 远端 $($t.Remote)，重跑可续传" -ForegroundColor Red
        continue
    }
    Move-Item -Force $t.Tmp $t.Dest
    $speed = if ($sw.Elapsed.TotalSeconds -gt 0) { $got / $sw.Elapsed.TotalSeconds / 1MB } else { 0 }
    Write-Host ("[完成] {0}  {1}" -f $t.Name, (Format-Size $got)) -ForegroundColor Green
}
$sw.Stop()
Write-Host ("`n总耗时 {0:N1} 分钟。装好后运行：python scripts\qwen_edit.py --doctor" -f $sw.Elapsed.TotalMinutes) -ForegroundColor Cyan
