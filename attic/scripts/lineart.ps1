<#
.SYNOPSIS
    lineart 命令行包装（自动设置 PYTHONPATH，不用 pip install -e）。

.EXAMPLE
    .\scripts\lineart.ps1 doctor
    .\scripts\lineart.ps1 run --input D:\pics\cats
    .\scripts\lineart.ps1 generate --dry-run
#>
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RestArgs
)

$ErrorActionPreference = "Stop"

# 让 Python 的中文日志在 GBK 控制台里正常显示（否则全是乱码）
try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $env:PYTHONIOENCODING = "utf-8"
} catch { }

$Root = Split-Path -Parent $PSScriptRoot
$Python = "$env:USERPROFILE\.conda\envs\anime2sketch\python.exe"

if (-not (Test-Path $Python)) {
    throw "找不到 Python: ${Python}（改本脚本顶部的 `$Python，或先建 conda 环境）"
}

$env:PYTHONPATH = Join-Path $Root "src"
& $Python -m lineart @RestArgs
exit $LASTEXITCODE
