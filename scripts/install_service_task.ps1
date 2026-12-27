<#
.SYNOPSIS
    在算力主机上把生图服务装成开机自动启动的计划任务，并对局域网放行端口。

.DESCRIPTION
    需要管理员 PowerShell。服务要能启停别的计划任务（configs/service.yaml 的 pause_task），
    所以用最高权限运行；不用登录、不存密码（S4U）。
    防火墙只放行同一网段（LocalSubnet），不对外网开放。

.EXAMPLE
    .\scripts\install_service_task.ps1
    .\scripts\install_service_task.ps1 -Remove
#>
param(
    [string]$Python = "$env:USERPROFILE\.conda\envs\anime2sketch\python.exe",
    [string]$TaskName = "LineartServer",
    [int]$Port = 8700,
    [switch]$Remove
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$rule = "Lineart service $Port"

if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Stop-ScheduledTask -TaskName $TaskName
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
}
Get-NetFirewallRule -DisplayName $rule -ErrorAction SilentlyContinue | Remove-NetFirewallRule
if ($Remove) { Write-Host "removed $TaskName"; return }

New-Item -ItemType Directory -Force (Join-Path $root "work") | Out-Null
# 直接运行 python，不套 cmd：否则「结束任务」只会结束 cmd，留下服务和 ComfyUI
$action = New-ScheduledTaskAction -Execute $Python -Argument "-u scripts\serve.py --log work\service.log" -WorkingDirectory $root
# 每分钟再触发一次：服务在运行时会被忽略（IgnoreNew），崩溃了就自动拉起来。
# 想让它停着不动，要禁用任务（Disable-ScheduledTask），只「结束」一分钟内会再启动。
$trigger = @((New-ScheduledTaskTrigger -AtStartup),
             (New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 1)))
$who = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType S4U -RunLevel Highest
$set = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 10 -RestartInterval (New-TimeSpan -Minutes 1) -Priority 4
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $who -Settings $set | Out-Null
New-NetFirewallRule -DisplayName $rule -Direction Inbound -Action Allow -Protocol TCP -LocalPort $Port `
    -RemoteAddress LocalSubnet -Profile Any | Out-Null
Write-Host "installed $TaskName, port $Port open to LocalSubnet"
