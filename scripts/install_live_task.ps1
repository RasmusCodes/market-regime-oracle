<#
Registers (or removes) the Windows scheduled task that advances the live regime reading after each US close.

  powershell -ExecutionPolicy Bypass -File scripts\install_live_task.ps1           # register or update
  powershell -ExecutionPolicy Bypass -File scripts\install_live_task.ps1 -Remove   # unregister

The task runs `regime-oracle live refresh --commit --push` with this checkout's virtual environment at 18:45 local
time on weekdays (it catches up at the next log-on if the machine was off), and only while the user is logged on.
The command commits only results/live/, results/exports/regime_state_latest.json and web/data/live.json, and only
when local main matches origin/main apart from earlier unpushed live commits (regime_oracle.live.commit_and_push).
Progress goes to logs/live.log; the status of the last run is in results/live/last_run.json.
#>
param([switch]$Remove, [string]$At = "18:45", [string]$TaskName = "regime-oracle live refresh")
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Output "removed '$TaskName'"
    return
}
$py = Join-Path $repo ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $py)) { throw "no virtual environment at $py (see the README: install)" }
$action = New-ScheduledTaskAction -Execute $py -WorkingDirectory $repo `
    -Argument "-m regime_oracle.cli live refresh --commit --push --log logs\live.log"
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At $At
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -MultipleInstances IgnoreNew -Priority 4
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal `
    -Description "Market Regime Oracle: advance the live regime reading after the US close and push results/live to GitHub." `
    -Force | Out-Null
Write-Output "registered '$TaskName': weekdays at $At local time, $py"
