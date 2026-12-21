<#
Registers (or removes) the Windows scheduled task that advances the live regime reading after each US close.

  powershell -ExecutionPolicy Bypass -File scripts\install_live_task.ps1           # register or update
  powershell -ExecutionPolicy Bypass -File scripts\install_live_task.ps1 -Remove   # unregister

The task runs `regime-oracle live refresh --commit --push` with this checkout's virtual environment every day at 23:45
UTC - 18:45 in New York in winter, 19:45 in summer. The start time carries a UTC offset, so the task keeps that UTC
time when the machine changes time zone (a weekday trigger in local time would skip Friday's close east of New York).
A run after a day without a US session records no reading; it refreshes the data and commits that as a data refresh.
The task catches up at the next log-on if the machine was off, and runs only while the user is logged on.
The command commits only results/live/, results/exports/regime_state_latest.json and web/data/live.json, and only
when local main matches origin/main apart from earlier unpushed live commits (regime_oracle.live.commit_and_push).
Progress goes to logs/live.log; the status of the last run is in results/live/last_run.json.
#>
param([switch]$Remove, [string]$AtUtc = "23:45", [string]$TaskName = "regime-oracle live refresh")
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
$start = [DateTime]::UtcNow.Date.Add([TimeSpan]::Parse($AtUtc))
$trigger = New-ScheduledTaskTrigger -Daily -At $start.ToLocalTime()
$trigger.StartBoundary = $start.ToString("yyyy-MM-dd'T'HH:mm:ss") + "+00:00"
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -MultipleInstances IgnoreNew -Priority 4
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal `
    -Description "Market Regime Oracle: advance the live regime reading after the US close and push results/live to GitHub." `
    -Force | Out-Null
$next = (Get-ScheduledTaskInfo -TaskName $TaskName).NextRunTime
Write-Output "registered '$TaskName': every day at $AtUtc UTC (next run $next local time), $py"
