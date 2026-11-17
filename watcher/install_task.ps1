<#
.SYNOPSIS
    Registers (or removes) a Windows Scheduled Task to run watcher\news_watcher.py every 5 minutes.
.PARAMETER TaskName
    Name of the Windows Scheduled Task. Defaults to "OilQuantNewsWatcher".
.PARAMETER PythonPath
    Path to python.exe. Defaults to "python" on PATH.
.PARAMETER IntervalMinutes
    Polling interval in minutes. Defaults to 5.
.PARAMETER Uninstall
    If specified, unregisters the scheduled task instead of creating it.
#>
param(
    [string]$TaskName = "OilQuantNewsWatcher",
    [string]$PythonPath = "python",
    [int]$IntervalMinutes = 5,
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"

if ($Uninstall) {
    $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($null -ne $existing) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "Removed scheduled task '$TaskName'."
    } else {
        Write-Host "Scheduled task '$TaskName' does not exist."
    }
    exit 0
}

$WatcherDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $WatcherDir
$ScriptPath = Join-Path $WatcherDir "news_watcher.py"

if (-not (Test-Path $ScriptPath)) {
    throw "Cannot find news_watcher.py at $ScriptPath"
}

$Action = New-ScheduledTaskAction `
    -Execute $PythonPath `
    -Argument "`"$ScriptPath`"" `
    -WorkingDirectory $RepoRoot

$Trigger = New-ScheduledTaskTrigger `
    -Once `
    -At (Get-Date) `
    -RepetitionInterval (New-TimeSpan -Minutes $IntervalMinutes) `
    -RepetitionDuration ([TimeSpan]::MaxValue)

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "Polls oil/energy RSS feeds every $IntervalMinutes minutes and dispatches GitHub oil-news-spike events." `
    -Force | Out-Null

Write-Host "Registered scheduled task '$TaskName' to run '$ScriptPath' every $IntervalMinutes minutes."
