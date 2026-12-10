@echo off
setlocal
set "VRCHAT_LAUNCHER=%~f0"
powershell.exe -NoLogo -NoProfile -Command "$path = $env:VRCHAT_LAUNCHER; $marker = ':vrchat-powershell'; $source = [IO.File]::ReadAllText($path); $start = $source.LastIndexOf($marker); & ([ScriptBlock]::Create($source.Substring($start + $marker.Length)))"
set "VRCHAT_EXIT=%ERRORLEVEL%"
if not defined VRCHAT_NO_PAUSE pause
exit /b %VRCHAT_EXIT%

:vrchat-powershell
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $env:VRCHAT_LAUNCHER
$port = 8765
$endpoint = "http://127.0.0.1:$port"

function Get-TrackerHealth {
    try { Invoke-RestMethod "$endpoint/health" -UseBasicParsing -TimeoutSec 2 } catch { $null }
}

function Get-ListenerIds {
    $pattern = "^\s*TCP\s+(?:127\.0\.0\.1|0\.0\.0\.0|\[::\]):${port}\s+\S+:0\s+\S+\s+(\d+)\s*$"
    netstat.exe -ano -p tcp | ForEach-Object {
        if ($_ -match $pattern) { [int]$Matches[1] }
    } | Sort-Object -Unique
}

$mutex = [Threading.Mutex]::new($false, "Local\VRChatTrackerLauncher-$port")
try {
    try { $ownsMutex = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $ownsMutex = $true }
    if (!$ownsMutex) {
        Write-Host "The tracker launcher is already running. Check its console or $endpoint/health."
        exit 0
    }

    $listeners = @(Get-ListenerIds)
    if ($listeners.Count -gt 0) {
        $health = Get-TrackerHealth
        if ($listeners.Count -ne 1 -or !$health.ok -or $health.control -ne 'osc:9000' -or $health.pid -ne $listeners[0]) {
            throw "Port $port is in use by PID(s) $($listeners -join ', '). Close the conflicting service first."
        }
        $process = Get-CimInstance Win32_Process -Filter "ProcessId=$($health.pid)"
        if ($process.CommandLine -notmatch '\brun_server\.py(?:"|\s|$)') {
            throw "Port $port is in use by a different service."
        }
        Write-Host "VRChat tracker is already running at $endpoint (PID $($health.pid))."
    } else {
        $python = Join-Path $project '.venv\Scripts\python.exe'
        if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
            $python = (Get-Command python.exe -CommandType Application -ErrorAction SilentlyContinue |
                Where-Object { $_.Source -notlike '*\Microsoft\WindowsApps\*' } |
                Select-Object -First 1).Source
        }
        if (!$python) { throw 'Python was not found. Activate the project environment or add Python to PATH.' }

        $logs = Join-Path $env:LOCALAPPDATA 'VRChatPlayerTracking\logs'
        New-Item -ItemType Directory -Path $logs -Force | Out-Null
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
        $logFile = Join-Path $logs "tracker-$port-$stamp.log"
        # Use a startup region so the service can wait for the game to open.
        # The capture switches to the game's client area when the window is available.
        Write-Host "Starting VRChat tracker at $endpoint. Press Ctrl+C to stop."
        Write-Host "Log: $logFile"
        Push-Location -LiteralPath $project
        try {
            $ErrorActionPreference = 'Continue'
            & $python -B -u run_server.py --region '0,0,1920,1080' 2>&1 |
                ForEach-Object { [string]$_ } | Tee-Object -FilePath $logFile | Out-Host
            $serverExitCode = $LASTEXITCODE
        } finally {
            Pop-Location
            $ErrorActionPreference = 'Stop'
        }
        exit $serverExitCode
    }

    exit 0
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
} finally {
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
