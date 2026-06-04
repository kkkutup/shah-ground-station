# Launch the mavic_avoider controller as a Webots <extern> client.
#
# Usage:
#   1. Open obstacle_avoidance.wbt in Webots (it'll print
#      "Waiting for local or remote connection on port 1234").
#   2. In a separate PowerShell window:  .\run_controller.ps1
#
# Why this script instead of `webots-controller.exe`:
# the bundled webots-controller binary doesn't quote forwarded paths, so
# any space in the project path (e.g. "Kutup TAN") splits the script-path
# argument and Python errors with "can't open file 'C:\\Users\\Kutup'".
# Setting the env vars ourselves sidesteps that entirely.

$ErrorActionPreference = 'Stop'

# Resolve repo root from the script's location so it works no matter where
# you invoke it from.
$Repo = Split-Path -Parent $MyInvocation.MyCommand.Path

$env:WEBOTS_HOME = 'C:\Program Files\Webots'

# Webots DLLs (libController, etc.) must be discoverable on PATH so the
# Python `controller` extension can resolve them.
$env:Path = "$env:WEBOTS_HOME\msys64\mingw64\bin;$env:WEBOTS_HOME\msys64\mingw64\bin\cpp;$env:Path"

# Robot name is "Mavic 2 PRO" in the world file (the default for Mavic2Pro
# proto). Pass it with LITERAL spaces — the Webots Python lib URL-encodes
# internally, so a pre-encoded "%20" gets double-encoded to "%2520" and the
# named pipe lookup fails.
$env:WEBOTS_CONTROLLER_URL = 'ipc://1234/Mavic 2 PRO'

Write-Host "Repo:                  $Repo"
Write-Host "WEBOTS_HOME:           $env:WEBOTS_HOME"
Write-Host "WEBOTS_CONTROLLER_URL: $env:WEBOTS_CONTROLLER_URL"
Write-Host ""

Set-Location "$Repo\controllers\mavic_avoider"

# Mirror the controller's console to a logfile so it can be inspected after the
# fact (the Webots/console window scrolls away). -u + PYTHONUNBUFFERED keep
# Python from buffering stdout when it's piped, so the log stays live.
$Log = "$Repo\controller.log"
$env:PYTHONUNBUFFERED = '1'
Write-Host "Logging controller output to: $Log`n"

# Python writes ordinary warnings (e.g. torch's "expandable_segments not
# supported") to stderr. With 2>&1 | Tee-Object those become PowerShell
# error records, and $ErrorActionPreference='Stop' (set above) would treat
# the first one as terminating and kill the controller. Drop to 'Continue'
# for the run so stderr is merely logged, not fatal.
$ErrorActionPreference = 'Continue'
& "$Repo\venv\Scripts\python.exe" -u mavic_avoider.py 2>&1 | Tee-Object -FilePath $Log
