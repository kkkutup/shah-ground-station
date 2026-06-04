# Launch the controller + viewer in two separate PowerShell windows so each
# has its own scrollback. Webots must already be running with the world
# loaded in <extern> mode before you run this — that's intentional, since
# opening Webots is the one step that should stay manual (loading takes
# variable time and you want to see when the "Waiting for connection..."
# message appears).
#
# Usage:
#   .\start_all.ps1

$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "[start_all] Launching controller window..."
# Use -Command "& '<path>'" rather than -File "<path>": Start-Process joins the
# ArgumentList array with spaces WITHOUT quoting elements that contain spaces, so
# a -File arg pointing at "C:\Users\Kutup TAN\...\run_controller.ps1" splits on the
# space in "Kutup TAN" and PowerShell errors with "can't find C:\Users\Kutup".
# Single-quoting the path inside a -Command string keeps it intact.
Start-Process powershell.exe -ArgumentList @(
    '-NoExit',
    '-ExecutionPolicy', 'Bypass',
    '-Command', "& '$Repo\run_controller.ps1'"
)

# Give the controller a short head start so the viewer has the first frame
# to display when it opens, instead of sitting on "waiting for frame..."
# for a couple of seconds.
Start-Sleep -Seconds 3

Write-Host "[start_all] Launching viewer window..."
Start-Process powershell.exe -ArgumentList @(
    '-NoExit',
    '-Command',
    "Set-Location '$Repo'; & '$Repo\venv\Scripts\python.exe' viewer.py"
)

Write-Host "[start_all] Done. Two new PowerShell windows should be open."
