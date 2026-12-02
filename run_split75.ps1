$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    throw "Python was not found in PATH."
}
if (-not (Test-Path ".\run_split75.py")) {
    throw "run_split75.py is missing. Keep it beside this launcher."
}
if (-not (Test-Path ".\myscript.txt")) {
    throw "myscript.txt is missing from this folder."
}

Write-Host "Starting the local 75/25 video pipeline..." -ForegroundColor Cyan
python .\run_split75.py --script .\myscript.txt --output .\output\final_video.mp4
if ($LASTEXITCODE -ne 0) {
    throw "Video generation failed with exit code $LASTEXITCODE"
}
Write-Host "`nVIDEO CREATED: $PSScriptRoot\output\final_video.mp4" -ForegroundColor Green
