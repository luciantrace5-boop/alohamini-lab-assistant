# Sync the control workspace (docs / state / demo code) into the GitHub code repo
# under demo/.  One repo, not two: anyone cloning alohamini-lab-assistant sees the
# code AND the current state, decisions, calibration numbers and logs.
#
# Usage (from the control workspace root):
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools/sync-demo-to-vision.ps1
#   git -C repos/vision add demo
#   git -C repos/vision commit -m "docs: sync demo/"
#   git -C repos/vision push origin integration:integration
#   git -C repos/vision push origin integration:main
#
# NOTE: comments are English on purpose. PowerShell 5.1 parses a BOM-less UTF-8
# .ps1 as GBK, so Chinese comments can break parsing (see DECISIONS, 2026-11-29).
#
# Only creates/overwrites files under repos/vision/demo/. Never touches LeRobot sources.

$ErrorActionPreference = 'Stop'

$scriptDir = $PSScriptRoot
if (-not $scriptDir) { $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path }
$root = Split-Path -Parent $scriptDir
$dest = Join-Path $root 'repos\vision\demo'

$topFiles = @('STATE.md', 'TASKS.md', 'DECISIONS.md', 'HANDOVER.md')
$dirMap = [ordered]@{
    'docs'                = 'docs'
    'src\demo_closedloop' = 'src\demo_closedloop'
}

New-Item -ItemType Directory -Force -Path $dest | Out-Null

foreach ($f in $topFiles) {
    $src = Join-Path $root $f
    if (Test-Path -LiteralPath $src) {
        Copy-Item -LiteralPath $src -Destination (Join-Path $dest $f) -Force
        Write-Host "  file: $f"
    }
}

foreach ($d in $dirMap.Keys) {
    $src = Join-Path $root $d
    if (-not (Test-Path -LiteralPath $src)) { continue }
    $rel = $dirMap[$d]
    $target = Join-Path $dest $rel
    if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Recurse -Force }
    $parent = Split-Path -Parent $target
    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
    Copy-Item -LiteralPath $src -Destination $target -Recurse -Force
    Write-Host "  dir : $d -> demo/$rel"
}

$tpl = Join-Path $scriptDir 'demo-readme-template.md'
if (Test-Path -LiteralPath $tpl) {
    Copy-Item -LiteralPath $tpl -Destination (Join-Path $dest 'README.md') -Force
    Write-Host "  file: README.md (from template)"
} else {
    Write-Host "  WARN: template not found: $tpl" -ForegroundColor Yellow
}

$demoTools = Join-Path $dest 'tools'
New-Item -ItemType Directory -Force -Path $demoTools | Out-Null
$self = Join-Path $scriptDir 'sync-demo-to-vision.ps1'
if (Test-Path -LiteralPath $self) { Copy-Item -LiteralPath $self -Destination (Join-Path $demoTools 'sync-demo-to-vision.ps1') -Force }
if (Test-Path -LiteralPath $tpl) { Copy-Item -LiteralPath $tpl -Destination (Join-Path $demoTools 'demo-readme-template.md') -Force }

Write-Host ""
Write-Host "OK -> $dest" -ForegroundColor Green
