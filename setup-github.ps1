# ============================================================================
# ShrinkRay — one-shot GitHub setup (run locally on your machine)
#
# What this does:
#   1. Verifies git + GitHub CLI (gh) are installed and you're signed in
#   2. Commits the project locally as YOU (TarulAhsan <tarulahsan@gmail.com>)
#   3. Pushes main to github.com/TarulAhsan/shrinkray
#   4. Sets the SEO description, homepage and 20 discoverability topics
#   5. Enables GitHub Pages (publishes the docs/ user guide as a website)
#   6. Tags v0.1.0 and pushes the tag -> triggers the release workflow that
#      builds Windows/macOS/Linux binaries and attaches them to a Release
#
# Prerequisites (one-time, two commands in an elevated PowerShell):
#   winget install Git.Git
#   winget install GitHub.cli
#   gh auth login        <- browser sign-in, no tokens involved
#
# Usage:  right-click -> Run with PowerShell   (or:  powershell -File setup-github.ps1)
# ============================================================================

$ErrorActionPreference = "Stop"
$Owner       = "TarulAhsan"
$RepoName    = "shrinkray"   # change if you named the repo differently
$Repo        = "$Owner/$RepoName"
$Description = "HandBrake for TinyML - quantize and compress small neural networks (Keras, TFLite, ONNX, scikit-learn) for ESP32, STM32, nRF52, RP2040 and ATmega microcontrollers, then get a FITS / TIGHT / TOO BIG verdict with a proof report before you flash. 100% local CLI - no cloud, no telemetry."
$Topics      = @("tinyml","edge-ai","embedded-systems","microcontroller","quantization",
                 "model-compression","tensorflow-lite","tflite-micro","esp32","stm32",
                 "rp2040","nrf52840","arduino","iot","machine-learning","keras",
                 "onnx","scikit-learn","cli-tool","python")

Set-Location $PSScriptRoot
Write-Host "`n=== ShrinkRay GitHub setup ===" -ForegroundColor Cyan

# --- 1. prerequisites -------------------------------------------------------
foreach ($tool in @("git", "gh")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Write-Host "Missing: $tool" -ForegroundColor Red
        Write-Host "Install with:  winget install $(if ($tool -eq 'git') {'Git.Git'} else {'GitHub.cli'})"
        exit 1
    }
}
gh auth status 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Not signed in to GitHub CLI. Run:  gh auth login  (choose browser)" -ForegroundColor Red
    exit 1
}
gh auth setup-git
Write-Host "[1/6] git + gh ready, signed in." -ForegroundColor Green

# --- 2. local commit (authored as you) --------------------------------------
if (-not (Test-Path ".git")) { git init -b main | Out-Null }
git config user.name  "TarulAhsan"
git config user.email "tarulahsan@gmail.com"
git add -A
git diff --cached --quiet 2>$null
if ($LASTEXITCODE -ne 0) { git commit -m "ShrinkRay v0.1.0" | Out-Null }
Write-Host "[2/6] Committed locally." -ForegroundColor Green

# --- 3. push ----------------------------------------------------------------
git remote remove origin 2>$null
git remote add origin "https://github.com/$Repo.git"
git push -u origin main 2>$null
if ($LASTEXITCODE -ne 0) {
    # Repo was created with a README/license on the web - merge it in, then push
    git pull origin main --allow-unrelated-histories --no-edit | Out-Null
    git push -u origin main | Out-Null
}
Write-Host "[3/6] Pushed main to https://github.com/$Repo" -ForegroundColor Green

# --- 4. description, homepage, topics ---------------------------------------
gh repo edit $Repo --description $Description --homepage "https://$Owner.github.io/$RepoName/"
(@{ names = $Topics } | ConvertTo-Json -Compress) | gh api "repos/$Repo/topics" -X PUT --input - | Out-Null
Write-Host "[4/6] Description + homepage + $($Topics.Count) topics set." -ForegroundColor Green

# --- 5. GitHub Pages for the user guide -------------------------------------
try {
    gh api "repos/$Repo/pages" -X POST -f "build_type=workflow" | Out-Null
} catch { }  # already enabled is fine
try {
    gh workflow run pages.yml -R $Repo 2>$null
} catch { }  # will also run on the next docs/ change
Write-Host "[5/6] Pages enabled - guide will live at https://$Owner.github.io/$RepoName/" -ForegroundColor Green

# --- 6. tag the release ------------------------------------------------------
git tag -a v0.1.0 -m "ShrinkRay v0.1.0" 2>$null
git push origin v0.1.0
Write-Host "[6/6] Tag v0.1.0 pushed - release workflow is now building binaries." -ForegroundColor Green

Write-Host "`nDone. Your repository:" -ForegroundColor Cyan
Write-Host "  Repo:    https://github.com/$Repo"
Write-Host "  Guide:   https://$Owner.github.io/$RepoName/  (live in ~2 min)"
Write-Host "  Release: https://github.com/$Repo/releases    (binaries in ~10-15 min)"
Write-Host "`nRemaining manual touches (optional):"
Write-Host "  - Repo Settings -> Social preview: upload a 1280x640 banner image"
Write-Host "  - Record docs/demo.gif and commit it (see the TODO note in README)"
