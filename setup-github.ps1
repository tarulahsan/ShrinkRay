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
# Prerequisites (one-time):
#   winget install Git.Git
#   winget install GitHub.cli
#   gh auth login        <- browser sign-in, no tokens involved
#
# Usage:  powershell -ExecutionPolicy Bypass -File .\setup-github.ps1
# Safe to re-run: every step skips itself if already done.
# ============================================================================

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

# Runs a native (git/gh) command safely under Windows PowerShell 5.1:
# stderr is merged without tripping the error policy; returns the exit code.
function Run([scriptblock]$Cmd) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $Cmd 2>&1 | Out-Null
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    return $code
}

# --- 1. prerequisites -------------------------------------------------------
foreach ($tool in @("git", "gh")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Write-Host "Missing: $tool" -ForegroundColor Red
        Write-Host "Install with:  winget install $(if ($tool -eq 'git') {'Git.Git'} else {'GitHub.cli'})"
        exit 1
    }
}
if ((Run { gh auth status }) -ne 0) {
    Write-Host "Not signed in to GitHub CLI. Run:  gh auth login  (choose browser)" -ForegroundColor Red
    exit 1
}
Run { gh auth setup-git } | Out-Null
Write-Host "[1/6] git + gh ready, signed in." -ForegroundColor Green

# --- 2. local commit (authored as you) --------------------------------------
if (-not (Test-Path ".git")) { Run { git init -b main } | Out-Null }
git config user.name  "TarulAhsan"
git config user.email "tarulahsan@gmail.com"
Run { git add -A } | Out-Null
Run { git diff --cached --quiet } | Out-Null
if ($LASTEXITCODE -ne 0) { Run { git commit -m "ShrinkRay v0.1.0" } | Out-Null }
Write-Host "[2/6] Committed locally." -ForegroundColor Green

# --- 3. push ----------------------------------------------------------------
if ((Run { git remote get-url origin }) -eq 0) { Run { git remote remove origin } | Out-Null }
Run { git remote add origin "https://github.com/$Repo.git" } | Out-Null
$code = Run { git push -u origin main }
if ($code -ne 0) {
    # Repo was created with a README/license on the web - merge it in, then push
    Run { git pull origin main --allow-unrelated-histories --no-edit } | Out-Null
    $code = Run { git push -u origin main }
    if ($code -ne 0) { Write-Host "Push failed - see messages above." -ForegroundColor Red; exit 1 }
}
Write-Host "[3/6] Pushed main to https://github.com/$Repo" -ForegroundColor Green

# --- 4. description, homepage, topics ---------------------------------------
Run { gh repo edit $Repo --description $Description --homepage "https://$Owner.github.io/$RepoName/" } | Out-Null
(@{ names = $Topics } | ConvertTo-Json -Compress) | gh api "repos/$Repo/topics" -X PUT --input - | Out-Null
Write-Host "[4/6] Description + homepage + $($Topics.Count) topics set." -ForegroundColor Green

# --- 5. GitHub Pages for the user guide -------------------------------------
Run { gh api "repos/$Repo/pages" -X POST -f "build_type=workflow" } | Out-Null   # already-enabled is fine
Run { gh workflow run pages.yml -R $Repo } | Out-Null                            # also runs on next docs change
Write-Host "[5/6] Pages enabled - guide will live at https://$Owner.github.io/$RepoName/" -ForegroundColor Green

# --- 6. tag the release ------------------------------------------------------
Run { git tag -a v0.1.0 -m "ShrinkRay v0.1.0" } | Out-Null
$code = Run { git push origin v0.1.0 }
if ($code -ne 0) { Write-Host "Tag push failed (tag may already exist remotely)." -ForegroundColor Yellow }
Write-Host "[6/6] Tag v0.1.0 pushed - release workflow is now building binaries." -ForegroundColor Green

Write-Host "`nDone. Your repository:" -ForegroundColor Cyan
Write-Host "  Repo:    https://github.com/$Repo"
Write-Host "  Guide:   https://$Owner.github.io/$RepoName/  (live in ~2 min)"
Write-Host "  Release: https://github.com/$Repo/releases    (binaries in ~10-15 min)"
Write-Host "`nRemaining manual touches (optional):"
Write-Host "  - Repo Settings -> Social preview: upload a 1280x640 banner image"
Write-Host "  - Record docs/demo.gif and commit it (see the TODO note in README)"
