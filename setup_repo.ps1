# Run in PowerShell from the 06_Research_PRJ_2026_LLM folder after unzipping this kit there.
# Needs git and the GitHub CLI (gh), logged in with `gh auth login`.
$ErrorActionPreference = "Stop"
if (-not (Test-Path data)) { Expand-Archive -Path place-pulse-2.0.zip -DestinationPath data }
git init -b main
git add .
git status --short          # check: nothing under data/ and no .zip should be listed
git commit -m "Initial fine-tuning kit for Qwen3-VL Place Pulse safety"
gh repo create qwen3vl-placepulse-safety --private --source . --remote origin --push
