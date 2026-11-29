#!/usr/bin/env bash
# Run this yourself AFTER run_all_mac.sh worked and you have read the code.
# It makes the first commit and creates the public repository sn77mrk/insurance-feature-store with the gh CLI.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v gh >/dev/null 2>&1 || { echo "gh is not installed: brew install gh && gh auth login" >&2; exit 1; }
gh auth status >/dev/null 2>&1 || { echo "Run: gh auth login" >&2; exit 1; }
mkdir -p .github/workflows && cp ci/ci.yml .github/workflows/ci.yml
[ -d .git ] || git init -q -b main
git add .
git -c user.name="Sofiia Bondar" -c user.email="sophiya.bondar@gmail.com" commit -q -m "Feature store for claim frequency: Feast point-in-time training sets, online serving, drift monitoring

Feast offline and online stores over synthetic motor-insurance data, point-in-time correct training sets
checked against an independent merge_asof join, a Poisson GLM claim-frequency model with out-of-time
evaluation, a FastAPI scoring service reading the online store, and PSI / null-rate / online-offline skew checks.

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01WoKohZGjnRTr8S7PVXZYsJ"
gh repo create sn77mrk/insurance-feature-store --public --source=. --push \
  --description "Feast feature store for motor-insurance claim frequency: point-in-time training sets, online scoring API, drift monitoring (synthetic data)"
echo "Published: https://github.com/sn77mrk/insurance-feature-store"
