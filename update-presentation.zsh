#!/usr/bin/env zsh
set -euo pipefail

REPO_DIR="${0:A:h}"
cd "$REPO_DIR"

MSG="${1:-Update presentation ($(date '+%Y-%m-%d %H:%M'))}"

echo "Rebuilding WASM presentation..."
"$REPO_DIR/.venv/bin/python" "$REPO_DIR/build_wasm.py"

git add -A

if git diff --cached --quiet; then
  echo "No changes to commit."
  exit 0
fi

git commit -m "$MSG"
git pull --rebase origin main
git push origin main

echo "Pushed to GitHub! Live site (updates in ~1-2 min): https://1red6ox1.github.io/sam/"
