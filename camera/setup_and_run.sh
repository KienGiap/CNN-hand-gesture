#!/bin/bash
# setup_and_run.sh — install deps then launch Square Camera

set -e

echo ""
echo "  ■  Square Camera — Setup"
echo "  ─────────────────────────────────"

# check Python 3
if ! command -v python3 &>/dev/null; then
    echo "  ✗  Python 3 not found. Install via: brew install python"
    exit 1
fi

PY=$(python3 --version 2>&1)
echo "  ✓  $PY"

# install pip packages
echo "  →  Installing dependencies…"
pip3 install --quiet --upgrade opencv-python pillow

echo "  ✓  Dependencies ready"
echo ""

# macOS camera permission reminder
echo "  ℹ   If the camera doesn't open, go to:"
echo "      System Settings → Privacy & Security → Camera"
echo "      and allow Terminal (or your IDE) access."
echo ""

# launch app
echo "  →  Launching…"
python3 "$(dirname "$0")/camera_app.py"
