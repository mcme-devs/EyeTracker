#!/usr/bin/env bash
# Linux launcher: runs the app with the project's virtual environment.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
if [[ ! -x .venv/bin/python ]]; then
    echo "Sanal ortam bulunamadi. Once calistirin: uv sync" >&2
    exit 1
fi
exec .venv/bin/python run.py "$@"
