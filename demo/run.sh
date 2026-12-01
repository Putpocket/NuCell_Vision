#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
WEB=${NUCELL_WEB_PYTHON:-../.venv-demo/bin/python}
exec "$WEB" -m uvicorn app:app --host 127.0.0.1 --port "${PORT:-8000}" --workers 1
