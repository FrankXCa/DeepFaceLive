#!/bin/sh
set -e
cd "$(dirname "$0")"

if [ -z "${VIRTUAL_ENV:-}" ] && [ -x .venv-linux/bin/python3 ]; then
    PATH="$PWD/.venv-linux/bin:$PATH"
fi
export PATH="$PWD/.local/ffmpeg:$PATH"
exec "${DFL_PYTHON:-python3}" -B -s main.py run DeepFaceLive --launcher "$@"
