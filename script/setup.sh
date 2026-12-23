#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
set -e
RASP_DRC_PYTHON=${RASP_DRC_PYTHON:-python3}
if [ ! -x .venv/bin/python ]; then
    "$RASP_DRC_PYTHON" -c 'import sys; assert sys.version_info >= (3,12), "Python 3.12 or newer is required"'
    "$RASP_DRC_PYTHON" -m venv .venv
fi
.venv/bin/python -c 'import sys; assert sys.version_info >= (3,12), "Python 3.12 or newer is required"'
if [ "$#" -eq 0 ] && [ -d .wheelhouse ]; then
    set -- --no-index --find-links .wheelhouse
fi
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt "$@"
.venv/bin/python -m pip check
echo "セットアップ完了。./script/start.sh を実行してください。"
