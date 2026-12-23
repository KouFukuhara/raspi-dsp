#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
if [ ! -x .venv/bin/python ]; then
    echo "先に ./script/setup.sh を実行してください。"
    exit 1
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if command -v node >/dev/null 2>&1; then
    node --check web/app.js || exit 1
fi
exec .venv/bin/python -m unittest discover -s tests -v "$@"
