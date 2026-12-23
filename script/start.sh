#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
if [ ! -x .venv/bin/python ]; then
    echo "先に ./script/setup.sh を実行してください。"
    exit 1
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ -n "${INVOCATION_ID:-}" ]; then
    .venv/bin/python -m script.raspi_drc.power_sequence hat-boot || echo "DSP起動確認に失敗しました。Webで状態を確認してください。" >&2
fi
exec .venv/bin/python -m script.raspi_drc.server "$@"
