#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
exec .venv/bin/python -m script.raspi_drc.power_sequence "$@"
