#!/bin/sh
# Install the web service on this Pi; existing audio services are independent.
set -eu
cd "$(dirname "$0")/.."
if [ "$(id -u)" -ne 0 ]; then
    echo "sudo ./script/install-web-service.sh を実行してください。" >&2
    exit 1
fi
if [ "$(pwd -P)" != /home/user/raspi-dsp ] || [ ! -x .venv/bin/python ]; then
    echo "/home/user/raspi-dsp にセットアップ済みの開発環境が必要です。" >&2
    exit 1
fi
install -m 0644 config/systemd/raspi-dsp-web.service /etc/systemd/system/raspi-dsp-web.service
systemctl daemon-reload
systemctl enable --now raspi-dsp-web.service
systemctl is-active raspi-dsp-web.service
