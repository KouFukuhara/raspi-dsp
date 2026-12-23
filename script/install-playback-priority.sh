#!/bin/bash
# Configure audio-first startup without disturbing currently running audio.
set -euo pipefail
project=/home/user/raspi-dsp
backup_root=/var/backups/raspi-dsp-playback-priority
unit=/etc/systemd/system/raspi-dsp-audio-boot.service
dropin=/etc/systemd/system/raspi-dsp-web.service.d/95-playback-priority.conf
cloud_marker=/etc/cloud/cloud-init.disabled

if [[ $(id -u) != 0 ]]; then
    echo "管理者として sudo ./script/install-playback-priority.sh を実行してください。" >&2
    exit 1
fi

if [[ ${1:-} == --restore ]]; then
    backup=$(realpath -e "${2:-/nonexistent}" 2>/dev/null || true)
    if [[ "$backup" != "$backup_root/"* || ! -f "$backup/state" ]]; then
        echo "復元先のバックアップを指定してください。" >&2
        exit 1
    fi
    systemctl disable raspi-dsp-audio-boot.service
    for path in "$unit" "$dropin" "$cloud_marker"; do
        if [[ -f "$backup$path" ]]; then
            mkdir -p "$(dirname "$path")"
            cp -p "$backup$path" "$path"
        else
            rm -f -- "$path"
        fi
    done
    systemctl daemon-reload
    if grep -qx enabled "$backup/state"; then
        systemctl enable raspi-dsp-audio-boot.service
    fi
    echo "復元しました。次回起動時に反映されます。"
    exit 0
fi

if [[ $# != 0 ]]; then
    echo "使用方法: sudo $0 [--restore バックアップディレクトリ]" >&2
    exit 1
fi

if ! systemctl is-active --quiet open-drc-dsp.service ||
   ! systemctl is-active --quiet raspi-dsp-web.service ||
   [[ -f "$project/runs/hat_measurement/active.json" || -f "$project/runs/usb_filter_trials/active.json" ]]; then
    echo "DSP/Webの稼働状態または測定状態を確認してください。" >&2
    exit 1
fi

backup="$backup_root/$(date +%Y%m%d-%H%M%S)"
install -d -m 700 "$backup"
for path in "$unit" "$dropin" "$cloud_marker"; do
    if [[ -f "$path" ]]; then
        mkdir -p "$(dirname "$backup$path")"
        cp -p "$path" "$backup$path"
    fi
done
systemctl is-enabled raspi-dsp-audio-boot.service > "$backup/state" 2>/dev/null || true
install -m 644 "$project/config/systemd/raspi-dsp-audio-boot.service" "$unit"
install -d "$(dirname "$dropin")"
cat > "$dropin" <<'CONF'
[Unit]
Wants=raspi-dsp-audio-boot.service
After=raspi-dsp-audio-boot.service

[Service]
Nice=5
CONF

# The active Ethernet/Wi-Fi profiles are persisted by Netplan or NetworkManager.
# Only disable completed cloud provisioning when every active non-loopback
# connection has a corresponding persistent configuration file.
cloud_status=$(cloud-init status 2>/dev/null || true)
if grep -q '^status: done' <<< "$cloud_status"; then
    persist=true
    seen=false
    while IFS=: read -r uuid type device; do
        [[ "$type" == loopback ]] && continue
        [[ -z "$uuid" ]] && continue
        seen=true
        if [[ ! -f "/etc/netplan/90-NM-$uuid.yaml" ]] &&
           ! grep -l -F "uuid=$uuid" /etc/NetworkManager/system-connections/*.nmconnection >/dev/null 2>&1; then
            persist=false
        fi
    done < <(nmcli -t -f UUID,TYPE,DEVICE connection show --active)
    if [[ "$seen" == true && "$persist" == true ]]; then
        touch "$cloud_marker"
        echo "永続ネットワーク設定を確認し、初期プロビジョニングの自動起動を停止しました。"
    fi
fi

systemctl daemon-reload
systemctl enable raspi-dsp-audio-boot.service
systemctl is-active --quiet open-drc-dsp.service
systemctl is-active --quiet raspi-dsp-web.service
sync
echo "音楽優先の起動設定を保存しました。現在の再生・DSP構成は変更していません。"
echo "次回の正常再起動時に反映されます。バックアップ: $backup"
echo "復元: sudo $project/script/install-playback-priority.sh --restore $backup"
