#!/bin/bash
# Apply boot/shutdown settings without changing the active DSP configuration.
set -euo pipefail

project=/home/user/raspi-dsp
boot=/boot/firmware
backup_root=/var/backups/raspi-dsp-car-boot
units=(open-drc-calibration.service open-drc-web.service open-drc-gui.service apt-daily.timer apt-daily-upgrade.timer rpi-eeprom-update.service)
files=(
    /boot/firmware/initramfs_2712
    /boot/firmware/cmdline.txt
    /etc/cloud/cloud-init.disabled
    /etc/systemd/system/NetworkManager-wait-online.service.d/90-raspi-dsp-fastboot.conf
    /etc/systemd/system/open-drc-dsp.service.d/99-z-raspi-dsp-fastboot.conf
    /etc/systemd/system/raspi-dsp-web.service.d/90-raspi-dsp-fastboot.conf
    /etc/systemd/system/shairport-sync.service.d/90-raspi-dsp-fastboot.conf
)

if [[ $(id -u) != 0 ]]; then
    echo "管理者として sudo ./script/optimize-car-boot.sh を実行してください。" >&2
    exit 1
fi
if [[ ! -d "$project" || ! -x "$project/.venv/bin/python" || ! -f "$boot/initramfs_2712" ]]; then
    echo "このスクリプトは現在の Raspberry Pi 5 DSP 環境向けです。" >&2
    exit 1
fi

restore_configuration() {
    local backup=$1 path unit state
    for path in "${files[@]}"; do
        if [[ -e "$backup$path" ]]; then
            mkdir -p "$(dirname "$path")"
            cp -p "$backup$path" "$path"
        else
            rm -f -- "$path"
        fi
    done
    systemctl daemon-reload
    while read -r unit state; do
        case "$state" in
            enabled) systemctl enable "$unit" ;;
            disabled) systemctl disable "$unit" ;;
        esac
    done < "$backup/units.txt"
    sync
}

if [[ ${1:-} == --restore ]]; then
    backup=$(realpath -e "${2:-/nonexistent}" 2>/dev/null || true)
    if [[ "$backup" != "$backup_root/"* || ! -f "$backup/units.txt" || ! -f "$backup/boot/firmware/initramfs_2712" ]]; then
        echo "復元先のバックアップディレクトリを指定してください。" >&2
        exit 1
    fi
    restore_configuration "$backup"
    echo "設定を復元しました。次回の正常再起動で反映されます。"
    exit 0
fi
if [[ $# != 0 ]]; then
    echo "使用方法: sudo $0 [--restore バックアップディレクトリ]" >&2
    exit 1
fi

if ! systemctl is-active --quiet open-drc-dsp.service ||
   ! systemctl is-active --quiet raspi-dsp-web.service; then
    echo "DSPまたはWebサービスが稼働していないため適用を中止します。" >&2
    exit 1
fi
if [[ -f "$project/runs/hat_measurement/active.json" || -f "$project/runs/usb_filter_trials/active.json" ]]; then
    echo "測定または試験適用中のため設定変更を中止します。" >&2
    exit 1
fi
version=$(uname -r)
if [[ ! -d "/lib/modules/$version" || ! -f "$boot/kernel_2712.img" ]] ||
   ! grep -qx 'auto_initramfs=1' "$boot/config.txt"; then
    echo "現在のカーネルまたはブート構成を確認できません。" >&2
    exit 1
fi

# Build before modifying any system settings. Retain the root filesystem check.
work=$(mktemp -d /var/tmp/raspi-dsp-boot.XXXXXX)
backup=
changed=false
cleanup() {
    local status=$?
    trap - EXIT
    if [[ "$status" != 0 && "$changed" == true && -n "$backup" ]]; then
        echo "処理失敗: 保存済み設定の復元を試みます。" >&2
        restore_configuration "$backup" || echo "復元を確認してください: $backup" >&2
    fi
    rm -rf -- "$work"
    exit "$status"
}
trap cleanup EXIT
echo "現在のカーネル $version に一致する初期RAMディスクを生成します。"
TMPDIR="$work" mkinitramfs -o "$work/initramfs_2712" "$version"
lsinitramfs "$work/initramfs_2712" > "$work/contents"
grep -Fq "lib/modules/$version/" "$work/contents"
grep -Eq '(^|/)scripts/local$' "$work/contents"
grep -Eq '(^|/)fsck.ext4$' "$work/contents"
mapfile -t image_versions < <(sed -n 's|^\(usr/\)\?lib/modules/\([^/]*\)/.*|\2|p' "$work/contents" | sort -u)
if [[ "${#image_versions[@]}" != 1 || "${image_versions[0]}" != "$version" ]]; then
    echo "生成画像に異なるカーネルのモジュールが含まれています。" >&2
    exit 1
fi

backup="$backup_root/$(date +%Y%m%d-%H%M%S)"
install -d -m 700 "$backup"
for path in "${files[@]}"; do
    if [[ -e "$path" ]]; then
        mkdir -p "$(dirname "$backup$path")"
        cp -p "$path" "$backup$path"
    fi
done
for unit in "${units[@]}"; do
    state=$(systemctl is-enabled "$unit" 2>/dev/null || true)
    printf '%s %s\n' "$unit" "$state" >> "$backup/units.txt"
done
systemd-analyze time > "$backup/boot-time-before.txt" 2>&1 || true
changed=true

# Keep a recovery copy accessible even if the SD card is read from another PC.
if [[ ! -f "$boot/initramfs_2712.raspi-dsp-original" ]]; then
    cp -p "$boot/initramfs_2712" "$boot/initramfs_2712.raspi-dsp-original"
fi
install -m 0644 "$work/initramfs_2712" "$boot/initramfs_2712.new"
sync "$boot/initramfs_2712.new"
mv -f "$boot/initramfs_2712.new" "$boot/initramfs_2712"

# No disk hibernation is configured. Keep rootwait and filesystem checks intact.
if awk 'NR>1 && $1 !~ /^\/dev\/zram/ {exit 1}' /proc/swaps &&
   ! grep -qw noresume "$boot/cmdline.txt"; then
    sed -i '1s/$/ noresume/' "$boot/cmdline.txt"
fi

# Only obsolete/failing services and automatic update timers are disabled.
systemctl disable --now open-drc-calibration.service open-drc-web.service
systemctl disable open-drc-gui.service
systemctl disable --now apt-daily.timer apt-daily-upgrade.timer
systemctl disable rpi-eeprom-update.service

# Provisioning is complete and persistent NetworkManager profiles already exist.
# If that cannot be established, leave cloud-init enabled.
cloud_status=$(cloud-init status 2>/dev/null || true)
if grep -q '^status: done' <<< "$cloud_status" &&
   find /etc/NetworkManager/system-connections -maxdepth 1 -type f -name '*.nmconnection' -print -quit | grep -q .; then
    touch /etc/cloud/cloud-init.disabled
fi

write_dropin() {
    local path=$1
    install -d "$(dirname "$path")"
    cat > "$path"
}
write_dropin /etc/systemd/system/NetworkManager-wait-online.service.d/90-raspi-dsp-fastboot.conf <<'CONF'
[Service]
Environment=NM_ONLINE_TIMEOUT=3
CONF
write_dropin /etc/systemd/system/open-drc-dsp.service.d/99-z-raspi-dsp-fastboot.conf <<'CONF'
[Service]
ExecStop=
ExecStop=/bin/sh /home/user/raspi-dsp/script/power-sequence.sh stop
Environment=OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
TimeoutStopSec=10
CONF
write_dropin /etc/systemd/system/raspi-dsp-web.service.d/90-raspi-dsp-fastboot.conf <<'CONF'
[Unit]
After=open-drc-dsp.service
[Service]
KillMode=mixed
TimeoutStopSec=20
CONF
write_dropin /etc/systemd/system/shairport-sync.service.d/90-raspi-dsp-fastboot.conf <<'CONF'
[Service]
TimeoutStopSec=10
CONF
systemctl daemon-reload
systemctl is-active --quiet open-drc-dsp.service
systemctl is-active --quiet raspi-dsp-web.service
systemctl show open-drc-dsp.service -p ExecStop -p TimeoutStopUSec
sync
echo "適用完了。DSPとWebサービスは継続稼働しています。再起動は行っていません。"
echo "バックアップ: $backup"
echo "正常再起動後に systemd-analyze time で計測してください。"
echo "復元: sudo $project/script/optimize-car-boot.sh --restore $backup"
