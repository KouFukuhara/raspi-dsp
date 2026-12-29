#!/bin/bash
# Configure an open Wi-Fi AP with NetworkManager connection sharing.
set -euo pipefail
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
export LC_ALL=C
name=raspidsp-local
device=wlan0
profile=(type wifi ifname "$device" con-name "$name" ssid raspidsp
    connection.autoconnect yes connection.autoconnect-priority 999
    802-11-wireless.mode ap 802-11-wireless.band bg 802-11-wireless.channel 6
    802-11-wireless.ap-isolation 0
    ipv4.method shared ipv4.addresses 10.42.0.1/24 ipv4.never-default yes
    ipv6.method auto)
if [[ ${1:-} == preview ]]; then
    exec nmcli --offline con add "${profile[@]}"
fi
if [[ $EUID != 0 ]]; then echo "Run sudo $0 [install|remove]" >&2; exit 1; fi
if [[ -n ${SSH_CONNECTION:-} ]]; then
    read -r peer _ _ _ <<<"$SSH_CONNECTION"
    if ip route get "$peer" | grep -qw "$device"; then
        echo 'Use Ethernet or a local terminal.' >&2
        exit 1
    fi
fi
if systemctl is-active --quiet raspidsp-ap.service; then
    echo 'Remove the old standalone AP service before enabling NetworkManager sharing.' >&2
    exit 1
fi
case ${1:-install} in
    install)
        for tool in iw dnsmasq nmcli; do command -v "$tool" >/dev/null; done
        [[ $(nmcli -g WIFI-PROPERTIES.AP dev show "$device") == yes ]]
        previous=$(nmcli -g GENERAL.CON-UUID dev show "$device")
        if [[ $(nmcli -g GENERAL.CONNECTION dev show "$device") == "$name" ]]; then
            nmcli -g 802-11-wireless.ssid,ipv4.method con show id "$name"
            exit 0
        fi
        if nmcli -g NAME con show | grep -Fx "$name" >/dev/null; then
            echo "Profile already exists. Inspect with nmcli con show $name" >&2
            exit 1
        fi
        if ip route show | grep '^10\.42\.0\.0/24' >/dev/null; then echo 'Subnet already in use' >&2; exit 1; fi
        rollback() {
            nmcli con delete id "$name" || true
            if [[ $previous =~ ^[a-f0-9-]{36}$ ]]; then nmcli con up uuid "$previous" || true; fi
        }
        nmcli con add "${profile[@]}"
        trap rollback ERR
        nmcli -w 45 con up id "$name" ifname "$device"
        iw dev "$device" info | grep -q 'type AP'
        ip -4 -o addr show dev "$device" | grep -F '10.42.0.1/24' >/dev/null
        trap - ERR
        echo 'Open Wi-Fi: raspidsp   Web: http://10.42.0.1:8765/'
        ;;
    remove)
        [[ $(nmcli -g 802-11-wireless.ssid con show id "$name") == raspidsp ]]
        nmcli con delete id "$name"
        nmcli device connect "$device"
        ;;
    *) echo "Usage: $0 [preview|install|remove]" >&2; exit 2 ;;
esac
