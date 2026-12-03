#!/usr/bin/env bash
# The Pi's own Wi-Fi for visitors' phones.   bash tools/hotspot.sh on | off
# While it is ON the Pi leaves your phone's hotspot, so SSH must go through the Pi's Wi-Fi:
#   ssh atharva@10.42.0.1
set -e
cd "$(dirname "$0")/.."
NAME=$(.venv/bin/python -c "from bridge_live import settings; print(settings.load()['wifi_name'])")
case "$1" in
  on)
    [ -s hotspot_password.txt ] || (umask 077; tr -dc 'a-hjkmnp-z2-9' </dev/urandom | head -c 10 > hotspot_password.txt || true)
    sudo nmcli con delete bridge-hotspot >/dev/null 2>&1 || true
    sudo nmcli con add type wifi ifname wlan0 con-name bridge-hotspot autoconnect no ssid "$NAME" \
      802-11-wireless.mode ap 802-11-wireless.band bg ipv4.method shared ipv4.addresses 10.42.0.1/24 \
      wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.psk "$(cat hotspot_password.txt)" >/dev/null
    sudo touch /run/bridge-hotspot
    echo "Wi-Fi: $NAME   password: $(cat hotspot_password.txt)   page: http://10.42.0.1:8080"
    echo "Switching now. If you are on SSH over Wi-Fi, this connection will drop."
    sudo nmcli con up bridge-hotspot || { sudo rm -f /run/bridge-hotspot; exit 1; } ;;
  off)
    sudo rm -f /run/bridge-hotspot
    sudo nmcli con down bridge-hotspot ;;
  *) echo "use: bash tools/hotspot.sh on | off"; exit 1 ;;
esac
