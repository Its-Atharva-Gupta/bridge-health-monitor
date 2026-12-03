#!/usr/bin/env bash
# The Pi's own Wi-Fi for visitors' phones. Needs no internet and no other network.
#   bash tools/hotspot.sh set NAME PASSWORD   use the name and password of an already printed QR code
#   bash tools/hotspot.sh on                  on now, and again by itself after every restart
#   bash tools/hotspot.sh off                 back to normal Wi-Fi (your phone's hotspot)
# While it is ON the Pi has no internet (Claude on the Pi stops working) and SSH goes through
# the Pi's Wi-Fi:  ssh atharva@10.42.0.1
set -e
cd "$(dirname "$0")/.."
PW=hotspot_password.txt
case "$1" in
  set)
    [ -n "$2" ] && [ "${#3}" -ge 8 ] && [ "${#3}" -le 63 ] || { echo "use: set NAME PASSWORD (password 8 to 63 characters)"; exit 1; }
    .venv/bin/python -c "import sys; from bridge_live import settings; settings.save(wifi_name=sys.argv[1])" "$2"
    rm -f $PW; (umask 077; printf '%s' "$3" > $PW)
    echo "Saved. Next: bash tools/hotspot.sh on. Restart the dashboard too, so its own QR codes match." ;;
  on)
    [ -s $PW ] || (umask 077; tr -dc 'a-hjkmnp-z2-9' </dev/urandom | head -c 10 > $PW || true)
    NAME=$(.venv/bin/python -c "from bridge_live import settings; print(settings.load()['wifi_name'])")
    sudo nmcli con delete bridge-hotspot >/dev/null 2>&1 || true
    sudo nmcli con add type wifi ifname wlan0 con-name bridge-hotspot ssid "$NAME" \
      connection.autoconnect yes connection.autoconnect-priority 100 \
      802-11-wireless.mode ap 802-11-wireless.band bg ipv4.method shared ipv4.addresses 10.42.0.1/24 \
      ipv6.method disabled wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.psk "$(cat $PW)" >/dev/null
    echo "Wi-Fi: $NAME   password: $(cat $PW)   page: http://10.42.0.1:8080"
    echo "Switching now. If you are on SSH over Wi-Fi, this connection will drop."
    sudo nmcli con up bridge-hotspot ;;
  off)
    sudo nmcli con modify bridge-hotspot connection.autoconnect no
    sudo nmcli con down bridge-hotspot || true
    echo "Off. The Pi joins a saved Wi-Fi if one is in range." ;;
  *) sed -n '2,8p' "$0" | cut -c3-; exit 1 ;;
esac
