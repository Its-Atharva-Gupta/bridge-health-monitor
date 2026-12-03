#!/usr/bin/env bash
# Starts the dashboard automatically at every boot. Run once on the Pi:  bash tools/install_service.sh
set -e
APP=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p ~/bridge_tests
sudo tee /etc/systemd/system/bridge-dashboard.service >/dev/null <<UNIT
[Unit]
Description=Bridge Health Monitor dashboard
After=network.target

[Service]
User=$USER
Environment=LG_WD=/tmp
WorkingDirectory=$APP
ExecStart=$APP/.venv/bin/python -m bridge_live
Restart=always
RestartSec=3
KillMode=process

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now bridge-dashboard
sleep 8
systemctl --no-pager -n 12 status bridge-dashboard
