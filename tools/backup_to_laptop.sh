#!/usr/bin/env bash
# Run ON THE LAPTOP: copies settings, recordings and the trained model off the Pi.
#   bash tools/backup_to_laptop.sh [address]
set -e
PI=${1:-raspberrypi.local}
DEST=$HOME/bridge-project/pi_backup/$(date +%Y%m%d-%H%M)
mkdir -p "$DEST"
rsync -a --exclude .venv --exclude __pycache__ -e "ssh -i $HOME/.ssh/id_bridge_pi" "atharva@$PI:/opt/bridge-monitor/" "$DEST/"
du -sh "$DEST"
