# At school, in this order

All commands run on the Pi, in `/opt/bridge-monitor`. Short name for Python: `P=.venv/bin/python`

1. **Back up the Arduino before anything else** (only reads the chip):
   `ls /dev/serial/by-id/` then
   `avrdude -p m328p -c arduino -b 115200 -P /dev/serial/by-id/NAME -U flash:r:arduino_flash.hex:i -U eeprom:r:arduino_eeprom.hex:i`
2. **Find the connections**
   - `$P tools/pinfinder.py scan`, then `$P tools/pinfinder.py arduino load=0 temp=1 rh=2` (numbers as shown by scan)
   - `$P tools/pinfinder.py button`, `buzzer`, `servo`
   - `$P tools/pinfinder.py i2c2` then `sudo reboot`
   - `$P tools/pinfinder.py display`
   - `$P tools/pinfinder.py show`
3. **Calibrate** (bridge empty to begin with)
   - `$P -m bridge_live.calibrate motion`
   - `$P -m bridge_live.calibrate load 0,500,1000,1500,2000`
4. **Start the dashboard, now and at every boot:** `bash tools/install_service.sh`
5. **Record the healthy bridge**
   - `$P -m bridge_live.ctl plan` (10 minutes each at 0, 2000, 1000, 500, 1500, 0 g: about 65 minutes)
   - Short on time: `$P -m bridge_live.ctl plan 4 0,2000,1000,0`
   - Put on the weight the screen asks for, then `$P -m bridge_live.ctl next`. Repeat.
   - Buzzer and gate stay quiet while recording.
6. **Train:** `$P -m bridge_live.ctl train`
7. **Visitors' phones, no internet needed. Do this LAST:** Claude on the Pi needs internet and stops while it is on.
   - Already printed a QR code? `bash tools/hotspot.sh set NAME PASSWORD` with what the code contains
   - `bash tools/hotspot.sh on`, then `sudo systemctl restart bridge-dashboard`. It comes back by itself after a power cut.
   - Test with a phone that has mobile data OFF: scan the Wi-Fi code, then the page code
   - `bash tools/hotspot.sh off` when you need internet again
8. **Back up, on the laptop:** `bash tools/backup_to_laptop.sh`

Other commands: `$P -m bridge_live.ctl zero | selftest | mute | unmute | gate_open | gate_close | gate_auto | stop`
The pitch guide's `echo zero > ~/bridge_tests/dash_cmd` style works too.

Try it without hardware: `$P -m bridge_live --fake` and open http://localhost:8080
