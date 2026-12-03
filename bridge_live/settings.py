"""All settings in one place. Anything that depends on the wiring starts as None and is
filled in by tools/pinfinder.py or bridge_live.calibrate. None = "not set up yet": that
part is simply switched off and shown as "not set up" on the dashboards.

GPIO numbers are BCM numbers (GPIO26), not physical pin numbers (pin 37).
"""
import json
import os
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE = Path(os.environ.get("BRIDGE_SETTINGS", ROOT / "settings.json"))

DEFAULTS = {
    "span_mm": 480.0,

    # ---- wiring (None = find out with tools/pinfinder.py) ----
    "arduino": {"port": None, "baud": None,
                # where each value sits in the Arduino's line: a name ("load") or a column number (0)
                "load": None, "temp": None, "rh": None},
    "mpu_l": {"bus": None, "address": None},           # 1/4 span
    "mpu_r": {"bus": None, "address": None},           # 3/4 span (software I2C bus)
    "piezo": {"device": None, "samplerate": 48000},    # USB sound card name, e.g. "USB"
    "display": {"cs": None, "dc": None, "rst": None, "led": None,      # cs: 0 or 1 (CE0/CE1)
                "spi_hz": 32_000_000, "rotation": 90},
    "button": {"gpio": None, "dashboard_level": None},  # pin level that means "dashboard"
    "buzzer": {"gpio": None, "active_high": True},
    "servo": {"gpio": None, "open_us": None, "closed_us": None},

    # ---- calibration (None = run: python -m bridge_live.calibrate ...) ----
    "load_curve": None,                                # [[sensor value, grams], ...]
    "tilt_l": None, "tilt_r": None,                    # {"zero": [x,y,z], "axis": 0, "vertical": 2}

    # ---- training ----
    "training_loads_g": [0, 2000, 1000, 500, 1500, 0],
    "training_minutes": 10,
    "settle_seconds": 20,                              # ignored at the start of each recording
    # Smallest change worth reacting to, per feature. Stops the models from treating
    # sensor noise as damage. Three times the tilt value is about 1 degree.
    "noise_floor": {"tilt_l": 0.33, "tilt_r": 0.33, "vib_l": 0.25, "vib_r": 0.25, "ticks": 0.35},

    # ---- alarms ----
    "overload_warn_g": 1800, "overload_alarm_g": 2000,
    "anomaly_warn_s": 5, "anomaly_alarm_s": 15,        # how long the vote must last
    "seismic": {"sta_s": 0.5, "lta_s": 30.0, "on_ratio": 4.0, "min_s": 1.0,
                "warn_g": 0.014, "alarm_g": 0.092},    # MMI IV and VI (Wald et al. 1999)
    "gate_reopen_s": 10,

    "web_port": 8080,
    "wifi_name": "BridgeSHM",                          # the Pi's own hotspot (tools/hotspot.sh)
}


def load():
    cfg = deepcopy(DEFAULTS)
    if FILE.exists():
        for k, v in json.loads(FILE.read_text()).items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


def save(**changes):
    """Merge changes into settings.json. save(buzzer={"gpio": 26})"""
    cur = json.loads(FILE.read_text()) if FILE.exists() else {}
    for k, v in changes.items():
        if k not in DEFAULTS:
            raise KeyError(k)
        if isinstance(v, dict) and isinstance(cur.get(k), dict):
            cur[k].update(v)
        else:
            cur[k] = v
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, indent=2) + "\n")
    tmp.replace(FILE)                                  # never leaves a half-written file
