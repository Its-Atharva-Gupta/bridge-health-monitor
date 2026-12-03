"""Training recordings. Each session is a folder in data/live/sessions:
  rows.csv    one row per second (what the models learn from)
  mpu_l.i16, mpu_r.i16   every raw motion sample, so features can be recomputed later
  meta.json   load, date, settings that mattered
"""
import json
import time
from datetime import datetime

import pandas as pd

from . import settings

SESSIONS = settings.ROOT / "data" / "live" / "sessions"


class Recorder:
    """Records one session at one known load. The engine calls add() once a second."""

    def __init__(self, hub, cfg, load_g, minutes):
        self.hub, self.load_g = hub, int(load_g)
        self.settle, self.length = cfg["settle_seconds"], minutes * 60
        self.dir = SESSIONS / f"{datetime.now():%Y%m%d-%H%M%S}_{self.load_g}g"
        self.dir.mkdir(parents=True)
        self.t0 = self.hub.now()
        self.n = self.skipped = 0
        self.csv = None
        self.raw = {}
        self.meta = dict(load_g=self.load_g, started=datetime.now().isoformat(timespec="seconds"),
                         minutes=minutes, simulated=hub.simulated, fs_hz=500, counts_per_g=16384,
                         load_curve=cfg["load_curve"], tilt_l=cfg["tilt_l"], tilt_r=cfg["tilt_r"])

    @property
    def elapsed(self):
        return self.hub.now() - self.t0 - self.settle

    @property
    def done(self):
        return self.elapsed >= self.length

    def add(self, row):
        if self.elapsed < 0:
            return
        if self.csv is None:
            self.raw = {n: open(self.dir / f"{n}.i16", "wb") for n in ("mpu_l", "mpu_r")}
            self.hub.raw_sink = lambda name, block: self.raw[name].write(block.tobytes())
            self.csv = open(self.dir / "rows.csv", "w")
            self.csv.write(",".join(row) + "\n")
        self.csv.write(",".join("" if v is None else str(v) for v in row.values()) + "\n")
        self.csv.flush()                               # a power cut loses one second, not the session
        self.n += 1

    def close(self, finished):
        self.hub.raw_sink = None
        time.sleep(0.1)
        for f in [self.csv, *self.raw.values()]:
            if f:
                f.close()
        self.meta.update(finished=finished, rows=self.n)
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2))

    def progress(self):
        e = self.elapsed
        return {"load_g": self.load_g, "settling": e < 0, "done_s": max(0, int(e)), "total_s": int(self.length),
                "left_s": int(self.length - e) if e >= 0 else int(self.length - e)}


def load_sessions(simulated):
    """All sessions as one table. Simulated and real recordings are never mixed."""
    out = []
    for d in sorted(SESSIONS.glob("*/")):
        if not (d / "meta.json").exists() or not (d / "rows.csv").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        if bool(meta["simulated"]) != simulated:
            continue
        df = pd.read_csv(d / "rows.csv")
        if len(df):
            out.append(df.assign(session=d.name, session_load=meta["load_g"]))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
