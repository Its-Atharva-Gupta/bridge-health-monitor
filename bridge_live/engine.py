"""The brain: once a second, turn sensor data into a status.

Status levels: normal, warning, alarm, and "unknown" when the program cannot judge
(no model yet, a sensor offline, or someone is moving weights). Unknown is never shown
as normal.
"""
import threading
from collections import deque
from datetime import datetime

import numpy as np

from . import dsp, models, recording, settings
from .sources import SENSORS

SENSOR_NAMES = {"arduino": "Load cell and weather", "mpu_l": "Motion, left", "mpu_r": "Motion, right",
                "piezo": "Piezo discs"}


class Engine:
    def __init__(self, hub, cfg, outputs):
        self.hub, self.cfg, self.out = hub, cfg, outputs
        self.lock = threading.Lock()
        self.model = models.load_model() if not hub.simulated else None
        self.seismic = dsp.Seismic(cfg["seismic"])
        self.history = deque(maxlen=300)               # 5 minutes
        self.events = deque(maxlen=30)
        self.started = self.last_tick = self.hub.now()
        self.unusual_s = 0
        self.moving_until = 0.0
        self.shake = (0.0, 0.0)                        # (until, peak g)
        self.freq = None                               # (Hz, load, time)
        self.last_ring = 0.0
        self.recorder = None
        self.plan, self.plan_wait, self.training = [], None, False
        self.message = ""
        self.level = None
        self.state = {"level": "unknown", "title": "Starting", "reason": "Waiting for the first readings.",
                      "ready": False}

    # ------------------------------------------------------------ one second
    def measure(self, now):
        h, c = self.hub, self.cfg
        raw, spread = h.load_now()
        load = dsp.grams(raw, c["load_curve"])
        row = dict(time=datetime.now().isoformat(timespec="seconds"), load_raw=raw,
                   load_g=None if load is None else round(load, 1))
        for s in "lr":
            a = h.window(f"mpu_{s}", 1.0)
            t = dsp.tilt_deg(None if a is None else a.mean(0), c[f"tilt_{s}"])
            row[f"tilt_{s}_deg"] = None if t is None else round(t, 4)
            v = dsp.vib_mg(a)
            row[f"vib_{s}_mg"] = None if v is None else round(v, 3)
        ticks = h.ticks_since(self.last_tick)
        self.last_tick = now
        row["ticks"] = len(ticks) if h.ok("piezo") else None
        row["temp_c"], row["rh_pct"] = (h.temp, h.rh) if h.ok("arduino") else (None, None)
        swing = None if spread is None or load is None else abs(
            dsp.grams(raw + spread, c["load_curve"]) - load)
        for _, kind in ticks:
            self.event(f"Piezo heard a {kind} sound")
        return row, swing

    def tick(self, now=None):
        now = self.hub.now() if now is None else now
        row, swing = self.measure(now)
        self._listen(now, row)
        if self.recorder:
            self.recorder.add(row)
            if self.recorder.done:
                self._finish_recording()
        verdict = self.model.judge(row) if self.model else None

        loads = [r["load_g"] for r in list(self.history)[-3:] if r["load_g"] is not None]
        if row["load_g"] is not None and ((swing or 0) > 60 or (loads and abs(row["load_g"] - loads[0]) > 60)):
            self.moving_until = now + 3
        level, title, reason = self._decide(now, row, verdict)
        self.out.update(level if not (self.recorder or self.plan_wait) else "normal", now)
        if level != self.level:
            if self.level is not None:
                self.event(title)
            self.level = level
        self.history.append({k: row[k] for k in ("load_g", "tilt_l_deg", "tilt_r_deg")} | {"level": level})
        with self.lock:
            self.state = self._public(now, row, verdict, level, title, reason)

    def _listen(self, now, row):
        """Earthquake trigger and tap frequency."""
        left, right = self.hub.take_fresh()
        if left is not None and right is not None:
            n, step = min(len(left), len(right)), int(dsp.FS / 10)
            up = [(self.cfg[f"tilt_{q}"] or {"vertical": 2})["vertical"] for q in "lr"]
            for i in range(0, n - step + 1, step):
                on, pga = self.seismic.feed(left[i:i + step], right[i:i + step], up)
                if on:
                    if now > self.shake[0]:
                        self.event("Ground shaking detected")
                    self.shake = (now + 5, max(pga, self.shake[1] if now < self.shake[0] else 0))
        if now - self.last_ring > 2 and now > self.shake[0] and now > self.moving_until:
            a, b = self.hub.window("mpu_l", 2.5), self.hub.window("mpu_r", 2.5)
            if a is not None and b is not None and self.cfg["tilt_l"] and self.cfg["tilt_r"]:
                f = dsp.ring_frequency(a[:, self.cfg["tilt_l"]["vertical"]], b[:, self.cfg["tilt_r"]["vertical"]])
                if f:
                    self.freq, self.last_ring = (f, row["load_g"], now), now
                    self.event(f"Tap: the deck rang at {f:.1f} Hz")

    def _decide(self, now, row, verdict):
        c, load = self.cfg, row["load_g"]
        unusual = bool(verdict and verdict["anomaly"])
        settled = now > self.moving_until and now > self.shake[0] and now - self.last_ring > 3
        # While settling the count is held, not cleared, so nudging the deck cannot hide a problem.
        if settled:
            self.unusual_s = self.unusual_s + 1 if unusual else max(0, self.unusual_s - 2)
            self.unusual_s = min(self.unusual_s, c["anomaly_alarm_s"] + 4)

        if load is not None and load >= c["overload_alarm_g"]:
            return "alarm", "Overloaded", f"{load:.0f} g on the deck. The limit is {c['overload_alarm_g']} g."
        if now < self.shake[0]:
            pga = self.shake[1]
            if pga >= c["seismic"]["alarm_g"]:
                return "alarm", "Strong shaking", f"Both motion sensors feel it. Intensity {dsp.mmi(pga):.0f} of 10."
            if pga >= c["seismic"]["warn_g"]:
                return "warning", "Ground shaking", f"Both motion sensors feel it. Intensity {dsp.mmi(pga):.0f} of 10."
        if self.unusual_s >= c["anomaly_alarm_s"]:
            return "alarm", "Unusual response", self._why(row, verdict)
        if self.unusual_s >= c["anomaly_warn_s"]:
            return "warning", "Unusual response", self._why(row, verdict)
        if load is not None and load >= c["overload_warn_g"]:
            return "warning", "Near the load limit", f"{load:.0f} g on the deck. The limit is {c['overload_alarm_g']} g."

        missing = [SENSOR_NAMES[s] for s in SENSORS if self.hub.status(s) != "ok"]
        if missing:
            return "unknown", "Cannot judge", "No signal from: " + ", ".join(missing).lower() + "."
        if not (c["load_curve"] and c["tilt_l"] and c["tilt_r"]):
            return "unknown", "Not calibrated", "Calibrate the load cell and motion sensors first."
        if not self.model:
            return "unknown", "Not trained yet", "The models still have to learn the healthy bridge."
        if verdict is None:
            return "unknown", "Collecting data", "Waiting for a full second of readings."
        if load > self.model.info["max_load_g"] + 150:
            return "unknown", "Beyond training", f"The models only learned up to {self.model.info['max_load_g']:.0f} g."
        if not settled:
            return "unknown", "Settling", "Weight or vibration is changing. Judging again in a moment."
        return "normal", "Behaving normally", "The deck responds as it did when it was healthy."

    def _why(self, row, verdict):
        if not verdict:
            return "The last readings did not fit the healthy bridge."
        dl, dr = row["tilt_l_deg"] - verdict["expected_l"], row["tilt_r_deg"] - verdict["expected_r"]
        if max(abs(dl), abs(dr)) >= 3 * self.cfg["noise_floor"]["tilt_l"]:
            side, d = ("left", dl) if abs(dl) >= abs(dr) else ("right", dr)
            return f"The {side} side is {abs(d):.1f} degrees away from what {row['load_g']:.0f} g should cause."
        return f"{verdict['votes']} of 3 models say these readings do not fit the healthy bridge."

    def event(self, text):
        self.events.appendleft({"time": datetime.now().strftime("%H:%M:%S"), "text": text})

    def _public(self, now, row, verdict, level, title, reason):
        m, f = self.model, self.freq
        return {
            "ready": True, "simulated": self.hub.simulated, "level": level, "title": title, "reason": reason,
            "row": row, "span_mm": self.cfg["span_mm"], "limit_g": self.cfg["overload_alarm_g"],
            "verdict": verdict, "trained": m.info if m else None,
            "frequency": {"hz": round(f[0], 1), "load_g": f[1], "ago_s": int(now - f[2])} if f else None,
            "sensors": [{"id": s, "name": SENSOR_NAMES[s], "status": self.hub.status(s)} for s in SENSORS],
            "gate": ("closed" if self.out.gate_closed else "open")
                    if self.cfg["servo"]["gpio"] is not None or self.hub.simulated else "not set up",
            "events": list(self.events)[:8], "uptime_s": int(now - self.started), "message": self.message,
            "recording": self.recorder.progress() if self.recorder else None,
            "next_load_g": self.plan_wait, "loads_left": len(self.plan), "training": self.training}

    def snapshot(self):
        with self.lock:
            return self.state

    # ------------------------------------------------------------ training
    def _finish_recording(self, finished=True):
        r, self.recorder = self.recorder, None
        r.close(finished)
        self.message = f"Saved {r.n} seconds at {r.load_g} g."
        self.event(self.message)
        self.plan_wait = self.plan.pop(0) if self.plan and finished else None

    def command(self, text):
        """Commands from bridge_live.ctl or ~/bridge_tests/dash_cmd. Returns a reply."""
        word, *args = text.strip().split() or [""]
        if word == "plan":                             # plan [minutes] [0,2000,1000]
            if self.recorder:
                return "a recording is running; use 'stop' first"
            self.minutes = float(args[0]) if args else self.cfg["training_minutes"]
            self.plan = [int(x) for x in args[1].split(",")] if len(args) > 1 else list(self.cfg["training_loads_g"])
            self.plan_wait = self.plan.pop(0)
            return f"put {self.plan_wait} g on the centre mark, then send: next"
        if word == "next":
            if self.recorder or self.plan_wait is None:
                return "nothing is waiting"
            bad = [SENSOR_NAMES[s] for s in SENSORS if self.hub.status(s) != "ok"]
            if bad or not (self.cfg["load_curve"] and self.cfg["tilt_l"] and self.cfg["tilt_r"]):
                return "not recording: " + (("no signal from " + ", ".join(bad)) if bad else "calibrate first")
            g, self.plan_wait = self.plan_wait, None
            self.recorder = recording.Recorder(self.hub, self.cfg, g, self.minutes)
            return f"recording {g} g for {self.minutes:g} minutes. Do not touch the table."
        if word == "stop":
            self.plan, self.plan_wait = [], None
            if self.recorder:
                self._finish_recording(finished=False)
            return "stopped"
        if word in ("train", "learn"):
            if self.training:
                return "already training"
            self.training = True
            threading.Thread(target=self._train, daemon=True).start()
            return "training started, takes a minute or two"
        if word == "zero":
            return self._zero()
        if word == "selftest":
            self.out.test_until = self.hub.now() + 5
            self.event("Self test: buzzer and gate")
        elif word in ("mute", "unmute"):
            self.out.muted = word == "mute"
        elif word in ("gate_open", "gate_close", "gate_auto"):
            self.out.gate_mode = {"gate_open": "open", "gate_close": "closed", "gate_auto": "auto"}[word]
        else:
            return "commands: plan, next, stop, train, zero, selftest, mute, unmute, gate_open, gate_close, gate_auto"
        return "ok"

    def _zero(self):
        """Empty bridge only: shift the load curve and reset both tilt zeros."""
        raw, _ = self.hub.load_now()
        a = {s: self.hub.window(f"mpu_{s}", 3.0) for s in "lr"}
        c = self.cfg
        if raw is None or any(v is None for v in a.values()) or not (c["load_curve"] and c["tilt_l"] and c["tilt_r"]):
            return "not zeroed: a sensor is offline or not calibrated"
        shift = raw - float(np.interp(0, *zip(*sorted((g, r) for r, g in c["load_curve"]))))
        c["load_curve"] = [[r + shift, g] for r, g in c["load_curve"]]
        for s in "lr":
            c[f"tilt_{s}"]["zero"] = [float(x) for x in a[s].mean(0)]
        if not self.hub.simulated:
            settings.save(load_curve=c["load_curve"], tilt_l=c["tilt_l"], tilt_r=c["tilt_r"])
        self.event("Zeroed with an empty bridge")
        return "ok"

    def _train(self):
        try:
            df = recording.load_sessions(self.hub.simulated)
            if df.empty:
                raise ValueError("no recordings yet")
            d = models.Detector().fit(df, self.cfg["noise_floor"])
            if not self.hub.simulated:
                d.save()
            self.model, self.unusual_s = d, 0
            self.message = (f"Trained on {d.info['seconds']} seconds at {d.info['loads_g']} g. On healthy data the "
                            f"models had not seen, the vote was wrong {100 * d.info['false_vote_rate']:.1f}% of the time.")
        except Exception as e:
            self.message = f"Training failed: {e}"
        self.event(self.message)
        self.training = False
