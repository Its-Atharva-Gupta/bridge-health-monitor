"""Reads the sensors in background threads. Hub = real hardware, FakeHub = simulated
bridge for testing on a laptop. Both look the same to the rest of the program.

A sensor that fails is marked offline and retried every 2 seconds; it never stops the rest.
"""
import json
import math
import re
import threading
import time
from collections import deque

import numpy as np

from .dsp import FS, tick_kind

SENSORS = ["arduino", "mpu_l", "mpu_r", "piezo"]
STALE_S = {"arduino": 3.0, "mpu_l": 1.0, "mpu_r": 1.0, "piezo": 1.5}


class BaseHub:
    simulated = False

    def now(self):
        return time.monotonic()

    def __init__(self, cfg):
        self.cfg = cfg
        # The display's fast SPI signals disturb the I2C wires, so display and sensors take turns.
        self.bus_lock = threading.Lock()
        self.data_lock = threading.Lock()
        self.acc = {"mpu_l": deque(maxlen=int(6 * FS)), "mpu_r": deque(maxlen=int(6 * FS))}
        self.fresh = {"mpu_l": [], "mpu_r": []}        # blocks not yet seen by the seismic trigger
        self.seen = {}
        self.error = {}
        self.load_raw = self.temp = self.rh = None
        self.arduino_line = ""
        self.loads = deque(maxlen=50)                  # (time, raw load), about 5 s
        self.ticks = deque(maxlen=500)                 # (time, kind)
        self.raw_sink = None                           # called with (sensor, int16 block) when recording
        self.running = True

    def _got_acc(self, name, counts):
        g = counts.astype(float) / 16384.0
        with self.data_lock:
            self.acc[name].extend(g)
            self.fresh[name].append(g)
            del self.fresh[name][:-100]
            self.seen[name] = self.now()
            sink = self.raw_sink
        if sink:
            sink(name, counts)

    def _got_arduino(self, load, temp, rh):
        with self.data_lock:
            now = self.now()
            self.seen["arduino"] = now
            if load is not None:
                self.load_raw = load
                self.loads.append((now, load))
            self.temp = temp if temp is not None else self.temp
            self.rh = rh if rh is not None else self.rh

    def window(self, name, seconds):
        n = int(seconds * FS)
        with self.data_lock:
            if not self.ok(name) or len(self.acc[name]) < n:
                return None
            buf = self.acc[name]
            return np.array([buf[i] for i in range(len(buf) - n, len(buf))])

    def take_fresh(self):
        with self.data_lock:
            out = [np.concatenate(self.fresh[n]) if self.fresh[n] else None for n in ("mpu_l", "mpu_r")]
            self.fresh = {"mpu_l": [], "mpu_r": []}
        return out

    def load_now(self, seconds=1.0):
        """(median raw load, spread) over the last second, or (None, None)."""
        with self.data_lock:
            now = self.now()
            v = [x for t, x in self.loads if now - t <= seconds]
            if not v or not self.ok("arduino"):
                return None, None
            return float(np.median(v)), float(np.ptp(v))

    def ticks_since(self, t0):
        with self.data_lock:
            return [(t, k) for t, k in self.ticks if t > t0]

    def configured(self, name):
        c = self.cfg[name]
        return {"arduino": lambda: c["port"] and c["baud"] and c["load"] is not None,
                "piezo": lambda: c["device"]}.get(name, lambda: c["bus"] is not None and c["address"])()

    def ok(self, name):
        return self.now() - self.seen.get(name, -1e9) < STALE_S[name]

    def status(self, name):
        if not self.simulated and not self.configured(name):
            return "not set up"
        return "ok" if self.ok(name) else "offline"

    def stop(self):
        self.running = False


# ------------------------------------------------------------------ Arduino line
def parse_line(line):
    """Understands JSON, name=value / name:value pairs, or plain columns of numbers.

    The Arduino's own program survived, but its line format was lost, so this accepts the
    usual ones. Returns a dict; plain columns get the keys 0, 1, 2...
    """
    line = line.strip()
    if line.startswith("{"):
        try:
            return {str(k).lower(): float(v) for k, v in json.loads(line).items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)}
        except ValueError:
            return {}
    num = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
    pairs = re.findall(rf"([A-Za-z_]\w*)\s*[=:]\s*({num})", line)
    if pairs:
        return {k.lower(): float(v) for k, v in pairs}
    out = {}
    for i, part in enumerate(re.split(r"[,;\s]+", line)):
        if re.fullmatch(num, part):
            out[i] = float(part)
    return out


def pick(values, key):
    if key is None:
        return None
    return values.get(key.lower() if isinstance(key, str) else key)


# ------------------------------------------------------------------ motion sensor
class LiveMPU:
    """MPU6050 or MPU6500 clone, 500 samples/s through the chip's own buffer.

    CONFIG must be 1, not 0: with 0 the clones ignore the sample-rate divider and
    flood the buffer at thousands of samples per second.
    """

    def __init__(self, bus, address):
        self.bus, self.addr = bus, address
        w = lambda reg, v: bus.write_byte_data(address, reg, v)
        w(0x6B, 0x80); time.sleep(0.1)                 # reset
        w(0x6B, 0x01); time.sleep(0.02)                # wake
        w(0x1A, 0x01)                                  # filter on: 1 kHz internal rate
        w(0x19, 0x01)                                  # divide by 2: 500 Hz
        w(0x1C, 0x00)                                  # +/-2 g
        w(0x1D, 0x01)                                  # MPU6500 accel filter (harmless on a 6050)
        time.sleep(0.02)
        self.restart()

    def restart(self):
        w = lambda reg, v: self.bus.write_byte_data(self.addr, reg, v)
        w(0x23, 0x00); w(0x6A, 0x04); time.sleep(0.002)
        w(0x23, 0x08); w(0x6A, 0x40)

    def drain(self):
        """New samples as an (n, 3) int16 array (may be empty)."""
        from smbus2 import i2c_msg
        hi, lo = self.bus.read_i2c_block_data(self.addr, 0x72, 2)
        count = ((hi & 0x1F) << 8) | lo
        if count >= 500:                               # nearly full: samples may be torn, start clean
            self.restart()
            return np.empty((0, 3), np.int16)
        count -= count % 6
        data = b""
        while count > 0:
            n = min(count, 120)
            r = i2c_msg.read(self.addr, n)
            self.bus.i2c_rdwr(i2c_msg.write(self.addr, [0x74]), r)
            data += bytes(r)
            count -= n
        return np.frombuffer(data, ">i2").reshape(-1, 3).astype(np.int16)


# ------------------------------------------------------------------ piezo ticks
class TickFinder:
    """Finds sudden short sounds well above the background noise."""

    def __init__(self, fs, ratio=8.0):
        from scipy.signal import butter, sosfilt_zi
        self.fs, self.ratio = fs, ratio
        self.sos = butter(2, 800, "highpass", fs=fs, output="sos")
        self.zi = sosfilt_zi(self.sos) * 0
        self.noise, self.dead, self.blocks = None, 0, 0

    def feed(self, x):
        from scipy.signal import sosfilt
        y, self.zi = sosfilt(self.sos, x, zi=self.zi)
        out, n = [], int(0.005 * self.fs)
        for i in range(0, len(y) - n + 1, n):
            b = y[i:i + n]
            peak = float(np.max(np.abs(b)))
            self.blocks += 1
            if self.noise is None:
                self.noise = peak
            hit = self.blocks > 200 and peak > max(self.ratio * self.noise, 1e-4)
            if hit and self.dead == 0:
                out.append(tick_kind(y[i:i + 4 * n], self.fs))
                self.dead = 20                         # ignore the next 0.1 s: same event
            elif not hit:
                self.noise += 0.01 * (peak - self.noise)
            self.dead = max(0, self.dead - 1)
        return out


# ------------------------------------------------------------------ real hardware
class Hub(BaseHub):
    def start(self):
        jobs = {"arduino": self._arduino, "piezo": self._piezo,
                "mpu_l": lambda: self._mpu("mpu_l"), "mpu_r": lambda: self._mpu("mpu_r")}
        for name, job in jobs.items():
            if self.configured(name):
                threading.Thread(target=self._keep_alive, args=(name, job), daemon=True).start()

    def _keep_alive(self, name, job):
        while self.running:
            try:
                job()
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                if self.error.get(name) != msg:
                    print(f"{name}: {msg} (retrying)", flush=True)
                self.error[name] = msg
            time.sleep(2)

    def _arduino(self):
        import serial
        c = self.cfg["arduino"]
        with serial.Serial(c["port"], c["baud"], timeout=2) as s:
            while self.running:
                line = s.readline().decode("ascii", "replace").strip()
                if not line:
                    continue
                self.arduino_line = line
                v = parse_line(line)
                load = pick(v, c["load"])
                if load is not None:
                    self._got_arduino(load, pick(v, c["temp"]), pick(v, c["rh"]))

    def _mpu(self, name):
        from smbus2 import SMBus
        c = self.cfg[name]
        with SMBus(c["bus"]) as bus:
            with self.bus_lock:
                m = LiveMPU(bus, c["address"])
            fails = 0
            while self.running:
                time.sleep(0.04)
                try:
                    with self.bus_lock:
                        block = m.drain()
                    fails = 0
                except OSError:
                    fails += 1
                    if fails > 10:
                        raise
                    continue
                if len(block):
                    self._got_acc(name, block)

    def _piezo(self):
        import sounddevice as sd
        c = self.cfg["piezo"]
        finder = TickFinder(c["samplerate"])
        with sd.InputStream(device=c["device"], channels=1, samplerate=c["samplerate"],
                            blocksize=c["samplerate"] // 20, dtype="float32") as s:
            while self.running:
                x, _ = s.read(c["samplerate"] // 20)
                kinds = finder.feed(x[:, 0])
                now = self.now()
                with self.data_lock:
                    self.seen["piezo"] = now
                    self.ticks.extend((now, k) for k in kinds)


# ------------------------------------------------------------------ simulated bridge
class FakeHub(BaseHub):
    """A made-up bridge for testing. Its numbers say nothing about the real one."""
    simulated = True
    DEG_PER_KG = 1.9

    def __init__(self, cfg, seed=0, speed=1.0):
        self.t = 0.0
        super().__init__(cfg)
        self.rng = np.random.default_rng(seed)
        self.load_g, self.offset, self.damage = 0.0, 0.0, 0.0
        self.shake_g, self.tap_at, self.dead, self.tick_rate = 0.0, None, set(), 0.02
        self.speed, self._shown = speed, 0.0
        cfg["load_curve"] = [[0, 0], [1000, 1000]]
        zero = {"zero": [0.0, 0.0, 1.0], "axis": 0, "vertical": 2}
        cfg["tilt_l"], cfg["tilt_r"] = dict(zero), dict(zero)

    def now(self):
        return self.t                                  # simulated seconds, so it can run fast

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.running:
            self.step(0.1)
            time.sleep(0.1 / self.speed)

    def step(self, dt):
        n = int(dt * FS)
        t = self.t + np.arange(n) / FS
        self._shown += (self.load_g - self._shown) * min(1, dt / 0.3)
        kg = self._shown / 1000
        f0 = 34 / math.sqrt(1 + kg / 0.35) * math.sqrt(1 - 0.5 * self.damage)
        for name, sign, skew in (("mpu_l", 1, 1 - self.offset + 2 * self.damage), ("mpu_r", -1, 1 + self.offset + self.damage)):
            if name in self.dead:
                continue
            th = math.radians(sign * skew * (self.DEG_PER_KG * kg - 0.1 * kg ** 2))
            a = np.column_stack([np.full(n, math.sin(th)), np.zeros(n), np.full(n, math.cos(th))])
            a += self.rng.normal(0, 0.004, a.shape)
            if self.tap_at is not None:
                u = t - self.tap_at
                a[:, 2] += np.where(u >= 0, 0.5 * np.exp(-0.015 * 2 * np.pi * f0 * np.clip(u, 0, None))
                                    * np.sin(2 * np.pi * f0 * u), 0)
            if self.shake_g:
                a[:, 0] += self.shake_g * np.sin(2 * np.pi * 4 * t)
            self._got_acc(name, np.clip(a * 16384, -32768, 32767).astype(np.int16))
        self.t += dt
        if "arduino" not in self.dead:
            self._got_arduino(self._shown * (1 - 0.3 * self.offset) + self.rng.normal(0, 1.5),
                              27 + 0.3 * math.sin(self.t / 300), 55 + 2 * math.sin(self.t / 500))
        if "piezo" not in self.dead:
            now = self.now()
            with self.data_lock:
                self.seen["piezo"] = now
                self.ticks.extend((now, "crack-like") for _ in range(self.rng.poisson(self.tick_rate * dt)))

    def scenario(self, **kw):
        for k, v in kw.items():
            if k == "tap":
                self.tap_at = self.t
            elif k == "dead":
                self.dead = set(v)
            elif k in ("load_g", "offset", "damage", "shake_g", "tick_rate"):
                setattr(self, k, float(v))
            else:
                raise KeyError(k)
