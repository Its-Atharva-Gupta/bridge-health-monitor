"""Hardware code against imitation chips (no Pi needed)."""
import sys
import threading
import types

import numpy as np
import pytest
from PIL import Image

from bridge_live import calibrate, outputs, settings, sources, tft
from tools.pinfinder import BitI2C


class FakeWire:
    """Two wires with pull-ups and an MPU-like chip listening on them."""

    def __init__(self, sda, scl, addr):
        self.sda, self.scl, self.addr = sda, scl, addr
        self.master = {}                               # pin -> held low by the Pi?
        self.slave_low = False
        self.bits, self.mode, self.reg, self.out, self.phase = [], "idle", None, [], 0

    def level(self, pin):
        return 0 if self.master.get(pin) or (pin == self.sda and self.slave_low) else 1

    def set(self, pin, low):
        a = self.level(self.sda), self.level(self.scl)
        self.master[pin] = low
        b = self.level(self.sda), self.level(self.scl)
        if a[1] == b[1] == 1 and a[0] != b[0]:
            self.bits, self.slave_low, self.phase = [], False, 0
            self.mode = "addr" if b[0] == 0 else "idle"
        elif a[1] == 0 and b[1] == 1:
            self.rise(b[0])
        elif a[1] == 1 and b[1] == 0:
            self.fall()

    def rise(self, bit):
        if self.mode in ("addr", "reg") and self.phase < 8:
            self.bits.append(bit)
        self.phase += 1

    def fall(self):
        if self.mode in ("addr", "reg"):
            if self.phase == 8:
                v = int("".join(map(str, self.bits)), 2)
                self.next = self.mode
                if self.mode == "addr":
                    ok = v >> 1 == self.addr
                    self.next = ("read" if v & 1 else "reg") if ok else "idle"
                else:
                    ok, self.reg = True, v
                self.slave_low = ok
            elif self.phase == 9:
                self.slave_low, self.bits, self.phase, self.mode = False, [], 0, self.next
                if self.mode == "read":
                    self.out = [(0x70 >> i) & 1 for i in range(7, -1, -1)]
                    self.slave_low = not self.out.pop(0)
        elif self.mode == "read":
            self.slave_low = bool(self.out) and not self.out.pop(0)


def test_bitbang_finds_the_sensor_only_on_the_right_pins():
    w = FakeWire(23, 24, 0x68)
    mk = lambda sda, scl: BitI2C(lambda p: w.set(p, True), lambda p: w.set(p, False), w.level, sda, scl, wait=0)
    assert mk(23, 24).who_am_i(0x68) == 0x70
    assert mk(23, 24).who_am_i(0x69) is None
    assert mk(5, 6).who_am_i(0x68) is None


def test_fifo_reading_and_recovery():
    pytest.importorskip("smbus2")

    class Bus:
        fifo, regs, full = b"", {}, False

        def write_byte_data(self, a, r, v):
            self.regs[r] = v

        def read_i2c_block_data(self, a, r, n):
            c = 512 if self.full else len(self.fifo)
            return [c >> 8, c & 255]

        def i2c_rdwr(self, w, r):
            part, self.fifo = self.fifo[:r.len], self.fifo[r.len:]
            for i, b in enumerate(part):
                r.buf[i] = bytes([b])
    b = Bus()
    m = sources.LiveMPU(b, 0x68)
    assert b.regs[0x1A] == 1 and b.regs[0x19] == 1     # 500 samples/s on clones too
    x = np.arange(150).reshape(-1, 3) - 70
    b.fifo = x.astype(">i2").tobytes() + b"\x01"       # plus half a sample
    assert np.array_equal(m.drain(), x)
    b.full = True
    assert len(m.drain()) == 0


class FakeGPIO:
    SET_PULL_UP = 1

    def __init__(self):
        self.v, self.servo = {}, []

    def gpio_claim_output(self, h, p, v=0): self.v[p] = v
    def gpio_claim_input(self, h, p, f=0): self.v.setdefault(p, 1)
    def gpio_write(self, h, p, v): self.v[p] = v
    def gpio_read(self, h, p): return self.v[p]
    def tx_servo(self, h, p, us): self.servo.append(us)


def test_display_sends_only_changed_rows(monkeypatch):
    sent = []

    class Spi:
        def open(self, a, b): pass
        def writebytes(self, b): pass
        def writebytes2(self, b): sent.append(len(b))
    monkeypatch.setitem(sys.modules, "spidev", types.SimpleNamespace(SpiDev=Spi))
    monkeypatch.setattr(tft.time, "sleep", lambda s: None)
    p = tft.ILI9341({"dc": 25, "rst": 24, "led": None, "cs": 0, "spi_hz": 1, "rotation": 90}, (FakeGPIO(), 0), threading.Lock())
    im = Image.new("RGB", (320, 240), "black")
    p.show(im)
    assert sum(sent) == 320 * 240 * 2 and max(sent) <= 320 * 2 * 16
    sent.clear(); p.show(im)
    assert sent == []
    im.putpixel((5, 100), (255, 255, 255)); p.show(im)
    assert sent == [640]


def test_button_chooses_the_mode_and_unset_parts_stay_off():
    cfg = settings.deepcopy(settings.DEFAULTS)
    assert outputs.Outputs(cfg).terminal_mode() is False
    cfg["button"] = {"gpio": 16, "dashboard_level": 1}
    g = FakeGPIO()
    o = outputs.Outputs(cfg, (g, 0))
    assert not o.terminal_mode()
    g.v[16] = 0
    assert o.terminal_mode()
    assert list(g.v) == [16]                           # no other pin was touched


def test_axis_detection_upside_down():
    cal, deg = calibrate.axis_cal([0.01, 0.02, -0.99], [0.012, 0.05, -0.985])
    assert cal["vertical"] == 2 and cal["axis"] == 1 and deg == pytest.approx(1.72, abs=0.05)


def test_settings_merge(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "FILE", tmp_path / "s.json")
    settings.save(buzzer={"gpio": 26})
    settings.save(buzzer={"active_high": False})
    assert settings.load()["buzzer"] == {"gpio": 26, "active_high": False}
    assert settings.load()["servo"]["gpio"] is None


def test_qr_address_with_and_without_network(tmp_path, monkeypatch):
    from bridge_live import __main__ as m
    monkeypatch.setattr(m.settings, "ROOT", tmp_path)
    (tmp_path / "hotspot_password.txt").write_text("printed-pass")
    cfg = settings.deepcopy(settings.DEFAULTS)
    assert m.has_address("127.0.0.1") and not m.has_address("203.0.113.9")
    monkeypatch.setattr(m, "has_address", lambda ip: True)
    assert m.network(cfg) == ("http://10.42.0.1:8080", ("BridgeSHM", "printed-pass"))
