"""ILI9341 2.4 inch display over SPI (320x240), and the thread that decides what it shows."""
import time

import numpy as np

from . import render


def rgb565(im):
    a = np.asarray(im.convert("RGB"), np.uint16)
    v = ((a[..., 0] & 0xF8) << 8) | ((a[..., 1] & 0xFC) << 3) | (a[..., 2] >> 3)
    return v.astype(">u2")


class ILI9341:
    MADCTL = {0: 0x48, 90: 0x28, 180: 0x88, 270: 0xE8}

    def __init__(self, cfg, gpio, lock):
        import spidev
        self.c, (self.lg, self.h), self.lock = cfg, gpio, lock
        for pin in (cfg["dc"], cfg["rst"], cfg["led"]):
            if pin is not None:
                self.lg.gpio_claim_output(self.h, pin, 1)
        self.spi = spidev.SpiDev()
        self.spi.open(0, cfg["cs"])
        self.spi.max_speed_hz, self.spi.mode = cfg["spi_hz"], 0
        self.last = None
        self.reset()

    def cmd(self, c, *data):
        self.lg.gpio_write(self.h, self.c["dc"], 0)
        self.spi.writebytes([c])
        if data:
            self.lg.gpio_write(self.h, self.c["dc"], 1)
            self.spi.writebytes(list(data))

    def reset(self):
        if self.c["rst"] is not None:
            self.lg.gpio_write(self.h, self.c["rst"], 0); time.sleep(0.02)
            self.lg.gpio_write(self.h, self.c["rst"], 1); time.sleep(0.15)
        self.cmd(0x01); time.sleep(0.15)               # software reset, works without a RST wire
        self.cmd(0xC0, 0x23); self.cmd(0xC1, 0x10)     # power
        self.cmd(0xC5, 0x3E, 0x28); self.cmd(0xC7, 0x86)
        self.cmd(0x36, self.MADCTL[self.c["rotation"]])
        self.cmd(0x3A, 0x55)                           # 16 bits per pixel
        self.cmd(0xB1, 0x00, 0x18)
        self.cmd(0x11); time.sleep(0.12)               # wake
        self.cmd(0x29)                                 # on
        self.last = None

    def show(self, im):
        """Sends only the rows that changed, in short bursts, so the sensors get their turn."""
        px = rgb565(im)
        h, w = px.shape
        rows = np.arange(h) if self.last is None or self.last.shape != px.shape else \
            np.flatnonzero((px != self.last).any(axis=1))
        i = 0
        while i < len(rows):
            j = i
            while j + 1 < len(rows) and rows[j + 1] == rows[j] + 1 and j - i < 15:
                j += 1
            y0, y1 = int(rows[i]), int(rows[j])
            with self.lock:
                self.cmd(0x2A, 0, 0, (w - 1) >> 8, (w - 1) & 255)
                self.cmd(0x2B, y0 >> 8, y0 & 255, y1 >> 8, y1 & 255)
                self.cmd(0x2C)
                self.lg.gpio_write(self.h, self.c["dc"], 1)
                self.spi.writebytes2(px[y0:y1 + 1].tobytes())
            time.sleep(0.002)
            i = j + 1
        self.last = px


def choose_page(s, t, terminal, qr_on=20, qr_for=8):
    """Which page to show. The QR page only appears when there is nothing urgent to say."""
    if terminal:
        return "terminal"
    busy = not s.get("ready") or s["level"] in ("warning", "alarm") or s["recording"] or s["next_load_g"] is not None
    return "dashboard" if busy or t % (qr_on + qr_for) < qr_on else "qr"


def run(engine, show, network, terminal, want_terminal, running=lambda: True):
    """show(image) puts a picture on the display. network() returns (url, wifi)."""
    t0, was, qr_key, qr = time.monotonic(), None, None, None
    while running():
        t = time.monotonic()
        try:
            s = engine.snapshot()
            page = choose_page(s, t - t0, want_terminal())
            if page == "terminal":
                im = terminal.image()
            elif page == "qr":
                key = network()
                if key != qr_key:
                    qr_key, qr = key, render.qr_page(*key)
                im = qr
            else:
                im = render.dashboard(s)
            terminal.focus(page == "terminal")
            show(im)
            if page != was:
                was = page
        except Exception as e:
            print(f"display: {type(e).__name__}: {e}", flush=True)
            time.sleep(2)
        time.sleep(max(0.02, (0.1 if was == "terminal" else 0.5) - (time.monotonic() - t)))
