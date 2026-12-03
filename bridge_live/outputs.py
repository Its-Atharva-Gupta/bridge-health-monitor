"""Buzzer, boom gate servo and the display-mode button. Each is skipped if not set up."""
import threading
import time


class Outputs:
    def __init__(self, cfg, gpio=None):
        self.cfg, self.gpio = cfg, gpio                # gpio: (lgpio module, chip handle) or None
        self.muted, self.level = False, "normal"
        self.gate_mode, self.gate_closed = "auto", False
        self.clear_since = None
        self.test_until = 0.0
        self.pos = None
        if gpio:
            lg, h = gpio
            b, s, k = cfg["buzzer"], cfg["servo"], cfg["button"]
            if b["gpio"] is not None:
                lg.gpio_claim_output(h, b["gpio"], 0 if b["active_high"] else 1)
                threading.Thread(target=self._buzz, daemon=True).start()
            if s["gpio"] is not None and s["open_us"] and s["closed_us"]:
                lg.gpio_claim_output(h, s["gpio"], 0)
                threading.Thread(target=self._servo, daemon=True).start()
            if k["gpio"] is not None:
                lg.gpio_claim_input(h, k["gpio"], lg.SET_PULL_UP)

    def terminal_mode(self):
        k = self.cfg["button"]
        if not self.gpio or k["gpio"] is None or k["dashboard_level"] is None:
            return False
        lg, h = self.gpio
        return lg.gpio_read(h, k["gpio"]) != k["dashboard_level"]

    def update(self, level, now=None):
        """Called every second with the bridge status."""
        now = time.monotonic() if now is None else now
        self.level = "alarm" if now < self.test_until else level
        if self.level == "alarm":
            self.clear_since, want = None, True
        elif self.gate_closed:
            self.clear_since = self.clear_since or now
            want = now - self.clear_since < self.cfg["gate_reopen_s"]
        else:
            want = False
        self.gate_closed = {"auto": want, "open": False, "closed": True}[self.gate_mode]

    def _buzz(self):
        lg, h = self.gpio
        pin, on = self.cfg["buzzer"]["gpio"], 1 if self.cfg["buzzer"]["active_high"] else 0
        while True:
            pattern = {"warning": (0.12, 1.88), "alarm": (0.12, 0.13)}.get(self.level)
            if self.muted or not pattern:
                time.sleep(0.1)
                continue
            lg.gpio_write(h, pin, on); time.sleep(pattern[0])
            lg.gpio_write(h, pin, 1 - on); time.sleep(pattern[1])

    def _servo(self):
        """Moves in small steps (gentle on the 5 V supply), then switches the signal off."""
        lg, h = self.gpio
        c = self.cfg["servo"]
        self.pos = c["open_us"]
        lg.tx_servo(h, c["gpio"], self.pos)
        still = 0
        while True:
            goal = c["closed_us"] if self.gate_closed else c["open_us"]
            if self.pos != goal:
                self.pos += max(-20, min(20, goal - self.pos))
                lg.tx_servo(h, c["gpio"], self.pos)
                still = 0
            else:
                still += 1
                if still == 25:
                    lg.tx_servo(h, c["gpio"], 0)
            time.sleep(0.02)

    def close(self):
        if self.gpio:
            lg, h = self.gpio
            b = self.cfg["buzzer"]
            if b["gpio"] is not None:
                lg.gpio_write(h, b["gpio"], 0 if b["active_high"] else 1)
