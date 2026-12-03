#!/usr/bin/env python3
"""Finds what is wired where, without unplugging anything. Run on the Pi, in this order:

  python tools/pinfinder.py scan       USB, Arduino, sound card, I2C, free pins (only reads)
  python tools/pinfinder.py i2c2       the second motion sensor's two pins
  python tools/pinfinder.py button     press the button, it sees which pin changes
  python tools/pinfinder.py buzzer     beeps, you confirm
  python tools/pinfinder.py servo      moves the gate a little, you confirm
  python tools/pinfinder.py display    tries pins until the screen turns red
  python tools/pinfinder.py show       everything found so far

Stop the dashboard first: sudo systemctl stop bridge-dashboard
Pins are tested one at a time. Pins the pitch guide names are tried first.
"""
import glob
import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bridge_live import settings                        # noqa: E402

HEADER = {2: 3, 3: 5, 4: 7, 14: 8, 15: 10, 17: 11, 18: 12, 27: 13, 22: 15, 23: 16, 24: 18, 10: 19, 9: 21, 25: 22,
          11: 23, 8: 24, 7: 26, 0: 27, 1: 28, 5: 29, 6: 31, 12: 32, 13: 33, 19: 35, 16: 36, 26: 37, 20: 38, 21: 40}
GUIDE = {"buzzer": 26, "servo": 12, "button": 16}       # physical pins 37, 32, 36 in the pitch guide
RESERVED = {0, 1, 2, 3, 7, 8, 9, 10, 11}                # ID pins, I2C, SPI


def name(g):
    return f"GPIO{g} (pin {HEADER[g]})"


def ask(q):
    return input(q + " [y/n] ").strip().lower().startswith("y")


def chip():
    import lgpio
    from bridge_shm.pi.hx711 import open_gpiochip
    return lgpio, open_gpiochip(lgpio)


def known_pins():
    c = settings.load()
    k = {c["buzzer"]["gpio"], c["servo"]["gpio"], c["button"]["gpio"]}
    k |= {c["display"][x] for x in ("dc", "rst", "led")}
    cfg = Path("/boot/firmware/config.txt")
    if cfg.exists():
        for line in cfg.read_text().splitlines():
            if line.startswith("dtoverlay=i2c-gpio"):
                k |= {int(p.split("=")[1]) for p in line.split(",") if p.startswith(("i2c_gpio_sda", "i2c_gpio_scl"))}
    return k - {None}


def free_pins(extra=()):
    return [g for g in HEADER if g not in RESERVED | known_pins() | set(extra)]


def levels(lg, h, pins):
    """{pin: (level with a weak pull-up, level with a weak pull-down)}. Reads only."""
    out = {}
    for g in pins:
        v = []
        for pull in (lg.SET_PULL_UP, lg.SET_PULL_DOWN):
            lg.gpio_claim_input(h, g, pull)
            time.sleep(0.003)
            v.append(lg.gpio_read(h, g))
        lg.gpio_claim_input(h, g, lg.SET_PULL_NONE)
        lg.gpio_free(h, g)
        out[g] = tuple(v)
    return out


# ------------------------------------------------------------------ scan
def scan():
    from bridge_live.sources import parse_line
    print("== Arduino ==")
    ports = sorted(glob.glob("/dev/serial/by-id/*")) or sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    if not ports:
        print("  no USB serial device found: check the Arduino's USB cable")
    for port in ports:
        import serial
        best = None
        for baud in (115200, 9600, 57600, 38400, 19200, 250000):
            try:
                with serial.Serial(port, baud, timeout=0.5) as s:
                    time.sleep(2.2)                     # an Uno restarts when the port opens
                    s.reset_input_buffer()
                    t, lines = time.monotonic(), []
                    while time.monotonic() - t < 2:
                        lines.append(s.readline())
            except Exception as e:
                print(f"  {port}: {e}")
                break
            text = b"".join(lines)
            good = sum(32 <= b < 127 or b in (9, 10, 13) for b in text) / max(len(text), 1)
            if len(text) > 10 and good > 0.98:
                best = (baud, [x.decode("ascii", "replace").strip() for x in lines[1:-1] if x.strip()])
                break
        if not best:
            print(f"  {port}: no readable text at any speed")
            continue
        baud, lines = best
        print(f"  {port} at {baud} baud. Its lines look like:")
        for x in lines[:4]:
            print("     ", x)
        print("  values found:", parse_line(lines[-1]) if lines else "none")
        settings.save(arduino={"port": port, "baud": baud})
        print("  port and speed saved. Next, say which value is which, for example:")
        print("    python tools/pinfinder.py arduino load=0 temp=1 rh=2     (column numbers or names)")

    print("\n== Sound card (piezos) ==")
    try:
        import sounddevice as sd
        found = [d for d in sd.query_devices() if d["max_input_channels"] > 0 and "USB" in d["name"]]
        for d in found:
            print(f"  {d['name']}, {int(d['default_samplerate'])} samples/s")
        if found:
            rate = int(found[0]["default_samplerate"])
            settings.save(piezo={"device": "USB", "samplerate": rate})
            print("  saved. Tap a piezo later and watch 'What just happened' on the dashboard.")
        else:
            print("  no USB microphone input found")
    except Exception as e:
        print("  ", e)

    print("\n== I2C (first motion sensor) ==")
    hits = [(b, a, who) for b in buses() for a, who in probe_bus(b)]
    for b, a, who in hits:
        print(f"  bus {b}, address 0x{a:02x}: motion sensor (chip id 0x{who:02x})")
    if not hits:
        print("  none found on pins 3 and 5. Is I2C on? (ls /dev/i2c-1)")
    print("  Which one is left and which is right is worked out during calibration.")

    print("\n== Free pins (only read) ==")
    lg, h = chip()
    for g, (up, down) in levels(lg, h, free_pins()).items():
        what = {(1, 1): "held HIGH by something: possible second I2C wire", (0, 0): "held LOW by something",
                (1, 0): "nothing driving it"}.get((up, down), "changing")
        print(f"  {name(g):18s} {what}")


def buses():
    return [1] + sorted(n for n in (int(p.rsplit("-", 1)[1]) for p in glob.glob("/dev/i2c-*")) if 3 <= n <= 9)


def probe_bus(n):
    from smbus2 import SMBus
    out = []
    try:
        with SMBus(n) as bus:
            for a in (0x68, 0x69):
                try:
                    out.append((a, bus.read_byte_data(a, 0x75)))
                except OSError:
                    pass
    except OSError:
        pass
    return out


# ------------------------------------------------------------------ second I2C bus
class BitI2C:
    """Very slow I2C on any two pins. Only ever pulls a wire low or lets go of it."""

    def __init__(self, low, release, read, sda, scl, wait=20e-6):
        self.low, self.release, self.read, self.sda, self.scl, self.w = low, release, read, sda, scl, wait

    def _set(self, pin, v):
        (self.release if v else self.low)(pin)
        time.sleep(self.w)

    def start(self):
        self._set(self.sda, 1); self._set(self.scl, 1); self._set(self.sda, 0); self._set(self.scl, 0)

    def stop(self):
        self._set(self.sda, 0); self._set(self.scl, 1); self._set(self.sda, 1)

    def bit_in(self):
        self._set(self.sda, 1); self._set(self.scl, 1)
        v = self.read(self.sda)
        self._set(self.scl, 0)
        return v

    def send(self, byte):
        for i in range(7, -1, -1):
            self._set(self.sda, (byte >> i) & 1); self._set(self.scl, 1); self._set(self.scl, 0)
        return self.bit_in() == 0                       # the chip answers by pulling SDA low

    def who_am_i(self, addr):
        self.start()
        ok = self.send(addr << 1) and self.send(0x75)
        v = None
        if ok:
            self.start()
            if self.send(addr << 1 | 1):
                v = 0
                for _ in range(8):
                    v = v << 1 | self.bit_in()
                self._set(self.sda, 1); self._set(self.scl, 1); self._set(self.scl, 0)
        self.stop()
        return v if v not in (None, 0x00, 0xFF) else None


def i2c2():
    on_files = [(b, a) for b in buses() if b != 1 for a, _ in probe_bus(b)]
    if on_files:
        print(f"Already working: bus {on_files[0][0]}, address 0x{on_files[0][1]:02x}")
        return
    lg, h = chip()
    pins = free_pins(GUIDE.values())
    held = [g for g, v in levels(lg, h, pins).items() if v == (1, 1)]
    print("Pins held high (a motion sensor board does this):", ", ".join(map(name, held)) or "none")

    def release(g):
        lg.gpio_claim_input(h, g, lg.SET_PULL_UP)

    def low(g):
        lg.gpio_claim_output(h, g, 0)
    found = None
    # Pins that are held LOW are never touched.
    rest = [g for g, v in levels(lg, h, pins).items() if v != (0, 0)]
    for group in (held, rest):
        if group is rest and not ask("No sensor on those. Try all other free pins as well?"):
            break
        for sda, scl in itertools.permutations(group, 2):
            release(sda); release(scl)
            bus = BitI2C(low, release, lambda g: lg.gpio_read(h, g), sda, scl)
            hit = next(((a, w) for a in (0x68, 0x69) if (w := bus.who_am_i(a))), None)
            release(sda); release(scl)
            if hit:
                found = (sda, scl, *hit)
                break
        if found:
            break
    for g in pins:
        try:
            lg.gpio_free(h, g)
        except Exception:
            pass
    if not found:
        print("Not found. Check that sensor's power and ground wires, and that SDA and SCL are not loose.")
        return
    sda, scl, addr, who = found
    print(f"FOUND: SDA = {name(sda)}, SCL = {name(scl)}, address 0x{addr:02x}, chip id 0x{who:02x}")
    line = f"dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda={sda},i2c_gpio_scl={scl},i2c_gpio_delay_us=1"
    print("This line makes it a permanent second bus (needs one reboot):\n  " + line)
    if ask("Add it to /boot/firmware/config.txt now?"):
        subprocess.run(["sudo", "tee", "-a", "/boot/firmware/config.txt"], input=f"\n[all]\n{line}\n", text=True,
                       stdout=subprocess.DEVNULL, check=True)
        print("Added. Reboot when the other pins are done: sudo reboot")


# ------------------------------------------------------------------ button, buzzer, servo
def button():
    lg, h = chip()
    pins = [GUIDE["button"]] + [g for g in free_pins() if g != GUIDE["button"]]
    for g in pins:
        lg.gpio_claim_input(h, g, lg.SET_PULL_UP)
    time.sleep(0.05)
    input("Put the button in DASHBOARD position (up), then press Enter. ")
    a = {g: lg.gpio_read(h, g) for g in pins}
    input("Now put it in TERMINAL position (down), then press Enter. ")
    b = {g: lg.gpio_read(h, g) for g in pins}
    input("Back to DASHBOARD position, then press Enter. ")
    c = {g: lg.gpio_read(h, g) for g in pins}
    hit = [g for g in pins if a[g] == c[g] != b[g]]
    if len(hit) == 1:
        settings.save(button={"gpio": hit[0], "dashboard_level": a[hit[0]]})
        print(f"FOUND and saved: button on {name(hit[0])}")
    else:
        print("No single pin followed the button. Changed:", [name(g) for g in hit] or "none")


def try_output(what, action):
    lg, h = chip()
    pins = [GUIDE[what]] + [g for g in free_pins(GUIDE.values())]
    state = levels(lg, h, pins)
    for i, g in enumerate(pins):
        if i == 1 and not ask("Not the pin in the guide. Try the other free pins one by one?"):
            return None
        if i and state[g] != (1, 0):
            continue                                   # something else is holding this pin: leave it alone
        print("Trying", name(g))
        lg.gpio_claim_output(h, g, 0)
        action(lg, h, g)
        lg.gpio_write(h, g, 0)
        lg.gpio_claim_input(h, g, lg.SET_PULL_NONE)
        lg.gpio_free(h, g)
        if ask(f"Did the {what} react?"):
            return g
    return None


def buzzer():
    def beep(lg, h, g):
        for _ in range(3):
            lg.gpio_write(h, g, 1); time.sleep(0.15)
            lg.gpio_write(h, g, 0); time.sleep(0.15)
    g = try_output("buzzer", beep)
    if g is not None:
        settings.save(buzzer={"gpio": g, "active_high": not ask("Is it beeping or humming non-stop right now?")})
        print("Saved. If it hums non-stop, start the dashboard: it will hold the pin the right way.")


def servo():
    def wiggle(lg, h, g):
        for us in (1500, 1600, 1500):
            lg.tx_servo(h, g, us); time.sleep(0.5)
        lg.tx_servo(h, g, 0); time.sleep(0.05)
    g = try_output("servo", wiggle)
    if g is None:
        return
    lg, h = chip()
    lg.gpio_claim_output(h, g, 0)
    us, out = 1500, {}
    for which in ("open_us", "closed_us"):
        print(f"\nMove the gate to its {which[:-3].upper()} position: + and - then Enter (++ or -- for big steps), ok when right.")
        while True:
            lg.tx_servo(h, g, us)
            k = input(f"  {us} > ").strip()
            if k == "ok":
                break
            us = max(600, min(2400, us + {"+": 25, "-": -25, "++": 100, "--": -100}.get(k, 0)))
        out[which] = us
    lg.tx_servo(h, g, 0)
    settings.save(servo={"gpio": g, **out})
    print("Saved.")


# ------------------------------------------------------------------ display
def display():
    if not os.path.exists("/dev/spidev0.0"):
        print("Turning SPI on for this session.")
        subprocess.run(["sudo", "raspi-config", "nonint", "do_spi", "0"], check=True)
        time.sleep(1)
        if not os.path.exists("/dev/spidev0.0"):
            print("SPI needs a reboot: sudo reboot, then run this again.")
            return
    from bridge_live.render import dashboard
    from bridge_live.tft import ILI9341
    from PIL import Image
    import threading
    lg, h = chip()
    pins = free_pins(GUIDE.values())
    # Only pins nothing else is driving. All are held high, because the unknown reset and
    # backlight wires must be high for the screen to work.
    pins = [g for g, v in levels(lg, h, pins).items() if v != (0, 0)]
    for g in pins:
        lg.gpio_claim_output(h, g, 1)
    base = dict(settings.load()["display"], rst=None, led=None, spi_hz=8_000_000)
    red = Image.new("RGB", (320, 240), (255, 0, 0))

    class Probe(ILI9341):
        def reset(self):                               # pulse every possible reset wire together
            for v in (0, 1):
                for g in pins:
                    if g != self.c["dc"]:
                        lg.gpio_write(h, g, v)
                time.sleep(0.15)
            super().reset()
    hit = None
    print("Watch the screen. Say y the moment it turns solid RED.")
    for cs in (0, 1):
        for dc in sorted(pins, key=lambda g: g not in (24, 25, 22, 23, 27, 17)):
            p = Probe(dict(base, cs=cs, dc=dc), (lg, h), threading.Lock())
            p.show(red)
            if ask(f"  CE{cs}, DC = {name(dc)}: red?"):
                hit = (cs, dc, p)
                break
            p.spi.close()
            lg.gpio_write(h, dc, 1)
        if hit:
            break
    if not hit:
        print("Not found. Check the display's power, and SDI/MOSI on pin 19 and SCK on pin 23.")
        return
    cs, dc, p = hit
    rst = led = None
    print("\nFound DC. Now the reset and backlight wires.")
    for g in pins:
        if g == dc:
            continue
        lg.gpio_write(h, g, 0); time.sleep(0.4)
        gone = ask(f"  {name(g)} low: did the red disappear?")
        lg.gpio_write(h, g, 1); time.sleep(0.2)
        if gone:
            if ask("    Is the red back now, by itself?"):
                led = g
            else:
                rst = g
                p.reset(); p.show(red)
        if rst is not None and led is not None:
            break
    rot = 90
    for rot in (90, 270):
        p.c["rotation"] = rot
        p.cmd(0x36, p.MADCTL[rot]); p.last = None
        p.show(dashboard({"ready": False}))
        if ask("Is the word 'Starting' the right way up?"):
            break
    settings.save(display={"cs": cs, "dc": dc, "rst": rst, "led": led, "rotation": rot})
    print("Saved. Reset:", rst and name(rst), " Backlight:", led and name(led), "(None is fine: wired straight to 3.3 V)")


def arduino(args):
    out = {}
    for a in args:
        k, v = a.split("=")
        if k not in ("load", "temp", "rh"):
            sys.exit("use load=, temp= and rh=")
        out[k] = int(v) if v.isdigit() else v
    settings.save(arduino=out)
    print("saved:", settings.load()["arduino"])


def show():
    c = settings.load()
    for k in ("arduino", "mpu_l", "mpu_r", "piezo", "display", "button", "buzzer", "servo"):
        print(f"{k:8s}", c[k])


if __name__ == "__main__":
    jobs = dict(scan=scan, i2c2=i2c2, button=button, buzzer=buzzer, servo=servo, display=display, show=show)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "arduino":
        arduino(sys.argv[2:])
    elif cmd in jobs:
        if cmd != "show" and subprocess.run(["systemctl", "is-active", "-q", "bridge-dashboard"]).returncode == 0:
            sys.exit("Stop the dashboard first: sudo systemctl stop bridge-dashboard")
        jobs[cmd]()
    else:
        print(__doc__)
