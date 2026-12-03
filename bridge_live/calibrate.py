"""Calibration. Run on the Pi after the pins are found, with the dashboard stopped:

  python -m bridge_live.calibrate motion    which motion sensor is left, its direction and zero
  python -m bridge_live.calibrate load      known weights, e.g. load 0,500,1000,1500,2000
"""
import sys
import time

import numpy as np

from . import settings
from .sources import Hub


def wait_for(hub, names, seconds=15):
    t = time.monotonic()
    while time.monotonic() - t < seconds:
        if all(hub.ok(n) for n in names):
            time.sleep(3)
            return
        time.sleep(0.2)
    sys.exit("No signal from: " + ", ".join(n for n in names if not hub.ok(n)) + f"  {hub.error}")


def axis_cal(zero, loaded):
    """Vertical = the axis gravity is on. Along the bridge = the other axis that moved most."""
    zero, loaded = np.asarray(zero, float), np.asarray(loaded, float)
    k = int(np.argmax(np.abs(zero)))
    move = np.abs(loaded - zero)
    move[k] = -1
    i = int(np.argmax(move))
    return {"zero": [round(float(x), 6) for x in zero], "axis": i, "vertical": k}, float(np.degrees(move[i]))


def motion():
    from tools.pinfinder import buses, probe_bus
    found = [(b, a) for b in buses() for a, _ in probe_bus(b)]
    if len(found) != 2:
        sys.exit(f"Need exactly 2 motion sensors, found {found}. Run: python tools/pinfinder.py i2c2")
    cfg = settings.load()
    for n, (b, a) in zip(("mpu_l", "mpu_r"), found):
        cfg[n] = {"bus": b, "address": a}
    cfg["arduino"]["port"] = cfg["piezo"]["device"] = None
    hub = Hub(cfg)
    hub.start()
    wait_for(hub, ("mpu_l", "mpu_r"))
    mean = lambda: [hub.window(n, 3.0).mean(0) for n in ("mpu_l", "mpu_r")]
    input("EMPTY bridge, nobody touching it. Press Enter. ")
    time.sleep(4)
    zero = mean()
    input("Put 1 kg on the CENTRE mark, wait until it is still, press Enter. ")
    time.sleep(4)
    loaded = mean()
    cals = [axis_cal(z, l) for z, l in zip(zero, loaded)]
    print("tilt caused by 1 kg:", ", ".join(f"{t:.2f} degrees" for _, t in cals))
    if min(t for _, t in cals) < 0.15:
        sys.exit("A sensor barely moved. Is it glued firmly? Nothing was saved.")
    input("Take the weight off. Now TAP the deck 5 times close to the LEFT sensor (pillar side) after pressing Enter. ")
    time.sleep(4.5)
    peak = [float(np.abs(w - np.median(w, 0)).max()) for w in (hub.window(n, 4.0) for n in ("mpu_l", "mpu_r"))]
    print(f"tap strength: first sensor {peak[0]:.2f} g, second sensor {peak[1]:.2f} g")
    if max(peak) < 1.3 * min(peak):
        swap = input("Too close to call. Is the sensor on pins 3 and 5 the LEFT one? [y/n] ").lower().startswith("n")
    else:
        swap = peak[1] > peak[0]
    order = [1, 0] if swap else [0, 1]
    settings.save(mpu_l=dict(zip(("bus", "address"), found[order[0]])), mpu_r=dict(zip(("bus", "address"), found[order[1]])),
                  tilt_l=cals[order[0]][0], tilt_r=cals[order[1]][0])
    print("Saved. Left sensor is on I2C bus", found[order[0]][0])


def load(grams):
    cfg = settings.load()
    hub = Hub(cfg)
    if not hub.configured("arduino"):
        sys.exit("Run first: python tools/pinfinder.py scan, then pinfinder.py arduino load=...")
    cfg["piezo"]["device"] = None
    cfg["mpu_l"]["bus"] = cfg["mpu_r"]["bus"] = None
    hub.start()
    wait_for(hub, ("arduino",))
    pts = []
    for g in grams:
        input(f"Put {g} g on the CENTRE mark, wait 10 seconds, press Enter. ")
        time.sleep(5)
        v, spread = hub.load_now(4.0)
        print(f"   sensor value {v:.2f} (wobble {spread:.2f})")
        pts.append([v, g])
    v = [p[0] for p in sorted(pts, key=lambda p: p[1])]
    steps = np.diff(v)
    if not (np.all(steps > 0) or np.all(steps < 0)):
        sys.exit("The values do not go steadily up or down with the weight. Nothing was saved. Check the load cell.")
    settings.save(load_curve=pts)
    print("Saved.")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "motion":
        motion()
    elif what == "load":
        load([int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0,500,1000,1500,2000").split(",")])
    else:
        print(__doc__)
