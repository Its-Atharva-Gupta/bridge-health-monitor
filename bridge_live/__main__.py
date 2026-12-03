"""Starts everything.
  python -m bridge_live            real sensors
  python -m bridge_live --fake     simulated bridge, works on a laptop
"""
import argparse
import signal
import socket
import threading
import time
from pathlib import Path

from . import settings, tft, web
from .engine import Engine
from .outputs import Outputs
from .sources import FakeHub, Hub
from .term import Terminal

CMD_FILE = Path.home() / "bridge_tests" / "dash_cmd"   # the same file the pitch guide uses


HOTSPOT_IP = "10.42.0.1"


def has_address(ip):
    """True if this machine owns the address. Works with no network at all."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.bind((ip, 0))
            return True
        except OSError:
            return False


def network(cfg):
    """(url, (wifi name, password) or None)"""
    if has_address(HOTSPOT_IP):
        secret = settings.ROOT / "hotspot_password.txt"
        wifi = (cfg["wifi_name"], secret.read_text().strip()) if secret.exists() else None
        return f"http://{HOTSPOT_IP}:{cfg['web_port']}", wifi
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))           # sends nothing, only picks the network address
            ip = s.getsockname()[0]
        except OSError:
            return None, None
    return (None, None) if ip.startswith("127.") else (f"http://{ip}:{cfg['web_port']}", None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--port", type=int)
    a = ap.parse_args()
    cfg = settings.load()
    port = a.port or cfg["web_port"]
    cfg["web_port"] = port

    gpio = None
    if not a.fake and any(cfg[k]["gpio"] is not None for k in ("button", "buzzer", "servo")) or \
            (not a.fake and cfg["display"]["dc"] is not None):
        import lgpio
        from bridge_shm.pi.hx711 import open_gpiochip
        gpio = (lgpio, open_gpiochip(lgpio))
    hub = FakeHub(cfg, speed=a.speed) if a.fake else Hub(cfg)
    out = Outputs(cfg, gpio)
    engine = Engine(hub, cfg, out)
    hub.start()

    server = web.make_server(engine, port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"dashboard: http://localhost:{port}", flush=True)

    d = cfg["display"]
    if gpio and d["dc"] is not None and d["cs"] is not None:
        def display():
            while True:
                try:
                    panel = tft.ILI9341(d, gpio, hub.bus_lock)
                    break
                except Exception as e:
                    print(f"display: {e} (retrying)", flush=True)
                    time.sleep(5)
            tft.run(engine, panel.show, lambda: network(cfg), Terminal(), out.terminal_mode)
        threading.Thread(target=display, daemon=True).start()
    else:
        print("display: not set up", flush=True)

    stop = threading.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.set())
    nxt = time.monotonic()
    while not stop.is_set():
        try:
            engine.tick()
        except Exception as e:
            print(f"engine: {type(e).__name__}: {e}", flush=True)
            with engine.lock:                          # never leave an old "normal" on screen
                engine.state = {**engine.state, "level": "unknown", "title": "Program error",
                                "reason": f"{type(e).__name__}. See: journalctl -u bridge-dashboard -n 30"}
        try:
            if not a.fake and CMD_FILE.exists() and CMD_FILE.stat().st_size:
                text = CMD_FILE.read_text()
                CMD_FILE.write_text("")
                print("command:", text.strip(), "->", engine.command(text), flush=True)
        except OSError:
            pass
        nxt = max(nxt + 1.0 / (a.speed if a.fake else 1), time.monotonic())
        stop.wait(nxt - time.monotonic())
    if engine.recorder:
        engine._finish_recording(finished=False)
    out.close()
    hub.stop()


if __name__ == "__main__":
    main()
