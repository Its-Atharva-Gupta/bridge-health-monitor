"""Runs the whole live system against the simulated bridge (hours of sensor time in seconds)."""
import json
import math
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from bridge_live import dsp, models, recording, render, settings, term, tft, web
from bridge_live.engine import Engine
from bridge_live.outputs import Outputs
from bridge_live.sources import FakeHub, TickFinder, parse_line, pick


def make(seed=0):
    cfg = settings.deepcopy(settings.DEFAULTS)
    hub = FakeHub(cfg, seed=seed)
    return hub, Engine(hub, cfg, Outputs(cfg))


def run(hub, eng, seconds):
    levels = []
    for _ in range(int(seconds)):
        for _ in range(10):
            hub.step(0.1)
        eng.tick()
        levels.append(eng.snapshot()["level"])
    return levels


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(recording, "SESSIONS", tmp_path_factory.mktemp("s"))
    hub, eng = make()
    run(hub, eng, 5)
    assert eng.snapshot()["title"] == "Not trained yet"
    eng.command("plan 3 0,2000,1000,500,1500,0")
    while eng.plan_wait is not None:
        hub.scenario(load_g=eng.plan_wait)
        run(hub, eng, 5)
        assert "recording" in eng.command("next")
        while eng.recorder:
            run(hub, eng, 1)
    eng._train()
    assert eng.model, eng.message
    yield eng.model
    mp.undo()


def fresh(model, seed):
    hub, eng = make(seed)
    eng.model = model
    run(hub, eng, 40)
    return hub, eng


def test_healthy_bridge_stays_quiet(trained):
    print(trained.info)
    assert trained.info["false_vote_rate"] < 0.02
    hub, eng = fresh(trained, 1)
    seen = []
    for g in (0, 500, 1000, 1500, 750, 0):             # 750 g was never trained on
        hub.scenario(load_g=g)
        seen += run(hub, eng, 120)
    assert not {"warning", "alarm"} & set(seen)
    assert seen.count("normal") > 0.85 * len(seen)


def test_unusual_response_is_flagged(trained):
    for change in (dict(damage=0.5), dict(offset=0.8)):
        hub, eng = fresh(trained, 2)
        hub.scenario(load_g=1500, **change)
        assert "alarm" in run(hub, eng, 60), change
        assert eng.snapshot()["title"] == "Unusual response"


def test_overload_and_gate(trained):
    hub, eng = fresh(trained, 3)
    hub.scenario(load_g=1850)
    assert run(hub, eng, 20)[-1] == "warning"
    hub.scenario(load_g=2100)
    assert run(hub, eng, 10)[-1] == "alarm" and eng.out.gate_closed
    hub.scenario(load_g=0)
    run(hub, eng, 5)
    assert eng.out.gate_closed                         # stays shut for 10 s after it clears
    assert run(hub, eng, 20)[-1] == "normal" and not eng.out.gate_closed


def test_dead_sensor_is_never_normal(trained):
    for s in ("arduino", "mpu_l", "mpu_r", "piezo"):
        hub, eng = fresh(trained, 4)
        hub.scenario(dead=[s])
        assert run(hub, eng, 10)[-1] == "unknown", s
        assert eng.snapshot()["title"] == "Cannot judge"


def test_shaking_and_tap(trained):
    hub, eng = fresh(trained, 5)
    hub.scenario(tap=1)
    levels = run(hub, eng, 12)
    assert eng.freq and eng.freq[0] == pytest.approx(34, abs=0.7)
    for g in (1000, 1700):                             # loaded, the deck rings inside the quake band
        hub.scenario(load_g=g)
        levels += run(hub, eng, 10)
        hub.scenario(tap=1)
        levels += run(hub, eng, 12)
    assert not {"warning", "alarm"} & set(levels)
    hub.scenario(load_g=0)
    run(hub, eng, 20)
    hub.scenario(shake_g=0.15)
    assert "alarm" in run(hub, eng, 6)
    assert eng.snapshot()["title"] == "Strong shaking"


def test_arduino_line_formats():
    assert pick(parse_line('{"load": 512.5, "t": 27}'), "load") == 512.5
    assert pick(parse_line("Load: 512.5 g, Temp=27 RH:55"), "load") == 512.5
    assert pick(parse_line("W=-3.2;T=27.1"), "t") == 27.1
    v = parse_line("512.5,27.0,55")
    assert (pick(v, 0), pick(v, 2)) == (512.5, 55)
    assert parse_line("HX711 not ready") == {} and parse_line("{bad") == {}


def test_tilt_upside_down_and_load_curve():
    cal = {"zero": [0.001, 0, -1], "axis": 0, "vertical": 2}
    th = math.radians(1.5)
    assert abs(dsp.tilt_deg([-math.sin(th), 0, -math.cos(th)], cal)) == pytest.approx(1.5, abs=0.1)
    curve = [[100, 0], [200, 1000], [320, 2000]]
    assert dsp.grams(150, curve) == 500 and dsp.grams(332, curve) == pytest.approx(2100)
    assert dsp.grams(50, None) is None
    down = [[-100, 0], [-300, 1000]]                   # some load cells count downwards
    assert dsp.grams(-200, down) == 500


def test_tick_finder():
    fs = 48000
    x = np.random.default_rng(0).normal(0, 1e-3, fs * 3)
    n = np.arange(150)
    x[2 * fs:2 * fs + 150] += 0.2 * np.exp(-n / 30) * np.sin(2 * np.pi * 9000 * n / fs)
    f = TickFinder(fs)
    assert sum((f.feed(b) for b in x.reshape(-1, 2400)), []) == ["crack-like"]


def test_display_pages(trained):
    hub, eng = fresh(trained, 6)
    for im in (render.dashboard(eng.snapshot()), render.dashboard({"ready": False}),
               render.qr_page("http://10.42.0.1:8080", ("BridgeSHM", "pass;word")), render.qr_page(None)):
        assert im.size == (320, 240) and tft.rgb565(im).shape == (240, 320)
    s = eng.snapshot()
    assert tft.choose_page(s, 5, False) == "dashboard" and tft.choose_page(s, 25, False) == "qr"
    assert tft.choose_page({**s, "level": "alarm"}, 25, False) == "dashboard"
    assert tft.choose_page(s, 5, True) == "terminal"


def test_keyboard():
    k = term.key_text
    assert (k(30, False, False, False), k(30, True, False, False), k(30, False, False, True)) == ("a", "A", "A")
    assert k(46, False, True, False) == "\x03" and k(2, True, False, False) == "!" and k(28, 0, 0, 0) == "\r"


def test_web_is_read_only_for_visitors(trained):
    hub, eng = fresh(trained, 7)
    srv = web.make_server(eng, 0, "127.0.0.1")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    get = lambda p: urllib.request.urlopen(base + p, timeout=5)
    assert json.load(get("/api/state"))["ready"] and len(json.load(get("/api/history"))) == 40
    assert b"Bridge Health Monitor" in get("/").read()
    for bad in ("/../settings.py", "/nope"):
        with pytest.raises(urllib.error.HTTPError):
            get(bad)
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(base + "/api/command", b"gate_close", timeout=5)
    assert e.value.code == 403
    srv.shutdown()


def test_model_survives_saving(trained, tmp_path):
    trained.save(tmp_path / "m.pkl")
    assert models.load_model(tmp_path / "m.pkl").info == trained.info
    assert models.load_model(tmp_path / "none.pkl") is None
