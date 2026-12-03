"""Draws the 320x240 pictures for the tiny display. Pure drawing: no hardware here.

Design notes: near-black so it reads across a hall; a serif headline because the status is a
sentence, not a gauge; the deck drawn bending with a dot at each real sensor is the one motif;
colour only ever means status.
"""
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 320, 240
INK, LINE, MUTED, TEXT = (16, 18, 20), (52, 56, 60), (160, 163, 160), (242, 240, 233)
COLOR = {"normal": (143, 214, 164), "warning": (245, 184, 61), "alarm": (255, 106, 90), "unknown": (190, 193, 190)}
FONTS = Path(__file__).parent / "fonts"


@lru_cache(None)
def font(name, size, weight=400):
    f = ImageFont.truetype(str(FONTS / name), size)
    if name.startswith("Newsreader"):
        # small-text cut: thicker strokes on a tiny screen. Axis order differs between builds.
        want = {"weight": weight, "optical size": 14}
        axes = [(a["name"].decode() if isinstance(a["name"], bytes) else a["name"]).lower() for a in f.get_variation_axes()]
        f.set_variation_by_axes([want.get(a, 14) for a in axes])
    return f


def serif(size, italic=False):
    return font("Newsreader-Italic.ttf" if italic else "Newsreader.ttf", size, 500)


def sans(size):
    return font("IBMPlexSansCondensed-Medium.ttf", size)


def num(v, fmt="{:.0f}", none="--"):
    return none if v is None else fmt.format(v)


def deg(v):
    return "--" if v is None else "0.0°" if abs(v) < 0.05 else f"{v:+.1f}°"


def wrap(d, text, f, width, lines):
    out, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= width:
            cur = t
        else:
            out.append(cur)
            cur = w
    return (out + [cur])[:lines]


def deck(d, s, x0, x1, y, depth):
    """The deck bending as the two motion sensors feel it (exaggerated)."""
    row, col = s["row"], COLOR[s["level"]]
    tl, tr = row.get("tilt_l_deg"), row.get("tilt_r_deg")
    al, ar = min(abs(tl or 0) / 4, 1.2), min(abs(tr or 0) / 4, 1.2)
    n = 48
    pts = []
    for i in range(n + 1):
        u = i / n
        k = al * (1 - u) + ar * u
        pts.append((x0 + (x1 - x0) * u, y + depth * k * 4 * u * (1 - u)))
    d.line([(x0, y), (x1, y)], fill=LINE, width=1)
    d.line(pts, fill=TEXT, width=3, joint="curve")
    for x in (x0, x1):
        d.polygon([(x, y + 3), (x - 6, y + 14), (x + 6, y + 14)], fill=MUTED)
    ok = {q["id"]: q["status"] == "ok" for q in s["sensors"]}
    for u, name in ((0.25, "mpu_l"), (0.75, "mpu_r")):
        px, py = pts[int(u * n)]
        box = [px - 5, py - 5, px + 5, py + 5]
        d.ellipse(box, fill=col if ok[name] else INK, outline=col if ok[name] else MUTED, width=2)
    g = row.get("load_g")
    if g is not None and g > 25:
        px, py = pts[n // 2]
        r = 5 + min(g, 2200) / 2200 * 8
        d.rectangle([px - r, py - 2 * r, px + r, py - 2], fill=TEXT)


def dashboard(s):
    im = Image.new("RGB", (W, H), INK)
    d = ImageDraw.Draw(im)
    if not s.get("ready"):
        d.text((14, 80), "Starting", font=serif(40, True), fill=TEXT)
        d.text((14, 134), "Waiting for the first readings", font=sans(16), fill=MUTED)
        return im
    col, row, rec = COLOR[s["level"]], s["row"], s["recording"]
    title, reason = s["title"], s["reason"]
    if rec:
        m, sec = divmod(max(rec["left_s"], 0), 60)
        title = f"Learning {rec['load_g']} g"
        reason = ("Settling first. " if rec["settling"] else "") + f"{m}:{sec:02d} left. Do not touch the table."
        col = COLOR["unknown"]
    elif s["next_load_g"] is not None:
        title, reason, col = f"Place {s['next_load_g']} g", "On the centre mark, then send: next", COLOR["unknown"]
    elif s["training"]:
        title, reason, col = "Training", "The models are learning the healthy bridge.", COLOR["unknown"]

    d.rectangle([0, 0, W, 5], fill=col)                # status strip: readable from far away
    size = 38
    while d.textlength(title, font=serif(size, True)) > W - 28:
        size -= 2
    d.text((14, 10), title, font=serif(size, True), fill=col)
    for i, t in enumerate(wrap(d, reason, sans(14), W - 28, 2)):
        d.text((14, 58 + 17 * i), t, font=sans(14), fill=TEXT)
    deck(d, s, 24, W - 24, 118, 26)

    d.line([(14, 160), (W - 14, 160)], fill=LINE)
    f = s["frequency"]
    cells = [(14, "Load, g", num(row["load_g"]), 30), (104, "Tilt L", deg(row["tilt_l_deg"]), 22),
             (172, "Tilt R", deg(row["tilt_r_deg"]), 22), (240, "Last tap, Hz", num(f and f["hz"], "{:.1f}"), 22)]
    for x, label, val, sz in cells:
        d.text((x, 164), label, font=sans(12), fill=MUTED)
        d.text((x, 208), val, font=sans(sz), fill=TEXT, anchor="ls")
    d.line([(14, 215), (W - 14, 215)], fill=LINE)
    v = s["verdict"]
    if v:
        x = 14
        for k, short in (("mahalanobis", "Mahal."), ("forest", "Forest"), ("svm", "SVM")):
            bad = v["models"][k]["unusual"]
            t = f"{short} {'odd' if bad else 'ok'}"
            d.text((x, 219), t, font=sans(13), fill=COLOR["warning"] if bad else MUTED)
            x += d.textlength(t, font=sans(13)) + 12
    else:
        d.text((14, 219), "No model vote", font=sans(13), fill=MUTED)
    tail = "SIMULATED" if s["simulated"] else f"{num(row['temp_c'])}°C  {num(row['rh_pct'])}%"
    d.text((W - 14, 219), tail, font=sans(13), fill=TEXT if s["simulated"] else MUTED, anchor="ra")
    return im


def qr_image(text, box):
    import segno
    m = [list(r) for r in segno.make(text, error="l", micro=False).matrix]
    n = len(m) + 8                                     # quiet zone of 4 on each side
    k = max(1, box // n)
    im = Image.new("RGB", (n * k, n * k), "white")
    d = ImageDraw.Draw(im)
    for y, r in enumerate(m):
        for x, on in enumerate(r):
            if on:
                d.rectangle([(x + 4) * k, (y + 4) * k, (x + 5) * k - 1, (y + 5) * k - 1], fill="black")
    return im


def qr_page(url, wifi=None):
    """wifi: (name, password) when the Pi runs its own hotspot."""
    im = Image.new("RGB", (W, H), INK)
    d = ImageDraw.Draw(im)
    d.text((14, 8), "See it on your phone", font=serif(28, True), fill=TEXT)
    if not url:
        d.text((14, 100), "No network yet", font=sans(20), fill=MUTED)
        return im
    items = [("Open the dashboard", url)]
    if wifi:
        esc = lambda t: "".join(chr(92) + c if c in chr(92) + ";,:" + chr(34) else c for c in t)
        items = [("1. Join the Wi-Fi", f"WIFI:T:WPA;S:{esc(wifi[0])};P:{esc(wifi[1])};;"), ("2. Open the page", url)]
    for i, (label, text) in enumerate(items):
        q = qr_image(text, 150)
        cx = W * (2 * i + 1) // (2 * len(items))
        im.paste(q, (cx - q.width // 2, 48))
        d.text((cx, 202), label, font=sans(15), fill=TEXT, anchor="mt")
    d.text((W // 2, 222), url.replace("http://", ""), font=sans(13), fill=MUTED, anchor="mt")
    return im
