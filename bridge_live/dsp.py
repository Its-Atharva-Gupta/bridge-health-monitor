"""Turns raw sensor signals into the numbers the models and dashboards use."""
import math

import numpy as np

FS = 500.0


def tilt_deg(acc_mean, cal):
    """Tilt along the bridge in degrees, relative to the calibrated empty bridge."""
    if cal is None or acc_mean is None:
        return None
    i, k, z = cal["axis"], cal["vertical"], cal["zero"]
    a = math.degrees(math.atan2(acc_mean[i], acc_mean[k]) - math.atan2(z[i], z[k]))
    return (a + 180.0) % 360.0 - 180.0


def grams(value, curve):
    """Sensor value to grams through the calibration points (straight lines between them)."""
    if value is None or not curve or len(curve) < 2:
        return None
    pts = sorted(curve)
    x, y = np.array(pts, float).T
    if value <= x[0] or value >= x[-1]:                # beyond the ends: continue the last line
        a, b = (0, 1) if value <= x[0] else (-2, -1)
        return float(y[a] + (value - x[a]) * (y[b] - y[a]) / (x[b] - x[a]))
    return float(np.interp(value, x, y))


def vib_mg(acc):
    """Vibration strength: RMS in milli-g with gravity and slow movement removed."""
    if acc is None or len(acc) < 50:
        return None
    t = np.linspace(-1, 1, len(acc))
    d = acc - np.mean(acc, axis=0)
    d = d - np.outer(t, t @ d / (t @ t))
    return float(1000 * np.sqrt(np.mean(np.sum(d ** 2, axis=1))))


def ring_frequency(left, right, fs=FS, fmin=8.0, fmax=120.0, agree=0.05):
    """Frequency of a tap's ringing, or None. Both sensors must ring and agree.

    left/right: vertical acceleration, about 2 s, containing the tap.
    """
    peaks = []
    for a in (left, right):
        a = np.asarray(a, float) - np.median(a)
        p = int(np.argmax(np.abs(a)))
        seg = a[p + int(0.02 * fs):p + int(1.2 * fs)]
        noise = np.median(np.abs(a[:max(p - 10, 1)])) if p > 60 else np.median(np.abs(a))
        if len(seg) < 0.5 * fs or np.abs(a[p]) < max(12 * noise, 0.02):
            return None
        w = np.hanning(2 * len(seg))[len(seg):]
        n = 8192
        s = np.abs(np.fft.rfft(seg * w, n))
        f = np.fft.rfftfreq(n, 1 / fs)
        band = np.flatnonzero((f >= fmin) & (f <= fmax))
        j = band[np.argmax(s[band])]
        if s[j] < 6 * np.median(s[band]) or j in (band[0], band[-1]):
            return None                                # a thud, not a clear ring
        y0, y1, y2 = s[j - 1:j + 2]
        peaks.append(f[j] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * fs / n)
    if abs(peaks[0] - peaks[1]) > agree * np.mean(peaks):
        return None
    return float(np.mean(peaks))


class Seismic:
    """STA/LTA earthquake trigger on both sensors, fed with 0.1 s blocks (1-15 Hz band).

    Sideways movement must be stronger than up-and-down movement: a tap or a weight being
    put down makes the deck bounce vertically, and a loaded deck bounces inside this band.
    """
    def __init__(self, cfg, fs=FS):
        from scipy.signal import butter, sosfilt_zi
        self.c, self.fs = cfg, fs
        self.sos = butter(3, [1.0, 15.0], "bandpass", fs=fs, output="sos")
        self.zi0 = sosfilt_zi(self.sos)
        self.zi = [None, None]
        self.lta = [None, None]
        self.sta = [0.0, 0.0]
        self.up = [0.0, 0.0]
        self.age = 0.0
        self.on_for = 0.0
        self.pga = 0.0

    def feed(self, left, right, vertical=(2, 2)):
        """left/right: (n, 3) arrays in g; vertical: which column points up. Returns (shaking now?, peak g of this shaking)."""
        from scipy.signal import sosfilt
        dt = len(left) / self.fs
        peak, hot = [], []
        for i, a in enumerate((left, right)):
            if self.zi[i] is None:
                self.zi[i] = self.zi0[:, :, None] * a[0]
            y, self.zi[i] = sosfilt(self.sos, a, axis=0, zi=self.zi[i])
            up = float(np.mean(y[:, vertical[i]] ** 2))
            e = float(np.mean(np.sum(y ** 2, axis=1)))
            peak.append(float(np.max(np.linalg.norm(y, axis=1))))
            k = min(1.0, dt / self.c["sta_s"])
            self.sta[i] += k * (e - self.sta[i])
            self.up[i] += k * (up - self.up[i])
            if self.lta[i] is None:
                self.lta[i] = e
            ratio = math.sqrt(self.sta[i] / max(self.lta[i], 1e-9))
            loud = ratio > self.c["on_ratio"]
            hot.append(loud and self.up[i] < 0.5 * self.sta[i])
            if not loud:                               # background is frozen during shaking
                k = min(1.0, dt / min(self.c["lta_s"], max(self.age, dt)))
                self.lta[i] += k * (e - self.lta[i])
        self.age += dt
        if all(hot) and self.age > 5:
            self.on_for += dt
            self.pga = max(self.pga, min(peak))        # the weaker sensor: both must feel it
        else:
            self.on_for, self.pga = 0.0, 0.0
        active = self.on_for >= self.c["min_s"]
        return active, (self.pga if active else 0.0)


def mmi(pga_g):
    """Felt intensity from peak acceleration (Wald et al. 1999)."""
    if pga_g <= 0:
        return 1.0
    g = math.log10(pga_g * 980.665)
    v = 3.66 * g - 1.66
    return float(np.clip(v if v >= 5 else 2.20 * g + 1.00, 1, 10))


def tick_kind(clip, fs):
    """Physics rule for a piezo event: short and high-pitched = crack-like, else impact.
    Not validated on real cracks."""
    s = np.abs(np.fft.rfft(clip * np.hanning(len(clip)))) ** 2
    f = np.fft.rfftfreq(len(clip), 1 / fs)
    total = s.sum() + 1e-20
    centroid, high = (f * s).sum() / total, s[f > 5000].sum() / total
    return "crack-like" if centroid > 4000 and high > 0.35 else "impact"
