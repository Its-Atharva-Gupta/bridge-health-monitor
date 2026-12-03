"""Three anomaly detectors that learn only the healthy bridge, and vote.

Each second becomes one row of five numbers:
  tilt_l, tilt_r   measured tilt minus the tilt expected for the current load
  vib_l, vib_r     vibration strength (log)
  ticks            piezo events this second (log)
At least 2 of 3 models must call a row unusual.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from . import settings

FEATURES = ["tilt_l", "tilt_r", "vib_l", "vib_r", "ticks"]
RAW = ["load_g", "tilt_l_deg", "tilt_r_deg", "vib_l_mg", "vib_r_mg", "ticks"]
NAMES = {"mahalanobis": "Mahalanobis distance", "forest": "Isolation Forest", "svm": "One-Class SVM"}
MODEL_FILE = settings.ROOT / "data" / "live" / "model.pkl"
VERSION = 1


class _Mahalanobis:
    def fit(self, X):
        self.lw = LedoitWolf().fit(X)
        return self

    def score(self, X):
        return np.sqrt(np.maximum(self.lw.mahalanobis(X), 0))


class _Forest:
    def fit(self, X):
        self.m = IsolationForest(n_estimators=100, max_samples=256, random_state=0).fit(X)
        return self

    def score(self, X):
        return -self.m.score_samples(X)


class _SVM:
    def fit(self, X):
        if len(X) > 2500:                              # keeps training quick on the Pi
            X = X[np.random.default_rng(0).choice(len(X), 2500, replace=False)]
        self.m = OneClassSVM(kernel="rbf", gamma=0.5 / X.shape[1], nu=0.01).fit(X)
        return self

    def score(self, X):
        return -self.m.decision_function(X)


KINDS = {"mahalanobis": _Mahalanobis, "forest": _Forest, "svm": _SVM}


class Detector:
    """fit() on healthy rows, then judge() one row per second."""

    QUANTILE = 0.995                                   # 99.5% of healthy seconds stay below

    def _expected(self, load, which):
        return np.polyval(self.curves[which], np.asarray(load, float) / 1000.0)

    def _features(self, df):
        return np.column_stack([
            df.tilt_l_deg - self._expected(df.load_g, "l"),
            df.tilt_r_deg - self._expected(df.load_g, "r"),
            np.log(df.vib_l_mg.clip(lower=0.1)), np.log(df.vib_r_mg.clip(lower=0.1)),
            np.log1p(df.ticks)]).astype(float)

    def _fit_parts(self, df, floor):
        deg = int(min(2, df.session_load.nunique() - 1))
        self.curves = {s: np.polyfit(df.load_g / 1000.0, df[f"tilt_{s}_deg"], deg) if deg else
                       np.array([df[f"tilt_{s}_deg"].mean()]) for s in "lr"}
        F = self._features(df)
        self.mean = F.mean(0)
        std = F.std(0)
        self.scale = np.maximum(std, floor)
        # Features quieter than their noise floor get artificial noise up to the floor, so
        # no model can become sensitive to changes smaller than the sensors can be trusted on.
        jitter = np.sqrt(np.maximum(floor ** 2 - std ** 2, 0)) / self.scale
        Z = (F - self.mean) / self.scale
        Z = Z + np.random.default_rng(0).normal(size=Z.shape) * jitter
        return {k: cls().fit(Z) for k, cls in KINDS.items()}

    def _scores(self, models, df):
        Z = (self._features(df) - self.mean) / self.scale
        return {k: m.score(Z) for k, m in models.items()}

    def fit(self, df, noise_floor, blocks=10):
        df = df.dropna(subset=RAW).reset_index(drop=True)
        if len(df) < 120:
            raise ValueError(f"only {len(df)} usable seconds of data, need at least 120")
        floor = np.array([noise_floor[f] for f in FEATURES])
        # Thresholds come from seconds the model did not train on. Whole blocks of time are
        # held out, because neighbouring seconds are nearly copies of each other.
        block = np.concatenate([np.arange(n) * blocks // n for n in df.groupby("session", sort=False).size()])
        held = {k: np.zeros(len(df)) for k in KINDS}
        for b in range(blocks):
            test = block == b
            models = self._fit_parts(df[~test], floor)
            for k, s in self._scores(models, df[test]).items():
                held[k][test] = s
        self.threshold = {k: float(np.quantile(s, self.QUANTILE)) for k, s in held.items()}
        self.typical = {k: float(np.median(s)) for k, s in held.items()}
        votes = sum((held[k] > self.threshold[k]).astype(int) for k in KINDS)
        self.models = self._fit_parts(df, floor)
        self.info = {
            "seconds": int(len(df)), "loads_g": sorted(int(x) for x in df.session_load.unique()),
            "max_load_g": float(df.load_g.max()), "min_load_g": float(df.load_g.min()),
            "false_vote_rate": float(np.mean(votes >= 2)),
            "sessions": int(df.session.nunique()), "version": VERSION}
        return self

    def judge(self, raw):
        """raw: dict with the RAW keys. Returns None if a needed value is missing."""
        if any(raw.get(k) is None or not np.isfinite(raw[k]) for k in RAW):
            return None
        df = pd.DataFrame([{k: float(raw[k]) for k in RAW}])
        out = {}
        for k, s in self._scores(self.models, df).items():
            t, m = self.threshold[k], self.typical[k]
            # 0 = typical healthy second, 1 = this model's limit
            level = (float(s[0]) - m) / max(t - m, 1e-9)
            out[k] = {"name": NAMES[k], "level": round(max(level, 0.0), 3), "unusual": bool(s[0] > t)}
        votes = sum(v["unusual"] for v in out.values())
        return {"models": out, "votes": votes, "anomaly": votes >= 2,
                "expected_l": float(self._expected(raw["load_g"], "l")),
                "expected_r": float(self._expected(raw["load_g"], "r"))}

    def save(self, path=MODEL_FILE):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(self))
        tmp.replace(path)


def load_model(path=MODEL_FILE):
    """The saved detector, or None. Only ever loads the file this program wrote itself."""
    try:
        d = pickle.loads(Path(path).read_bytes())
        return d if d.info.get("version") == VERSION else None
    except FileNotFoundError:
        return None
    except Exception as e:
        print(f"saved model could not be loaded ({e}); train again")
        return None
