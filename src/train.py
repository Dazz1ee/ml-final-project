import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from .features import FEATURES, NUMERIC, ORIGIN, attach_orders_1h, build_feature_frame

ROOT = Path(__file__).resolve().parent.parent
DAY = 86400


def load_config():
    with (ROOT / "configs" / "train.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_hash():
    digest = hashlib.sha256()
    for path in sorted((ROOT / "src").glob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def load_splits(orders, cfg, origin):
    bounds = cfg["splits_days"]

    def part(name):
        lo, hi = bounds[name]
        return orders[(orders["event_ts"] - origin >= (lo - 1) * DAY)
                      & (orders["event_ts"] - origin < hi * DAY)].copy()

    return {name: part(name) for name in bounds}


def rule_scores(frame, params):
    # мультипликативное правило: риск устройства, усиленный частотой заказов;
    # результат всегда в [0, 1), верхний хвост не склеивается калибровкой
    return ((params["score_device_w"]
             + params["score_orders_w"] * np.minimum(frame["orders_1h"].to_numpy(), 4.0))
            * frame["device_risk"].to_numpy())


def cost_rub(y_true, flagged, cfg):
    fn = int(((y_true == 1) & (flagged == 0)).sum())
    fp = int(((y_true == 0) & (flagged == 1)).sum())
    n_fraud = int((y_true == 1).sum())
    return {"cost": fn * cfg["cost_fn_rub"] + fp * cfg["cost_fp_rub"],
            "fn": fn, "fp": fp, "flagged": int(flagged.sum()), "n_fraud": n_fraud,
            "recall": round(1 - fn / n_fraud, 4) if n_fraud else None}


class LadderModel:
    # обёртка: единый протокол score() для правила и двух моделей

    def __init__(self, kind, params, random_state):
        self.kind = kind
        self.params = params
        self.random_state = random_state
        self.scaler = None
        self.model = None

    def fit(self, X, y):
        if self.kind == "rule":
            return self
        if self.kind == "logreg":
            self.scaler = {"mean": X[NUMERIC].mean(), "std": X[NUMERIC].std(ddof=0).replace(0.0, 1.0)}
            X_fit = self._scale(X)
            self.model = LogisticRegression(C=self.params["C"], max_iter=self.params["max_iter"],
                                            random_state=self.random_state)
        else:
            self.model = HistGradientBoostingClassifier(
                max_iter=self.params["max_iter"], learning_rate=self.params["learning_rate"],
                max_depth=self.params["max_depth"], l2_regularization=self.params["l2"],
                random_state=self.random_state)
            X_fit = X
        self.model.fit(X_fit, y)
        return self

    def _scale(self, X):
        Xs = X.copy()
        for col in NUMERIC:
            Xs[col] = (X[col] - self.scaler["mean"][col]) / self.scaler["std"][col]
        return Xs

    def score(self, X):
        if self.kind == "rule":
            return rule_scores(X, self.params)
        Xs = self._scale(X) if self.kind == "logreg" else X
        return self.model.predict_proba(Xs)[:, 1]

    def to_artifact(self):
        if self.kind == "logreg":
            return {"kind": "logreg", "scaler": {"mean": self.scaler["mean"].to_dict(),
                                                 "std": self.scaler["std"].to_dict()},
                    "coef": self.model.coef_.tolist(), "intercept": float(self.model.intercept_[0]),
                    "params": self.params}
        if self.kind == "hgb":
            return {"kind": "hgb", "params": self.params, "model": self.model}
        return {"kind": "rule", "params": self.params}


def fit_platt(scores, y):
    # калибровка Платта на отдельной части валидации
    logit = np.log(np.clip(scores, 1e-6, 1 - 1e-6) / (1 - np.clip(scores, 1e-6, 1 - 1e-6)))
    cal = LogisticRegression(C=1e6, max_iter=200)
    cal.fit(logit.reshape(-1, 1), y)
    return {"a": float(cal.coef_[0][0]), "b": float(cal.intercept_[0])}


def apply_platt(cal, scores):
    logit = np.log(np.clip(scores, 1e-6, 1 - 1e-6) / (1 - np.clip(scores, 1e-6, 1 - 1e-6)))
    z = cal["a"] * logit + cal["b"]
    return 1.0 / (1.0 + np.exp(-z))


def train(data_path=None, cfg=None, version="antifraud-2026.11.1"):
    cfg = cfg or load_config()
    orders = pd.read_csv(data_path or ROOT / "data" / "orders.csv.gz")
    orders = attach_orders_1h(orders)
    splits = load_splits(orders, cfg, ORIGIN)

    train_df, va, vb = splits["train"], splits["valid_a"], splits["valid_b"]
    X_train, y_train = build_feature_frame(train_df), train_df["label"].to_numpy()
    budget = cfg["check_budget_share"]

    ladder = {}
    for kind in ("rule", "logreg", "hgb"):
        ladder[kind] = LadderModel(kind, cfg["ladder"][kind], cfg["random_state"]).fit(X_train, y_train)

    report = {"version": version, "splits": {}, "valid_a": {}}
    for name, df in splits.items():
        ready = df["label"].isin([0, 1]).sum()
        report["splits"][name] = {"rows": len(df), "labeled": int(ready),
                                  "immature_excluded": int(len(df) - ready),
                                  "fraud": int((df["label"] == 1).sum())}

    X_va = build_feature_frame(va)
    y_va = va["label"].to_numpy()
    chosen, chosen_cost = None, None
    for kind, mdl in ladder.items():
        raw = mdl.score(X_va)
        cal = fit_platt(mdl.score(build_feature_frame(vb)), vb["label"].to_numpy())
        scores = apply_platt(cal, raw)
        threshold = float(np.quantile(scores, 1 - budget))
        flagged = (scores >= threshold).astype(int)
        stats = cost_rub(y_va, flagged, cfg)
        stats.update({"threshold": round(threshold, 6), "check_share": round(float(flagged.mean()), 4)})
        report["valid_a"][kind] = stats
        if not stats["n_fraud"]:
            continue
        if chosen_cost is None or stats["cost"] < chosen_cost:
            chosen, chosen_cost = kind, stats["cost"]
    if chosen is None:
        raise ValueError("ни одна ступень не оценима: нет зрелых меток на valid_a")

    artifact = ladder[chosen].to_artifact()
    raw_va = ladder[chosen].score(X_va)
    cal = fit_platt(ladder[chosen].score(build_feature_frame(vb)), vb["label"].to_numpy())
    threshold = float(np.quantile(apply_platt(cal, raw_va), 1 - budget))
    bundle = {"version": version, "kind": chosen, "artifact": artifact,
              "calibrator": cal, "threshold": threshold,
              "feature_order": FEATURES, "chosen_by": "valid_a cost"}
    art_dir = ROOT / "artifacts"
    art_dir.mkdir(exist_ok=True)
    joblib.dump(bundle, art_dir / "bundle.joblib")

    manifest = {
        "version": version,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "chosen_model": chosen,
        "threshold": round(threshold, 6),
        "check_budget_share": budget,
        "splits": report["splits"],
        "valid_a": report["valid_a"],
        "feature_order": FEATURES,
        "label_delay_days": 7,
        "data_sha256": sha256_file(data_path or ROOT / "data" / "orders.csv.gz"),
        "train_config_sha256": sha256_file(ROOT / "configs" / "train.json"),
        "code_hash": code_hash(),
        "seed": cfg["random_state"],
        "sklearn_note": "версии зависимостей в requirements.txt",
    }
    with (art_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=1)
    with (ROOT / "reports" / "ladder.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1)
    return manifest


if __name__ == "__main__":
    print(train())
