import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import ORIGIN, attach_orders_1h, build_feature_frame
from .train import LadderModel, apply_platt, cost_rub, load_config, load_splits

ROOT = Path(__file__).resolve().parent.parent
DAY = 86400


def predict_scores(artifact, frame):
    # единая точка входа: артефакт из бандла -> вероятности на кадре признаков
    kind = artifact["kind"]
    if kind == "rule":
        mdl = LadderModel("rule", artifact["params"], 0)
        return mdl.score(frame)
    if kind == "logreg":
        num = ["log_amount", "account_age_days", "orders_1h", "device_risk"]
        X = frame.copy()
        for col in num:
            X[col] = (X[col] - artifact["scaler"]["mean"][col]) / artifact["scaler"]["std"][col]
        z = X.to_numpy() @ np.asarray(artifact["coef"][0]) + artifact["intercept"]
        return 1.0 / (1.0 + np.exp(-z))
    return artifact["model"].predict_proba(frame)[:, 1]


def ece(scores, y, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    total, acc = 0.0, []
    for lo, hi in itertools.pairwise(edges):
        mask = (scores >= lo) & (scores < hi) if hi < 1 else (scores >= lo) & (scores <= hi)
        if not mask.any():
            acc.append({"bin": round(lo, 1), "n": 0})
            continue
        conf = float(scores[mask].mean())
        obs = float(y[mask].mean())
        total += mask.sum() / len(scores) * abs(conf - obs)
        acc.append({"bin": round(lo, 1), "n": int(mask.sum()),
                    "mean_score": round(conf, 4), "observed": round(obs, 4)})
    return total, acc


def bootstrap_cost_diff(y, flags_a, flags_b, users, cfg, repeats, seed):
    # интервал разности стоимостей; единица пересэмплирования — пользователь
    rng = np.random.default_rng(seed)
    uniq = np.unique(users)
    user_pos = {u: np.flatnonzero(users == u) for u in uniq}
    diffs = []
    for _ in range(repeats):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([user_pos[u] for u in pick])
        ca = cost_rub(y[idx], flags_a[idx], cfg)["cost"]
        cb = cost_rub(y[idx], flags_b[idx], cfg)["cost"]
        diffs.append(cb - ca)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"diff_mean": round(float(np.mean(diffs)), 0),
            "ci_low": round(float(lo), 0), "ci_high": round(float(hi), 0),
            "unit": "user", "repeats": repeats}


def evaluate(cfg=None, bundle_path=None):
    cfg = cfg or load_config()
    bundle = joblib.load(bundle_path or ROOT / "artifacts" / "bundle.joblib")
    orders = pd.read_csv(ROOT / "data" / "orders.csv.gz")
    orders = attach_orders_1h(orders)
    splits = load_splits(orders, cfg, ORIGIN)
    test = splits["test"]
    X_test = build_feature_frame(test)
    y = test["label"].to_numpy()
    users = test["user_id"].to_numpy()

    raw = predict_scores(bundle["artifact"], X_test)
    scores = apply_platt(bundle["calibrator"], raw)
    threshold = bundle["threshold"]
    flags_model = (scores >= threshold).astype(int)

    rule_artifact = {"kind": "rule", "params": cfg["ladder"]["rule"]}
    rule_sc = predict_scores(rule_artifact, X_test)
    rule_cal = {"a": 1.0, "b": 0.0}
    rule_scores = apply_platt(rule_cal, rule_sc)
    rule_thr = float(np.quantile(rule_scores, 1 - cfg["check_budget_share"]))
    flags_rule = (rule_scores >= rule_thr).astype(int)

    model_stats = cost_rub(y, flags_model, cfg)
    rule_stats = cost_rub(y, flags_rule, cfg)
    month_scale = 200000 / len(test)

    report = {
        "test_window": "дни 23-30, метки зрелые к концу генерации",
        "n": len(test), "fraud": model_stats["n_fraud"],
        "threshold_frozen_from_valid_a": round(threshold, 6),
        "check_share_model": round(float(flags_model.mean()), 4),
        "check_share_rule": round(float(flags_rule.mean()), 4),
        "model": {k: model_stats[k] for k in ("cost", "fn", "fp", "recall")},
        "rule": {k: rule_stats[k] for k in ("cost", "fn", "fp", "recall")},
        "cost_month_200k": {"model": round(model_stats["cost"] * month_scale, 0),
                            "rule": round(rule_stats["cost"] * month_scale, 0),
                            "no_checks": round(model_stats["n_fraud"] * month_scale * cfg["cost_fn_rub"], 0)},
        "bootstrap_model_minus_rule": bootstrap_cost_diff(
            y, flags_model, flags_rule, users, cfg,
            cfg["bootstrap_repeats"], cfg["bootstrap_seed"]),
    }

    ece_raw, _bins_raw = ece(raw, y, cfg["calibration_bins"])
    ece_cal, bins_cal = ece(scores, y, cfg["calibration_bins"])
    report["calibration"] = {"ece_before": round(ece_raw, 4), "ece_after": round(ece_cal, 4),
                             "reliability_after": bins_cal}

    report["slices"] = []
    train = splits["train"]
    for sl in cfg["slices"]:
        col = sl["column"]
        if sl["kind"] == "lt":
            mask = test[col] < sl["value"]
        elif sl["kind"] == "eq":
            mask = test[col] == sl["value"]
        else:
            thr = float(np.quantile(train[col], sl["value"]))
            mask = test[col] > thr
        if mask.sum() == 0 or y[mask].sum() == 0:
            report["slices"].append({"name": sl["name"], "n": int(mask.sum()), "fraud": int(y[mask].sum())})
            continue
        st = cost_rub(y[mask], flags_model[mask], cfg)
        report["slices"].append({"name": sl["name"], "n": int(mask.sum()), "fraud": st["n_fraud"],
                                 "recall": st["recall"], "flagged": st["flagged"],
                                 "cost": st["cost"]})

    with (ROOT / "reports" / "offline.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1)
    return report


if __name__ == "__main__":
    print(evaluate())
