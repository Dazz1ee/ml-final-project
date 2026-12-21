import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .evaluate import predict_scores
from .features import ORIGIN, attach_orders_1h, build_feature_frame
from .train import apply_platt, load_config, load_splits

ROOT = Path(__file__).resolve().parent.parent


def route(user_id, share):
    # устойчивое назначение пользователя по хешу, как в лабораторной о canary
    digest = hashlib.sha256(user_id.encode()).digest()
    value = int.from_bytes(digest[:8], "big") / 2 ** 64
    return value < share


def psi(current, reference, bins=10):
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges = np.r_[-np.inf, edges[1:-1], np.inf]
    c = np.histogram(current, edges)[0] + 0.5
    r = np.histogram(reference, edges)[0] + 0.5
    c, r = c / c.sum(), r / r.sum()
    return float(((c - r) * np.log(c / r)).sum())


class PredictError(RuntimeError):
    pass


def rollback_rule(prev_err, cur_err, prev_n, cur_n, limit, min_n):
    # автооткат технического сбоя: доля ошибок выше лимита два окна подряд,
    # в каждом достаточно наблюдений; иначе удержание или ожидание
    if cur_err <= limit:
        return "continue", "ok"
    if prev_n < min_n or cur_n < min_n:
        return "wait", "insufficient_observations"
    if prev_err > limit:
        return "rollback", "v2_error_rate_two_windows"
    return "hold", "v2_error_rate_high_first_window"


def make_scorer(artifact, calibrator):
    def score(frame):
        return apply_platt(calibrator, predict_scores(artifact, frame))
    return score


def replay(cfg=None, out_prefix=""):
    train_cfg = cfg or load_config()
    with (ROOT / "configs" / "release.json").open(encoding="utf-8") as handle:
        rel = json.load(handle)
    orders = pd.read_csv(ROOT / "data" / "orders.csv.gz")
    orders = attach_orders_1h(orders)
    splits = load_splits(orders, train_cfg, ORIGIN)
    stream = splits["replay"].sort_values("event_ts").reset_index(drop=True)
    X = build_feature_frame(stream)
    train_ref = build_feature_frame(splits["train"]).sample(
        min(rel["monitor"]["ref_sample"], len(splits["train"])), random_state=2026)

    bundle_v2 = joblib.load(ROOT / "artifacts" / "bundle.joblib")
    with (ROOT / "artifacts" / "manifest.json").open(encoding="utf-8") as handle:
        json.load(handle)
    # v1 — предыдущая ступень (логрег), v2 — выбранный кандидат из бандла
    v1_artifact = {"kind": "logreg", **_fit_logreg(splits, train_cfg)}
    score_v1 = make_scorer(v1_artifact, {"a": 1.0, "b": 0.0})
    score_v2 = make_scorer(bundle_v2["artifact"], bundle_v2["calibrator"])
    thr_v2 = bundle_v2["threshold"]
    thr_v1 = float(np.quantile(score_v1(build_feature_frame(splits["valid_a"])),
                               1 - train_cfg["check_budget_share"]))

    incident = rel["incident"]
    w = rel["window_requests"]
    n_windows = int(np.ceil(len(stream) / w))
    # фазы потока: тень -> канарейка -> инциденты -> откат -> восстановление
    shadow_until = 1
    break_start, break_end = 2, 3
    shift_start = 2
    bug_start = 3
    rollback_at = None

    journal = []
    rows_stream = []
    for wi in range(n_windows):
        chunk = stream.iloc[wi * w:(wi + 1) * w]
        Xc = X.iloc[wi * w:(wi + 1) * w]
        phase_shadow = wi < shadow_until
        lat_v1, lat_v2 = [], []
        err_v1 = err_v2 = miss = 0
        n_v1 = n_v2 = 0
        checks_v2 = 0
        served_device, served_age = [], []
        seen_break = break_start <= wi < break_end
        seen_shift = wi >= shift_start
        seen_bug = wi >= bug_start and rollback_at is None
        for pos, (idx, row) in enumerate(chunk.iterrows()):
            feats = Xc.iloc[[pos]]
            if seen_break and pos % 100 < int(100 * incident["contract_break_share"]):
                miss += 1
                feats = feats.copy()
                feats["device_risk"] = np.nan
            if seen_shift:
                feats = feats.copy()
                if row["account_age_days"] < 30 or pos % 5 == 0:
                    feats["account_age_days"] = feats["account_age_days"] * 0.4
                feats["device_risk"] = feats["device_risk"] + incident["device_shift_add"]
            t0 = time.perf_counter()
            s1 = float(score_v1(feats)[0])
            lat_v1.append((time.perf_counter() - t0) * 1000)
            s2 = None
            v2_serving = not phase_shadow and route(row["user_id"], rel["canary_share"])
            if rollback_at is None:
                t0 = time.perf_counter()
                if seen_bug and pos % 100 < int(100 * incident["v2_error_share_after_bug"]):
                    if v2_serving:
                        err_v2 += 1
                else:
                    s2 = float(score_v2(feats)[0])
                lat_v2.append((time.perf_counter() - t0) * 1000)
            to_v2 = v2_serving and rollback_at is None
            if phase_shadow:
                applied = bool(s1 >= thr_v1)
                n_v1 += 1
                checks_v2 += int(s2 is not None and s2 >= thr_v2)
            elif to_v2:
                applied = bool(s2 is not None and s2 >= thr_v2)
                n_v2 += 1
                checks_v2 += int(applied)
            else:
                applied = bool(s1 >= thr_v1)
                n_v1 += 1
            rows_stream.append({"order_id": row["order_id"], "user_id": row["user_id"],
                                "served": ("shadow" if phase_shadow else
                                           ("v2" if to_v2 else "v1")),
                                "score_v2": s2, "applied_review": int(applied),
                                "label": row["label"]})
            served_device.append(float(feats["device_risk"].iloc[0]))
            served_age.append(float(feats["account_age_days"].iloc[0]))
        obs = {
            "window": wi, "n": len(chunk), "n_v1": n_v1, "n_v2": n_v2,
            "error_rate_v1": round(err_v1 / max(n_v1, 1), 4),
            "error_rate_v2": round(err_v2 / max(n_v2, 1), 4),
            "missing_feature_rate": round(miss / len(chunk), 4),
            "p95_v1_ms": round(float(np.quantile(lat_v1, 0.95)), 3) if lat_v1 else None,
            "p95_v2_ms": round(float(np.quantile(lat_v2, 0.95)), 3) if lat_v2 else None,
            "check_share_v2_stream": round(checks_v2 / (len(chunk) if phase_shadow else max(n_v2, 1)), 4),
            "psi_device": round(psi(np.asarray(served_device), train_ref["device_risk"].to_numpy()), 4),
            "psi_age": round(psi(np.asarray(served_age), train_ref["account_age_days"].to_numpy()), 4),
        }
        journal.append(obs)

        verdict, reason = "continue", "ok"
        if obs["missing_feature_rate"] > rel["monitor"]["missing_feature_alert"]:
            verdict, reason = "hold", "data_quality_missing_feature"
        elif rollback_at is not None:
            if wi == rollback_at + 1 and obs["error_rate_v1"] <= rel["error_rate_limit"]:
                verdict, reason = "recovery_confirmed", "clean_window_after_rollback"
        elif obs["error_rate_v2"] > rel["error_rate_limit"]:
            prev = journal[wi - 1] if wi else {"error_rate_v2": 0.0, "n_v2": 0}
            verdict, reason = rollback_rule(prev["error_rate_v2"], obs["error_rate_v2"],
                                            prev["n_v2"], obs["n_v2"],
                                            rel["error_rate_limit"], rel["min_version_requests"])
        obs["verdict"], obs["reason"] = verdict, reason
        if verdict == "rollback" and rollback_at is None:
            rollback_at = wi
        if (obs["psi_device"] > rel["monitor"]["psi_warn"]
                or obs["psi_age"] > rel["monitor"]["psi_warn"]):
            obs["drift_signal"] = "psi_above_warn_composition_shifted"
    pd.DataFrame(rows_stream).to_csv(ROOT / "reports" / f"replay_stream{out_prefix}.csv", index=False)
    with (ROOT / "reports" / f"replay_journal{out_prefix}.jsonl").open("w", encoding="utf-8") as handle:
        for entry in journal:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return journal, rollback_at


def _fit_logreg(splits, cfg):
    from sklearn.linear_model import LogisticRegression
    train = splits["train"]
    X = build_feature_frame(train)
    num = ["log_amount", "account_age_days", "orders_1h", "device_risk"]
    scaler = {"mean": {c: float(X[c].mean()) for c in num},
              "std": {c: float(X[c].std(ddof=0)) or 1.0 for c in num}}
    Xs = X.copy()
    for c in num:
        Xs[c] = (X[c] - scaler["mean"][c]) / scaler["std"][c]
    mdl = LogisticRegression(C=cfg["ladder"]["logreg"]["C"],
                             max_iter=cfg["ladder"]["logreg"]["max_iter"],
                             random_state=cfg["random_state"])
    mdl.fit(Xs, train["label"].to_numpy())
    return {"scaler": scaler, "coef": mdl.coef_.tolist(),
            "intercept": float(mdl.intercept_[0])}


if __name__ == "__main__":
    j, rb = replay()
    print("rollback window:", rb, "| windows:", len(j))
