import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .evaluate import ece, predict_scores
from .features import FEATURES, ORIGIN, attach_orders_1h, build_feature_frame
from .train import apply_platt, cost_rub, fit_platt, load_config, load_splits

ROOT = Path(__file__).resolve().parent.parent


def retrain(cfg=None):
    # один локальный цикл обновления: кандидат учится на удлинённом периоде,
    # проверяется на том же замороженном тесте, при неудаче действующая остаётся
    cfg = cfg or load_config()
    orders = pd.read_csv(ROOT / "data" / "orders.csv.gz")
    orders = attach_orders_1h(orders)
    splits = load_splits(orders, cfg, ORIGIN)

    current = joblib.load(ROOT / "artifacts" / "bundle.joblib")
    with (ROOT / "artifacts" / "manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)

    grow = pd.concat([splits["train"], splits["valid_a"]]).sort_values("event_ts")
    X_grow, y_grow = build_feature_frame(grow), grow["label"].to_numpy()
    params = cfg["ladder"]["hgb"]
    candidate_model = HistGradientBoostingClassifier(
        max_iter=params["max_iter"], learning_rate=params["learning_rate"],
        max_depth=params["max_depth"], l2_regularization=params["l2"],
        random_state=cfg["random_state"])
    candidate_model.fit(X_grow, y_grow)
    candidate_artifact = {"kind": "hgb", "params": params, "model": candidate_model}

    vb = splits["valid_b"]
    X_vb = build_feature_frame(vb)
    cal = fit_platt(predict_scores(candidate_artifact, X_vb), vb["label"].to_numpy())
    thr = float(np.quantile(apply_platt(cal, predict_scores(candidate_artifact, X_vb)),
                            1 - cfg["check_budget_share"]))

    test = splits["test"]
    X_test, y = build_feature_frame(test), test["label"].to_numpy()
    cur_scores = apply_platt(current["calibrator"],
                             predict_scores(current["artifact"], X_test))
    cand_scores = apply_platt(cal, predict_scores(candidate_artifact, X_test))
    cur_flags = (cur_scores >= current["threshold"]).astype(int)
    cand_flags = (cand_scores >= thr).astype(int)
    cur_cost = cost_rub(y, cur_flags, cfg)
    cand_cost = cost_rub(y, cand_flags, cfg)
    ece_cur, _ = ece(cur_scores, y)
    ece_cand, _ = ece(cand_scores, y)

    checks = {
        "cost_not_worse": bool(cand_cost["cost"] <= cur_cost["cost"]),
        "check_share_within_budget": bool(float(cand_flags.mean()) <= cfg["check_budget_share"] + 1e-9),
        "calibration_not_worse": bool(ece_cand <= ece_cur + 0.0005),
    }
    promoted = all(checks.values())
    version = manifest["version"] + "-r1" if promoted else manifest["version"]

    journal = {
        "trigger": "расписание: начало месяца; источник зрелых меток — подтверждения "
                   "проверок с окном 7 дней",
        "trained_on": "дни 1-20 (train + valid_a), метки зрелые",
        "current": {"version": manifest["version"], "cost": cur_cost["cost"],
                    "recall": cur_cost["recall"], "ece": round(ece_cur, 5)},
        "candidate": {"version": version, "cost": cand_cost["cost"],
                      "recall": cand_cost["recall"], "ece": round(ece_cand, 5),
                      "check_share": round(float(cand_flags.mean()), 4)},
        "checks": checks,
        "decision": "promote" if promoted else "keep_current",
        "responsible": "дежурный ML-инженер по журналу решения",
        "rollback_path": "artifacts/bundle_prev.joblib — предыдущий комплект, "
                         "возврат одной командой копирования",
    }
    if promoted:
        shutil.copy(ROOT / "artifacts" / "bundle.joblib", ROOT / "artifacts" / "bundle_prev.joblib")
        bundle = {"version": version, "kind": "hgb", "artifact": candidate_artifact,
                  "calibrator": cal, "threshold": thr,
                  "feature_order": FEATURES, "chosen_by": "retrain cycle"}
        joblib.dump(bundle, ROOT / "artifacts" / "bundle.joblib")
        manifest.update({"version": version,
                         "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                         "threshold": round(thr, 6),
                         "chosen_model": "hgb (retrain, train+valid_a)"})
        with (ROOT / "artifacts" / "manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=1)
    with (ROOT / "reports" / "retrain.json").open("w", encoding="utf-8") as handle:
        json.dump(journal, handle, ensure_ascii=False, indent=1)
    return journal


if __name__ == "__main__":
    print(json.dumps(retrain(), ensure_ascii=False, indent=1))
