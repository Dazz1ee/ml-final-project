import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import ORIGIN
from .train import cost_rub, load_config

ROOT = Path(__file__).resolve().parent.parent
DAY = 86400


def cohorts(stream, as_of):
    # когорты по дню прогноза; зрелость метки — 7 дней после события
    df = stream.copy()
    df["day"] = ((df["event_ts"] - ORIGIN) // DAY + 1).astype(int)
    df["status"] = np.where(df["label_ready_ts"] <= as_of, "ready", "immature")
    rows = []
    for day, grp in df.groupby("day"):
        labeled = grp["label"].isin([0, 1])
        rec = {"day": int(day), "n": len(grp),
               "ready": int((grp["status"] == "ready").sum()),
               "label_known_share": round(float(labeled.mean()), 3)}
        ready = grp[grp["status"] == "ready"]
        if len(ready) and ready["label"].isin([0, 1]).any():
            y = ready["label"].to_numpy()
            flagged = ready["applied_review"].to_numpy()
            cfg = {"cost_fn_rub": 8000, "cost_fp_rub": 150}
            st = cost_rub(y, flagged, cfg)
            rec.update({"fraud": st["n_fraud"], "recall_applied": st["recall"]})
        rows.append(rec)
    return rows


def monitor(cfg=None):
    cfg = cfg or load_config()
    journal = [json.loads(line) for line
               in (ROOT / "reports" / "replay_journal.jsonl").read_text(encoding="utf-8").splitlines()]
    stream = pd.read_csv(ROOT / "reports" / "replay_stream.csv")

    immediate = []
    for entry in journal:
        signals = []
        if entry["missing_feature_rate"] > 0.02:
            signals.append("data_quality_missing_feature")
        if entry["error_rate_v2"] > 0.01:
            signals.append("v2_error_rate")
        if "drift_signal" in entry:
            signals.append("psi_drift_composition")
        if signals:
            immediate.append({"window": entry["window"], "signals": signals,
                              "observations_v2": entry["n_v2"],
                              "action": entry["verdict"]})

    as_of = int(stream["event_ts"].max()) if "event_ts" in stream else None
    orders = pd.read_csv(ROOT / "data" / "orders.csv.gz")
    replay_start = cfg["splits_days"]["replay"][0]
    rep = orders[(orders["event_ts"] - ORIGIN >= (replay_start - 1) * DAY)].copy()
    rep = rep.merge(stream[["order_id", "applied_review"]], on="order_id", how="inner")
    as_of = int(rep["event_ts"].max()) + DAY
    cohort_rows = cohorts(rep, as_of)

    report = {
        "immediate_signals": immediate,
        "note_first": "сначала исключена ошибка данных (окно 2: 30% запросов без device_risk), "
                      "затем технический сбой v2 (окна 3-4) -> автооткат; PSI-сдвиг состава "
                      "зафиксирован отдельно и падением качества не объявлялся",
        "delayed_quality": {
            "label_delay_days": 7,
            "cohorts": cohort_rows,
            "ready_share": round(float(np.mean([r["ready"] / r["n"] for r in cohort_rows])), 3),
            "note": "качество считается только по зрелым когортам; для дней ближе к концу "
                    "потока метки ещё не поспели, доли готовности сохранены",
        },
        "verification_bias_note": (
            "метки приходят в первую очередь по проверенным заказам, поэтому полнота "
            "по непроверенным оценивается смещённо; коррекция — выборочный аудит доли "
            "пропущенных заказов отдельным отчётом, в симуляции метки раскрыты всем заказам"),
    }
    with (ROOT / "reports" / "monitor_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1)
    return report


if __name__ == "__main__":
    print(monitor())
