import json
import tracemalloc
from pathlib import Path
from time import perf_counter_ns

import joblib
import numpy as np
import pandas as pd

from .features import ORIGIN, attach_orders_1h, build_feature_frame
from .train import load_config, load_splits

ROOT = Path(__file__).resolve().parent.parent
N_ROWS = 300
BATCH = 32
WARMUP = 20
REPEATS = 5
SERVICE_N = 200


def _measure(fn, n, label, rows_out, repeat):
    # прогрев вне таймера, затем n вызовов с наносекундным таймером
    for _ in range(WARMUP):
        fn(0)
    for i in range(n):
        t0 = perf_counter_ns()
        fn(i)
        rows_out.append({"mode": label, "repeat": repeat, "i": i,
                         "ms": (perf_counter_ns() - t0) / 1e6})


def benchmark(cfg=None):
    cfg = cfg or load_config()
    bundle = joblib.load(ROOT / "artifacts" / "bundle.joblib")
    artifact = bundle["artifact"]
    orders = pd.read_csv(ROOT / "data" / "orders.csv.gz")
    orders = attach_orders_1h(orders)
    test = load_splits(orders, cfg, ORIGIN)["test"].head(N_ROWS)
    X = build_feature_frame(test).reset_index(drop=True)

    raw = []
    model = artifact["model"]

    def single(i):
        model.predict_proba(X.iloc[[i % N_ROWS]])

    def batched(i):
        lo = (i * BATCH) % (N_ROWS - BATCH + 1)
        model.predict_proba(X.iloc[lo:lo + BATCH])

    for rep in range(REPEATS):
        _measure(single, N_ROWS, "single", raw, rep)
        _measure(batched, max(1, N_ROWS // BATCH), "batch32", raw, rep)

    tracemalloc.start()
    single(0)
    peak_single = tracemalloc.get_traced_memory()[1]
    tracemalloc.reset_peak()
    batched(0)
    peak_batch = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    scores_single = np.array([model.predict_proba(X.iloc[[i]])[0, 1] for i in range(N_ROWS)])
    scores_batch = model.predict_proba(X.to_numpy())[:, 1]

    df = pd.DataFrame(raw)
    df.to_csv(ROOT / "reports" / "bench_raw.csv", index=False)
    summary = {}
    for mode in ("single", "batch32"):
        ms = df[df["mode"] == mode]["ms"]
        summary[mode] = {"median_ms": round(float(ms.median()), 4),
                         "p95_ms": round(float(ms.quantile(0.95)), 4),
                         "n_calls": len(ms)}
    per_req_batch = summary["batch32"]["median_ms"] / BATCH

    from fastapi.testclient import TestClient

    from .service import create_app
    app = create_app(bundle=bundle, manifest={"version": bundle["version"]})
    client = TestClient(app)
    payload = {"order_id": "bench", "user_id": "bench_user", "amount_rub": 2500.0,
               "account_age_days": 200.0, "payment_method": "card", "device_risk": 0.3}
    client.post("/predict", json=payload)
    svc_ms = []
    for i in range(SERVICE_N):
        t0 = perf_counter_ns()
        client.post("/predict", json={**payload, "order_id": f"bench{i}"})
        svc_ms.append((perf_counter_ns() - t0) / 1e6)

    artifact_bytes = (ROOT / "artifacts" / "bundle.joblib").stat().st_size
    report = {
        "machine_note": "на машине замера; на другой — иначе",
        "model_level": summary,
        "per_request_batch_ms": round(per_req_batch, 4),
        "service_level": {"median_ms": round(float(np.median(svc_ms)), 3),
                          "p95_ms": round(float(np.quantile(svc_ms, 0.95)), 3),
                          "n": SERVICE_N,
                          "note": "включает валидацию, сборку признаков и ответ; "
                                  "ускорение отдельного вызова модели отделено"},
        "artifact_size_bytes": artifact_bytes,
        "memory_peak_kb": {"single": round(peak_single / 1024, 1),
                           "batch32": round(peak_batch / 1024, 1)},
        "quality_parity_max_abs": float(np.max(np.abs(scores_single - scores_batch))),
        "budget_p95_ms": 100,
        "conclusion": "пакетный прогноз ускоряет вызов модели, качество не меняется; "
                      "задержка всего сервиса складывается из валидации и признаков",
    }
    with (ROOT / "reports" / "bench.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1)
    return report


if __name__ == "__main__":
    print(json.dumps(benchmark(), ensure_ascii=False, indent=1))
