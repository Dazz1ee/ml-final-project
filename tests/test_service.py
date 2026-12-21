import threading

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.evaluate import predict_scores
from src.features import FEATURES
from src.service import FeatureStore, OrderRequest, create_app, load_bundle
from src.train import apply_platt

PAYLOAD = {"order_id": "t1", "user_id": "u_test", "amount_rub": 2500.0,
           "account_age_days": 200.0, "payment_method": "card", "device_risk": 0.3}


class TimeoutStore(FeatureStore):
    def fetch_orders_1h(self, user_id, as_of):
        raise TimeoutError("feature store timeout")


@pytest.fixture(scope="module")
def client():
    bundle, manifest = load_bundle()
    app = create_app(bundle=bundle, manifest=manifest)
    with TestClient(app) as c:
        yield c


def test_ok_request(client):
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] in ("allow", "review")
    assert body["degraded"] is False and body["source"] == "model"
    assert body["model_version"].startswith("antifraud-")


def test_unknown_payment_rejected(client):
    r = client.post("/predict", json={**PAYLOAD, "payment_method": "crypto"})
    assert r.status_code == 422


def test_missing_field_rejected(client):
    r = client.post("/predict", json={k: v for k, v in PAYLOAD.items() if k != "device_risk"})
    assert r.status_code == 422


def test_range_violations_rejected(client):
    assert client.post("/predict", json={**PAYLOAD, "amount_rub": -1}).status_code == 422
    assert client.post("/predict", json={**PAYLOAD, "device_risk": 1.5}).status_code == 422
    assert client.post("/predict", json={**PAYLOAD, "account_age_days": -5}).status_code == 422


def test_service_score_parity_with_offline(client):
    # перестановка признаков невозможна по построению: вектор собирается
    # одной функцией в порядке FEATURES; сверяю ответ сервиса с офлайн-путём
    payload = {**PAYLOAD, "user_id": "u_parity_fresh"}
    r = client.post("/predict", json=payload)
    body = r.json()
    bundle = joblib.load("artifacts/bundle.joblib")
    req = OrderRequest(**payload)
    from src.features import build_feature_row
    row = build_feature_row(req.model_dump(), 0)
    frame = pd.DataFrame([row], columns=FEATURES)
    raw = predict_scores(bundle["artifact"], frame)
    score = float(apply_platt(bundle["calibrator"], np.asarray(raw))[0])
    assert abs(score - body["score"]) < 1e-5


def test_feature_timeout_degrades_with_fallback():
    bundle, manifest = load_bundle()
    app = create_app(bundle=bundle, manifest=manifest, store=TimeoutStore())
    with TestClient(app) as c:
        hit = c.post("/predict", json={**PAYLOAD, "amount_rub": 30000.0,
                                       "account_age_days": 3.0}).json()
        miss = c.post("/predict", json=PAYLOAD).json()
    assert hit["degraded"] is True and hit["reason"] == "feature_timeout"
    assert hit["decision"] == "review" and hit["source"] == "fallback_rule"
    assert miss["degraded"] is True and miss["source"] == "fallback_rule"


def test_queue_limit_rejects_overflow():
    bundle, manifest = load_bundle()
    app = create_app(bundle=bundle, manifest=manifest,
                     store=FeatureStore(latency_ms=120), queue_limit=2)
    results = []

    def call(i):
        with TestClient(app) as c:
            results.append(c.post("/predict",
                                  json={**PAYLOAD, "order_id": f"q{i}"}).status_code)

    threads = [threading.Thread(target=call, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert 503 in results and results.count(200) >= 2


def test_metrics_counter(client):
    before = client.get("/metrics").json()["requests"]
    client.post("/predict", json={**PAYLOAD, "order_id": "metric-check"})
    after = client.get("/metrics").json()["requests"]
    assert after == before + 1
