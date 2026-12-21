import json
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .evaluate import predict_scores
from .features import FEATURES, PAYMENT_VALUES, build_feature_row
from .train import apply_platt

ROOT = Path(__file__).resolve().parent.parent


class FeatureStore:
    # онлайн-источник признака частоты заказов; может задерживаться

    def __init__(self, latency_ms=0.0):
        self.latency_ms = latency_ms
        self.events = []

    def fetch_orders_1h(self, user_id, as_of):
        if self.latency_ms:
            time.sleep(self.latency_ms / 1000.0)
        return sum(1 for e in self.events
                   if e["user_id"] == user_id and as_of - 3600 < e["event_ts"] <= as_of)


class OrderRequest(BaseModel):
    order_id: str
    user_id: str
    amount_rub: float = Field(gt=0)
    account_age_days: float = Field(ge=0)
    payment_method: str
    device_risk: float = Field(ge=0, le=1)


def load_bundle(path=None):
    bundle = joblib.load(path or ROOT / "artifacts" / "bundle.joblib")
    with (ROOT / "artifacts" / "manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    return bundle, manifest


def create_app(bundle=None, manifest=None, store=None, release_cfg=None, queue_limit=None):
    with (ROOT / "configs" / "release.json").open(encoding="utf-8") as handle:
        cfg = release_cfg or json.load(handle)
    if bundle is None:
        bundle, manifest = load_bundle()
    state = {"bundle": bundle, "manifest": manifest, "started": True}
    lock = threading.Lock()
    inflight = {"n": 0}
    counters = {"requests": 0, "degraded": 0, "queue_rejected": 0, "fallback_review": 0}
    app = FastAPI(version=manifest["version"])
    store = store or FeatureStore()
    fallback = cfg["fallback_rule"]
    limit = queue_limit or cfg["queue_limit"]

    @app.post("/predict")
    def predict(req: OrderRequest):
        if req.payment_method not in PAYMENT_VALUES:
            raise HTTPException(422, f"unknown payment_method: {req.payment_method}")
        with lock:
            if inflight["n"] >= limit:
                counters["queue_rejected"] += 1
                raise HTTPException(503, "queue_full")
            inflight["n"] += 1
        try:
            as_of = int(time.time())
            try:
                orders_1h = store.fetch_orders_1h(req.user_id, as_of)
                degraded, reason = False, None
            except TimeoutError:
                orders_1h, degraded, reason = 0, True, "feature_timeout"
            row = build_feature_row(req.model_dump(), orders_1h)
            frame = pd.DataFrame([row], columns=FEATURES)
            artifact = state["bundle"]["artifact"]
            raw = predict_scores(artifact, frame)
            score = float(apply_platt(state["bundle"]["calibrator"], np.asarray(raw))[0])
            decision = "review" if score >= state["bundle"]["threshold"] else "allow"
            result = {"order_id": req.order_id, "decision": decision, "score": round(score, 6),
                      "model_version": state["bundle"]["version"], "degraded": degraded,
                      "reason": reason, "source": "model"}
            if degraded:
                with lock:
                    counters["degraded"] += 1
                hit = (req.amount_rub >= fallback["amount_min_rub"]
                       and req.account_age_days <= fallback["age_max_days"])
                result["source"] = "fallback_rule"
                if hit:
                    result["decision"] = "review"
                    with lock:
                        counters["fallback_review"] += 1
            else:
                store.events.append({"user_id": req.user_id, "event_ts": as_of})
            with lock:
                counters["requests"] += 1
            return result
        finally:
            with lock:
                inflight["n"] -= 1

    @app.get("/ready")
    def ready():
        return {"ready": state["started"], "version": state["bundle"]["version"]}

    @app.get("/metrics")
    def metrics():
        return {**counters, "inflight": inflight["n"]}

    app.state.service_store = store
    app.state.service_counters = counters
    return app


app = None


def get_app():
    global app
    if app is None:
        app = create_app()
    return app
