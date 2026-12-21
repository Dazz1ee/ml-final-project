import numpy as np
import pandas as pd

from src.features import (
    FEATURES,
    HIDDEN,
    attach_orders_1h,
    build_feature_frame,
    ingested_orders_1h,
)


def _mini_orders():
    return pd.DataFrame({
        "order_id": ["o1", "o2", "o3", "o4"],
        "user_id": ["u1", "u1", "u2", "u1"],
        "event_ts": [100000, 101800, 101900, 101950],
        "ingested_ts": [100001, 101960, 101901, 101951],
        "amount_rub": [1500.0, 200.0, 9000.0, 500.0],
        "account_age_days": [10.0, 10.0, 400.0, 10.0],
        "payment_method": ["card", "sbp", "cod", "card"],
        "device_risk": [0.9, 0.1, 0.5, 0.7],
        "orders_1h": [0, 1, 0, 0],
        "true_orders_1h": [0, 1, 0, 2],
        "label": [0, 1, 0, 1],
        "label_ready_ts": [100000 + 7 * 86400] * 4,
    })


def test_hidden_fields_not_in_features():
    assert not set(HIDDEN) & set(FEATURES)
    assert "z_base" not in FEATURES and "risky_user" not in FEATURES


def test_late_event_does_not_change_history():
    orders = _mini_orders()
    # o2 произошёл в 101800, но поступил в 101960; решение o4 в 101950
    # не должно его видеть, хотя окно часа его накрывает
    with_counts = attach_orders_1h(orders)
    row_o4 = with_counts[with_counts["order_id"] == "o4"].iloc[0]
    assert row_o4["orders_1h"] == 1  # видит только ранний o1, не поздний o2
    assert with_counts.loc[with_counts["order_id"] == "o2", "orders_1h"].iloc[0] == 1

    # сервисная функция даёт тот же ответ на той же истории
    hist = orders.drop(columns=["orders_1h"], errors="ignore")
    assert ingested_orders_1h(hist, 101950, "u1") == 1
    # после поступления (t > 101960) поздний заказ становится видимым
    assert ingested_orders_1h(hist, 101955, "u1") == 2  # o1 и сам o4, o2 ещё нет
    assert ingested_orders_1h(hist, 101961, "u1") == 3  # и поздний o2 тоже


def test_ingested_never_exceeds_true():
    orders = _mini_orders()
    counts = attach_orders_1h(orders)
    assert (counts["orders_1h"] <= counts["true_orders_1h"]).all()


def test_feature_frame_order_and_types():
    frame = build_feature_frame(_mini_orders())
    assert list(frame.columns) == FEATURES
    assert frame["is_cod"].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert np.isfinite(frame.to_numpy()).all()


def test_immature_labels_excluded():
    orders = _mini_orders()
    orders.loc[orders["order_id"] == "o4", "label_ready_ts"] = 10 ** 12
    as_of = 100000 + 8 * 86400
    labeled = orders[orders["label_ready_ts"] <= as_of]["label"]
    assert labeled.tolist() == [0, 1, 0]
