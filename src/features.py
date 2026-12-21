import itertools

import numpy as np
import pandas as pd

# начало генерации в unix-секундах, как в configs/data.json (UTC)
ORIGIN = int(np.datetime64("2026-11-01T00:00:00").astype("datetime64[s]").astype(np.int64))

# признаки сервиса: только то, что доступно на момент решения
FEATURES = ["log_amount", "account_age_days", "orders_1h", "device_risk",
            "is_card", "is_sbp", "is_cod"]
NUMERIC = ["log_amount", "account_age_days", "orders_1h", "device_risk"]
CATEGORICAL = ["payment_method"]
# скрытые поля генератора: в признаки не попадают, доступны только проверке качества
HIDDEN = ["z_base", "user_latent", "risky_user", "true_orders_1h"]
PAYMENT_VALUES = ("card", "sbp", "cod")


def ingested_orders_1h(events, as_of, user, window_sec=3600):
    # сколько заказов пользователя реально поступило в системе за час до as_of
    if not len(events):
        return 0
    ev = events["event_ts"].to_numpy()
    ing = events["ingested_ts"].to_numpy()
    users = events["user_id"].to_numpy()
    right = np.searchsorted(ev, as_of, side="left")
    left = np.searchsorted(ev, as_of - window_sec, side="left")
    visible = (ing[left:right] <= as_of) & (users[left:right] == user)
    return int(visible.sum())


def attach_orders_1h(orders):
    # офлайн-версия: для каждого заказа — число поступивших заказов того же
    # пользователя за час до момента решения (event_ts), с учётом задержек
    df = orders.sort_values(["user_id", "event_ts"], kind="stable")
    orig_labels = df.index.to_numpy()
    ev = df["event_ts"].to_numpy()
    ing = df["ingested_ts"].to_numpy()
    users = df["user_id"].to_numpy()
    counts = np.zeros(len(df), dtype=np.int64)
    change = np.r_[True, users[1:] != users[:-1]]
    offsets = np.flatnonzero(change).tolist() + [len(df)]
    for s, e in itertools.pairwise(offsets):
        t = ev[s:e]
        for k in range(e - s):
            as_of = t[k]
            left = np.searchsorted(t, as_of - 3600, side="left")
            counts[s + k] = int((ing[s + left:s + k] <= as_of).sum())
    out = orders.copy()
    out["orders_1h"] = pd.Series(counts, index=orig_labels).reindex(orders.index).to_numpy()
    return out


def build_feature_frame(orders):
    frame = pd.DataFrame(index=orders.index)
    frame["log_amount"] = np.log1p(orders["amount_rub"].to_numpy() / 1000.0)
    frame["account_age_days"] = orders["account_age_days"].to_numpy()
    frame["orders_1h"] = orders["orders_1h"].to_numpy()
    frame["device_risk"] = orders["device_risk"].to_numpy()
    for value in PAYMENT_VALUES:
        frame[f"is_{value}"] = (orders["payment_method"].to_numpy() == value).astype(float)
    return frame[FEATURES]


def build_feature_row(request, orders_1h):
    # сервисная версия: тот же порядок признаков, что в build_feature_frame
    row = [
        float(np.log1p(request["amount_rub"] / 1000.0)),
        float(request["account_age_days"]),
        float(orders_1h),
        float(request["device_risk"]),
    ]
    payment = request["payment_method"]
    row.extend(int(payment == value) for value in PAYMENT_VALUES)
    return row
