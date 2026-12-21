import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DAY = 86400


def load_data_config():
    with (ROOT / "configs" / "data.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def _simulate_users(cfg, rng):
    # 95% спокойные пользователи, 5% рискованные с всплесками заказов
    n_users = cfg["n_users"]
    risky = rng.random(n_users) < cfg["risky_user_share"]
    horizon = cfg["days_total"] * DAY
    codes, times_all = [], []
    for user_i in range(n_users):
        if risky[user_i]:
            n = rng.poisson(cfg["risky_mean_orders"])
            anchors = rng.uniform(0, horizon, size=1 + rng.integers(1, 4))
            times = (anchors[:, None] + rng.exponential(cfg["burst_scale_sec"],
                                                        size=(len(anchors), max(n, 1)))).ravel()[:n]
        else:
            n = rng.poisson(cfg["user_mean_orders"])
            times = rng.uniform(0, horizon - 1, size=n)
        if not len(times):
            continue
        codes.extend([user_i] * len(times))
        times_all.append(np.sort(times))
    return risky, np.asarray(codes, dtype=np.int64), np.concatenate(times_all)


def generate(cfg=None, out_path=None):
    cfg = cfg or load_data_config()
    rng = np.random.default_rng(cfg["seed"])
    risky_users, codes, times = _simulate_users(cfg, rng)
    n = len(codes)
    origin = int(np.datetime64(cfg["origin"]).astype("datetime64[s]").astype(np.int64))
    risky = risky_users[codes]

    orders = pd.DataFrame({"user_code": codes, "t": times.astype(np.int64)})
    orders["order_id"] = [f"o{i:07d}" for i in range(1, n + 1)]
    orders["user_id"] = [f"u{u:06d}" for u in codes]

    amount_mu = cfg["amount_mu"] + risky * cfg["risky_amount_shift"]
    orders["amount_rub"] = np.round(np.exp(rng.normal(amount_mu, cfg["amount_sigma"], n)), 2)

    # атрибуты пользователя: возраст аккаунта и латентный риск
    user_age = np.where(rng.random(cfg["n_users"]) < cfg["new_user_share"],
                        rng.uniform(0, cfg["new_user_max_age_days"], cfg["n_users"]),
                        rng.gamma(3.0, 200.0, cfg["n_users"]) + 1.0)
    user_latent = np.where(risky_users,
                           rng.normal(0.9, 0.3, cfg["n_users"]),
                           rng.normal(-0.7, 0.25, cfg["n_users"]))
    orders["account_age_days"] = np.round(user_age[codes], 1)

    methods = np.array(sorted(cfg["payment_probs_normal"]))
    p_norm = np.array([cfg["payment_probs_normal"][m] for m in methods])
    p_risk = np.array([cfg["payment_probs_risky"][m] for m in methods])
    u_pay = rng.random(n)
    cum = np.where(risky[:, None], np.cumsum(p_risk), np.cumsum(p_norm))
    draw = (u_pay[:, None] > cum).sum(axis=1)
    orders["payment_method"] = methods[draw]

    a_norm, b_norm = cfg["device_beta_normal"]
    a_risk, b_risk = cfg["device_beta_risky"]
    device = np.where(risky, rng.beta(a_risk, b_risk, n), rng.beta(a_norm, b_norm, n))
    orders["device_risk"] = device

    # поступление: 98% быстро, 2% с задержкой до 10 минут
    late = rng.random(n) < cfg["ingest_late_share"]
    delay = np.where(late, rng.exponential(cfg["ingest_delay_late_sec"], n),
                     rng.exponential(cfg["ingest_delay_typical_sec"], n))
    orders["ingested_ts"] = orders["t"] + np.minimum(delay, cfg["ingest_delay_cap_sec"]).astype(np.int64) + 1

    # истинная частота за час — по времени события, без учёта поступления
    ev = orders["t"].to_numpy()
    offsets = np.flatnonzero(np.diff(codes, prepend=-1)).tolist() + [n]
    true_1h = np.zeros(n, dtype=np.int64)
    for s, e in itertools.pairwise(offsets):
        t = ev[s:e]
        left = np.searchsorted(t, t - 3600, side="left")
        true_1h[s:e] = np.arange(e - s) - left
    orders["true_orders_1h"] = true_1h

    latent = user_latent[codes]
    burst = np.minimum(true_1h, 6) / 6.0
    freq = np.minimum(true_1h, 12) / 12.0
    z_base = 5.0 * freq + 2.0 * device + 2.4 * device * burst + latent

    # перехват калибрую на обучающем периоде под долю 0.5%, затем замораживаю
    train_mask = ev < 17 * DAY
    target = cfg["target_rate"]

    def mean_rate(c):
        return float(np.mean(1.0 / (1.0 + np.exp(-(z_base[train_mask] + c)))))

    lo, hi = -30.0, 4.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if mean_rate(mid) > target:
            hi = mid
        else:
            lo = mid
    intercept = round((lo + hi) / 2, 6)
    prob = 1.0 / (1.0 + np.exp(-(z_base + intercept)))
    label = (rng.random(n) < prob).astype(np.int64)
    horizon = cfg["days_total"] * DAY
    orders["label"] = np.where(ev + cfg["label_delay_days"] * DAY <= horizon, label, -1)
    orders["label_ready_ts"] = ev + cfg["label_delay_days"] * DAY

    orders["event_ts"] = ev + origin
    orders["ingested_ts"] = orders["ingested_ts"] + origin
    orders["label_ready_ts"] = orders["label_ready_ts"] + origin
    orders["month1"] = ev < cfg["month1_last_day"] * DAY
    orders["z_base"] = np.round(z_base, 6)
    orders["user_latent"] = np.round(latent, 6)
    orders["risky_user"] = risky

    keep = ["order_id", "user_id", "event_ts", "ingested_ts", "amount_rub", "account_age_days",
            "payment_method", "device_risk", "true_orders_1h", "label", "label_ready_ts",
            "z_base", "user_latent", "risky_user", "month1"]
    out_path = Path(out_path or ROOT / "data" / "orders.csv.gz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    orders[keep].to_csv(out_path, index=False, compression="gzip")

    stats = {
        "n_orders": int(n),
        "n_month1": int(orders["month1"].sum()),
        "n_users": len(np.unique(codes)),
        "intercept": intercept,
        "rate_train": round(float(label[train_mask].mean()), 5),
        "rate_month1": round(float(label[orders["month1"].to_numpy()].mean()), 5),
        "rate_replay": round(float(label[~orders["month1"].to_numpy()].mean()), 5),
        "late_events_share": round(float(late.mean()), 4),
        "seed": cfg["seed"],
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    with (ROOT / "reports" / "generate_stats.json").open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=1)
    return orders, stats


if __name__ == "__main__":
    _, st = generate()
    print(st)
