import json

import joblib

from src.replay import rollback_rule


def _load():
    bundle = joblib.load("artifacts/bundle.joblib")
    with open("artifacts/manifest.json", encoding="utf-8") as handle:
        manifest = json.load(handle)
    return bundle, manifest


def test_rollback_rule_two_consecutive_windows():
    assert rollback_rule(0.05, 0.06, 800, 800, 0.01, 600)[0] == "rollback"


def test_rollback_rule_single_window_holds():
    verdict, reason = rollback_rule(0.001, 0.06, 800, 800, 0.01, 600)
    assert verdict == "hold" and "first_window" in reason


def test_rollback_rule_insufficient_observations_waits():
    verdict, reason = rollback_rule(0.05, 0.06, 100, 700, 0.01, 600)
    assert verdict == "wait" and reason == "insufficient_observations"


def test_rollback_rule_clean_window_continues():
    assert rollback_rule(0.05, 0.001, 800, 800, 0.01, 600)[0] == "continue"


def test_bundle_and_manifest_compatible_set():
    # откат возвращает совместимый комплект: версия и порог согласованы
    bundle, manifest = _load()
    assert bundle["version"] == manifest["version"]
    assert abs(bundle["threshold"] - manifest["threshold"]) < 1e-6
    assert bundle["feature_order"] == manifest["feature_order"]
    assert bundle["kind"] == manifest["chosen_model"].split()[0]


def test_replay_journal_contains_executed_rollback():
    with open("reports/replay_journal.jsonl", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle.read().splitlines()]
    assert any(r["verdict"] == "rollback" and "two_windows" in r["reason"] for r in rows)
    rb = next(i for i, r in enumerate(rows) if r["verdict"] == "rollback")
    assert rows[rb + 1]["verdict"] == "recovery_confirmed"
    assert all(r["n_v2"] == 0 for r in rows[rb + 1:])


def test_threshold_respects_budget_on_valid_a():
    # порог заморожен по valid_a: доля проверок там равна бюджету 1.5%
    with open("reports/ladder.json", encoding="utf-8") as handle:
        ladder = json.load(handle)
    chosen = joblib.load("artifacts/bundle.joblib")["kind"]
    assert abs(ladder["valid_a"][chosen]["check_share"] - 0.015) < 1e-6
