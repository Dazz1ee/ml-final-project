import json
import time
from pathlib import Path

from . import benchmark, evaluate, generate, monitor, replay, retrain, train

ROOT = Path(__file__).resolve().parent.parent


def run_all(skip_generate=False):
    steps = []
    t0 = time.perf_counter()

    def step(name, fn):
        t = time.perf_counter()
        result = fn()
        steps.append({"step": name, "seconds": round(time.perf_counter() - t, 1)})
        print(f"[run_all] {name}: {round(time.perf_counter() - t, 1)}s")
        return result

    if not skip_generate:
        _, gen_stats = step("generate", generate.generate)
    else:
        gen_stats = json.loads((ROOT / "reports" / "generate_stats.json").read_text(encoding="utf-8"))
    manifest = step("train", train.train)
    offline = step("evaluate", evaluate.evaluate)
    step("benchmark", benchmark.benchmark)
    step("replay", replay.replay)
    mon = step("monitor", monitor.monitor)
    ret = step("retrain", retrain.retrain)

    summary = {
        "generated": gen_stats,
        "version": manifest["version"],
        "chosen_model": manifest["chosen_model"],
        "test_cost_model": offline["model"]["cost"],
        "test_recall_model": offline["model"]["recall"],
        "rollback_window": next((e["window"] for e in mon["immediate_signals"]
                                 if "v2_error_rate" in e["signals"] and e["action"] == "rollback"), None),
        "retrain_decision": ret["decision"],
        "total_seconds": round(time.perf_counter() - t0, 1),
        "steps": steps,
    }
    with (ROOT / "reports" / "run_all.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=1)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_all(), ensure_ascii=False, indent=1))
