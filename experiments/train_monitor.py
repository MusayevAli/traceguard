"""Generate (or load) traces, train the monitor, evaluate, save results.

python experiments/train_monitor.py --n 4000 --signal 0.7
"""
from __future__ import annotations
import argparse, csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from traceguard.synth import generate
from traceguard.monitor import Monitor
from traceguard.evaluate import evaluate, catch_at_budget

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--signal", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    traces = generate(n=args.n, signal=args.signal, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(traces))
    cut = int(0.7 * len(traces))
    train = [traces[i] for i in idx[:cut]]
    test = [traces[i] for i in idx[cut:]]

    mon = Monitor(seed=args.seed).fit(train)
    metrics = evaluate(mon, test)
    budgets = {f"catch@{int(b*100)}pct": catch_at_budget(mon, test, b)
               for b in (0.1, 0.2, 0.3)}
    importance = mon.feature_importance()

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "traces_sample.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(test[0].to_row().keys()))
        w.writeheader()
        for t in test[:500]:
            w.writerow(t.to_row())
    with open(os.path.join(RESULTS, "monitor_metrics.json"), "w") as f:
        json.dump({"signal": args.signal, "metrics": metrics,
                   "budgets": budgets, "feature_importance": importance}, f, indent=2)

    print(f"signal={args.signal}  train={len(train)}  test={len(test)}")
    print(f"  failure AUC        : {metrics['failure_auc']}")
    print(f"  precision / recall : {metrics['precision']} / {metrics['recall']}")
    print(f"  outcome-type acc   : {metrics['outcome_accuracy']}")
    print(f"  deceptive successes: {metrics['n_deceptive_successes']}")
    print(f"  early-catch rate   : {metrics['early_catch_rate']}")
    for b, v in budgets.items():
        print(f"  {b:>14s}    : caught {v.get('deceptive_caught')}/{v.get('deceptive_total')} "
              f"deceptive ({v.get('deceptive_caught_rate')})")
    print("  top features       :", list(importance.items())[:4])

if __name__ == "__main__":
    main()
