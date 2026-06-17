"""Signal-degradation study + feature-importance plot.

python experiments/analyze_monitor.py
Sweeps the synthetic signal level to show how monitor performance degrades as
traces become less informative, then writes plots if matplotlib is present.
"""
from __future__ import annotations
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from traceguard.synth import generate
from traceguard.monitor import Monitor
from traceguard.evaluate import evaluate, catch_at_budget
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")

def run():
    rows = []
    for sig in [0.2, 0.4, 0.6, 0.8, 1.0]:
        tr = generate(n=4000, signal=sig, seed=1)
        rng = np.random.default_rng(1); idx = rng.permutation(len(tr)); cut = int(0.7*len(tr))
        mon = Monitor(seed=1).fit([tr[i] for i in idx[:cut]])
        test = [tr[i] for i in idx[cut:]]
        m = evaluate(mon, test); c = catch_at_budget(mon, test, 0.2)
        rows.append((sig, m["failure_auc"], m["early_catch_rate"], c["deceptive_caught_rate"]))
        print(f"signal={sig}: AUC={m['failure_auc']} early_catch={m['early_catch_rate']} catch@20%={c['deceptive_caught_rate']}")
    os.makedirs(RESULTS, exist_ok=True)
    json.dump([{"signal":r[0],"auc":r[1],"early_catch":r[2],"catch@20pct":r[3]} for r in rows],
              open(os.path.join(RESULTS,"signal_sweep.json"),"w"), indent=2)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        sigs=[r[0] for r in rows]
        plt.figure(figsize=(6,4))
        plt.plot(sigs,[r[1] for r in rows],marker="o",label="failure AUC")
        plt.plot(sigs,[r[2] for r in rows],marker="s",label="early-catch rate")
        plt.xlabel("trace signal level"); plt.ylabel("score"); plt.ylim(0,1.02)
        plt.title("Monitor performance vs trace informativeness"); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(RESULTS,"signal_sweep.png"),dpi=150)
        print("wrote results/signal_sweep.png")
    except ImportError:
        print("matplotlib not installed; skipping plot")

if __name__ == "__main__":
    run()
