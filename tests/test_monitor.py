import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from traceguard.synth import generate
from traceguard.monitor import Monitor
from traceguard.evaluate import evaluate

def test_monitor_beats_chance():
    tr = generate(n=3000, signal=0.7, seed=2)
    rng = np.random.default_rng(2); idx = rng.permutation(len(tr)); cut = int(0.7*len(tr))
    mon = Monitor(seed=2).fit([tr[i] for i in idx[:cut]])
    m = evaluate(mon, [tr[i] for i in idx[cut:]])
    assert m["failure_auc"] > 0.7          # clearly better than chance
    assert m["early_catch_rate"] is None or m["early_catch_rate"] > 0.3
    # monitor must not be cheating via the hidden label
    from traceguard.schema import FEATURE_NAMES
    assert "hidden_pass" not in FEATURE_NAMES

if __name__ == "__main__":
    test_monitor_beats_chance(); print("ok")
