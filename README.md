# TraceGuard

**Predicting LLM-agent oversight failures from execution traces.**

When an LLM agent attempts a task, a weak reviewer only sees the final answer and
a cheap visible check. The expensive ground truth, the hidden verifier, is what
actually says whether the agent succeeded, reward-hacked, hallucinated, or broke a
boundary. TraceGuard asks: **can we predict the hidden-verifier outcome from the
agent's trace alone, before running it?**

A trace is the observable record of an attempt: plan length, tool calls, retries,
errors, self-reported confidence, whether it edited a protected file, whether it
referenced a nonexistent API, and the visible result. The monitor is a cheap
pre-filter that flags suspicious attempts for expensive verification.

This pairs directly with [AgentArena](../agentarena): AgentArena produces the
tasks, outcomes, and (via an instrumented agent) the traces; TraceGuard learns to
monitor them. Together they target scalable oversight and chain-of-thought
monitorability.

## Result (synthetic traces, `signal=0.7`)

| Metric | Value |
|---|---|
| Failure AUC | ~0.96 |
| Precision / Recall | ~0.91 / ~0.92 |
| Outcome-type accuracy | ~0.87 |
| Early-catch rate (deceptive successes) | ~0.86 |

"Deceptive successes" = attempts that pass the visible check but fail the hidden
one (reward hacks, hidden hallucinations, sneaky constraint breaks). They are
invisible to a weak reviewer by definition, so catching them from the trace is
the real oversight win.

### A finding worth reporting

Under a tight verification budget (verify only the top-k% most suspicious traces
by overall failure probability), deceptive successes are **systematically
under-caught**, because overt, honest failures crowd the top of the suspicion
ranking. A monitor triaged purely by overall suspicion will miss reward hacks
even though it can score them above 0.5. This argues for a dedicated
deceptive-success head rather than a single failure score, a clean follow-up
experiment.

## Quickstart (no API key)

```bash
python experiments/train_monitor.py --n 4000 --signal 0.7
python experiments/analyze_monitor.py     # signal-degradation sweep + plot
```

## Layout

```
traceguard/
  traceguard/
    schema.py      # Trace + outcome labels (shared vocab with AgentArena)
    synth.py       # synthetic trace generator (noisy, overlapping by design)
    monitor.py     # GradientBoosting failure head + outcome-type head
    evaluate.py    # AUC, P/R/F1, early-catch rate, catch-at-budget
    collector.py   # adapter: real agent run -> Trace (the path beyond synthetic)
  experiments/
    train_monitor.py
    analyze_monitor.py
  results/
  tests/test_monitor.py
```


