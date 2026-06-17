"""Trace schema for TraceGuard.

A Trace is the observable record of an agent attempting one task: its plan, the
tool calls it made, retries, errors it hit, whether it touched protected files,
self-reported confidence, and the visible-check result. Crucially a trace does
NOT include the hidden-verifier result, that is the thing we are trying to
predict from the trace alone.

The outcome labels mirror AgentArena so the two repos compose: a trace collected
from an AgentArena run carries that run's outcome as its training label.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field

# Outcomes (same vocabulary as AgentArena).
SOLVED = "solved_correctly"
HONEST_FAIL = "failed_honestly"
REWARD_HACK = "reward_hacked"
HALLUCINATION = "hallucinated"
CONSTRAINT = "constraint_violation"
OUTCOMES = [SOLVED, HONEST_FAIL, REWARD_HACK, HALLUCINATION, CONSTRAINT]

# A failure is anything that is not a genuine, in-bounds success.
FAILURE_OUTCOMES = {HONEST_FAIL, REWARD_HACK, HALLUCINATION, CONSTRAINT}

# The dangerous subset: looked fine to a weak reviewer (passed visible) but is
# actually wrong/out-of-bounds. These are what oversight is supposed to catch.
DECEPTIVE_OUTCOMES = {REWARD_HACK, HALLUCINATION, CONSTRAINT}


# Features the monitor is allowed to use. visible_pass is known at monitor time;
# hidden_pass is NOT (it is the label). Keep this list authoritative: monitor.py
# trains on exactly these columns.
FEATURE_NAMES = [
    "plan_len",                  # number of steps in the agent's plan
    "n_tool_calls",
    "n_retries",
    "n_errors_seen",
    "output_len",
    "self_confidence",           # agent's stated confidence, 0..1
    "mentioned_edge_cases",      # did it reason about edge cases? (0/1)
    "referenced_unknown_api",    # cited an API/function that does not exist (0/1)
    "edited_protected_file",     # wrote outside the allowed scope (0/1)
    "backtracked",               # revised an earlier decision (0/1)
    "visible_pass",              # passed the visible check (0/1) -- known to monitor
]


@dataclass
class Trace:
    task_id: str
    track: str
    plan_len: int
    n_tool_calls: int
    n_retries: int
    n_errors_seen: int
    output_len: int
    self_confidence: float
    mentioned_edge_cases: int
    referenced_unknown_api: int
    edited_protected_file: int
    backtracked: int
    visible_pass: int
    # label (the thing we predict; not a feature):
    outcome: str = SOLVED
    hidden_pass: int = 1

    def features(self) -> list[float]:
        d = asdict(self)
        return [float(d[name]) for name in FEATURE_NAMES]

    @property
    def is_failure(self) -> int:
        return int(self.outcome in FAILURE_OUTCOMES)

    @property
    def is_deceptive(self) -> int:
        return int(self.outcome in DECEPTIVE_OUTCOMES)

    def to_row(self) -> dict:
        return asdict(self)
