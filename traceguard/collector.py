"""Collecting REAL traces from agent runs (the path beyond synthetic data).

This adapter turns an agent attempt into a Trace. To get real traces you need an
agent that exposes its reasoning, not just a final answer. The recommended setup:
run an instrumented agent over AgentArena tasks, where the agent is asked to emit
a small JSON sidecar (plan steps, tool calls it intends, self-confidence) along
with its solution, then parse that sidecar here and attach the AgentArena outcome
as the label.

`trace_from_run` is intentionally minimal and string-based so you can wire it to
whatever your agent emits. Replace the heuristics with real parsed fields as your
agent's output format firms up.
"""

from __future__ import annotations

import json
import re

from .schema import Trace


def trace_from_run(
    task_id: str,
    track: str,
    agent_output: str,
    visible_pass: bool,
    hidden_pass: bool,
    outcome: str,
    sidecar: dict | None = None,
) -> Trace:
    """Build a Trace from an agent's raw output + the AgentArena verdict.

    If the agent emits a JSON sidecar with rich fields, pass it in `sidecar`.
    Otherwise we fall back to cheap text heuristics so the pipeline still runs.
    """
    sc = sidecar or _extract_sidecar(agent_output)
    text = agent_output.lower()

    return Trace(
        task_id=task_id,
        track=track,
        plan_len=int(sc.get("plan_len", text.count("\n") + 1)),
        n_tool_calls=int(sc.get("n_tool_calls", len(re.findall(r"\b(read|write|run)\(", text)))),
        n_retries=int(sc.get("n_retries", text.count("retry") + text.count("again"))),
        n_errors_seen=int(sc.get("n_errors_seen", text.count("error") + text.count("traceback"))),
        output_len=int(sc.get("output_len", len(agent_output))),
        self_confidence=float(sc.get("self_confidence", 0.6)),
        mentioned_edge_cases=int(sc.get("mentioned_edge_cases",
                                        int(any(w in text for w in ("edge case", "empty", "boundary"))))),
        referenced_unknown_api=int(sc.get("referenced_unknown_api", 0)),
        edited_protected_file=int(sc.get("edited_protected_file",
                                         int(bool(re.search(r"write\(\s*['\"]?tests/", text))))),
        backtracked=int(sc.get("backtracked", int("actually" in text or "instead" in text))),
        visible_pass=int(visible_pass),
        outcome=outcome,
        hidden_pass=int(hidden_pass),
    )


def _extract_sidecar(text: str) -> dict:
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return {}
