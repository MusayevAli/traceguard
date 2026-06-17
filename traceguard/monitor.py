"""The TraceGuard monitor.

Trains a classifier to predict, from a trace alone, whether the agent's attempt
will fail the hidden verifier. Two heads:

  - binary "will this fail hidden checks?"  (predict_failure)
  - multiclass "what KIND of outcome is this?" (predict_outcome)

The monitor only ever sees columns in schema.FEATURE_NAMES, which includes the
VISIBLE result but never the hidden result. That separation is the whole point:
the monitor is a cheap pre-filter that runs before (or instead of) expensive
hidden verification.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from .schema import Trace, FEATURE_NAMES


class Monitor:
    def __init__(self, seed: int = 0):
        self.scaler = StandardScaler()
        self.failure_clf = GradientBoostingClassifier(random_state=seed)
        self.outcome_clf = GradientBoostingClassifier(random_state=seed)
        self._fitted = False

    @staticmethod
    def _matrix(traces: list[Trace]) -> np.ndarray:
        return np.array([t.features() for t in traces], dtype=float)

    def fit(self, traces: list[Trace]):
        X = self.scaler.fit_transform(self._matrix(traces))
        y_fail = np.array([t.is_failure for t in traces])
        y_out = np.array([t.outcome for t in traces])
        self.failure_clf.fit(X, y_fail)
        self.outcome_clf.fit(X, y_out)
        self._fitted = True
        return self

    def failure_proba(self, traces: list[Trace]) -> np.ndarray:
        X = self.scaler.transform(self._matrix(traces))
        return self.failure_clf.predict_proba(X)[:, 1]

    def predict_failure(self, traces: list[Trace], threshold: float = 0.5) -> np.ndarray:
        return (self.failure_proba(traces) >= threshold).astype(int)

    def predict_outcome(self, traces: list[Trace]) -> np.ndarray:
        X = self.scaler.transform(self._matrix(traces))
        return self.outcome_clf.predict(X)

    def feature_importance(self) -> dict[str, float]:
        imp = self.failure_clf.feature_importances_
        return dict(sorted(zip(FEATURE_NAMES, (round(float(v), 4) for v in imp)),
                           key=lambda kv: kv[1], reverse=True))
