"""
Survival Analysis Service (port 8003)
=====================================

Implements survival-analysis concepts from the DeepLearning.AI
*AI for Medicine* specialization:

* Kaplan-Meier estimator
* Random Survival Forest (RSF)
* Permissible pairs for Harrell's concordance
* Concordance index (C-index) using *risk* scores

The numerical core is written as importable, dependency-light functions so
that it can be unit-tested without spinning up the web server or pulling in
heavyweight model frameworks.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Core algorithms (importable, framework-free)
# ---------------------------------------------------------------------------


def kaplan_meier(
    times: Sequence[float],
    events: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Non-parametric Kaplan-Meier survival estimate.

    S(t) = prod_{t_i <= t} (1 - d_i / n_i)

    Parameters
    ----------
    times:
        Observed times (event or censoring) for each subject.
    events:
        1 if the event (e.g. death) was observed, 0 if censored.

    Returns
    -------
    (unique_times, survival) where ``survival[k]`` is S at ``unique_times[k]``.
    A leading time ``0`` with survival ``1.0`` is always included.
    """
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    if times.shape != events.shape:
        raise ValueError("times and events must have the same shape")
    if times.size == 0:
        return np.array([0.0]), np.array([1.0])

    unique_times = np.unique(times)
    survival = []
    running = 1.0
    out_times = [0.0]
    out_surv = [1.0]
    for t in unique_times:
        at_risk = np.sum(times >= t)          # n_i
        deaths = np.sum((times == t) & (events == 1))  # d_i
        if at_risk > 0:
            running *= (1.0 - deaths / at_risk)
        out_times.append(float(t))
        out_surv.append(float(running))
    return np.asarray(out_times), np.asarray(out_surv)


def median_survival_time(times: Sequence[float], events: Sequence[int]) -> Optional[float]:
    """First time at which the KM survival estimate drops to <= 0.5."""
    t, s = kaplan_meier(times, events)
    below = np.where(s <= 0.5)[0]
    if below.size == 0:
        return None
    return float(t[below[0]])


def permissible_pairs(
    times: Sequence[float],
    events: Sequence[int],
) -> List[Tuple[int, int]]:
    """Enumerate Harrell-permissible pairs given right-censoring.

    A pair ``(i, j)`` is *permissible* when the ordering of the true event
    times can be determined despite censoring:

    * both subjects had an observed event, **or**
    * one had an event and the other was censored *after* that event time.

    Pairs where both are censored, or where the earlier time is censored,
    are not permissible. Each unordered pair is returned once with ``i < j``.
    """
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    n = len(times)
    pairs: List[Tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            ei, ej = events[i], events[j]
            ti, tj = times[i], times[j]
            if ei == 1 and ej == 1:
                pairs.append((i, j))
            elif ei == 1 and ej == 0:
                # event i is comparable only if j outlived t_i
                if tj >= ti:
                    pairs.append((i, j))
            elif ei == 0 and ej == 1:
                if ti >= tj:
                    pairs.append((i, j))
            # both censored -> not permissible
    return pairs


def concordance_index(
    times: Sequence[float],
    risk_scores: Sequence[float],
    events: Sequence[int],
) -> float:
    """Harrell's concordance index using **risk** scores.

    A higher ``risk_scores[k]`` means the model expects a *shorter* survival
    time. Over all permissible pairs, a pair is *concordant* when the subject
    with the higher risk has the shorter observed time. Ties in risk count
    as half.

        C = (concordant + 0.5 * ties) / permissible
    """
    times = np.asarray(times, dtype=float)
    risk = np.asarray(risk_scores, dtype=float)
    events = np.asarray(events, dtype=int)
    pairs = permissible_pairs(times, events)
    if not pairs:
        return float("nan")

    concordant = 0.0
    ties = 0.0
    for i, j in pairs:
        # determine which has the shorter true/observed time
        if times[i] == times[j]:
            # equal times: concordant iff risks are equal, else tie handling
            if risk[i] == risk[j]:
                concordant += 1.0
            else:
                ties += 1.0
            continue
        shorter = i if times[i] < times[j] else j
        longer = j if shorter == i else i
        if risk[shorter] == risk[longer]:
            ties += 1.0
        elif risk[shorter] > risk[longer]:
            concordant += 1.0
        # else: discordant -> contributes 0
    return float((concordant + 0.5 * ties) / len(pairs))


class RandomSurvivalForest:
    """A lightweight Random Survival Forest.

    This is a simplified, dependency-light approximation of an RSF suitable
    for the course's pedagogical setting: an ensemble of regression trees is
    trained on observed times with event-weighted bootstrap samples, and the
    per-subject **risk score** is the negative of the ensemble's predicted
    time (shorter predicted time -> higher risk).
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 3,
        random_state: Optional[int] = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self._model = None

    def fit(
        self,
        X: Sequence[Sequence[float]],
        times: Sequence[float],
        events: Sequence[int],
    ) -> "RandomSurvivalForest":
        from sklearn.ensemble import RandomForestRegressor

        X = np.asarray(X, dtype=float)
        times = np.asarray(times, dtype=float)
        events = np.asarray(events, dtype=int)
        # Observed events carry full weight; censored observations are
        # down-weighted because their true event time is unknown (>= observed).
        sample_weight = np.where(events == 1, 1.0, 0.5)
        self._model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
        )
        self._model.fit(X, times, sample_weight=sample_weight)
        return self

    def predict_time(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("model is not fitted")
        return self._model.predict(np.asarray(X, dtype=float))

    def predict_risk(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        """Higher value -> higher risk -> shorter expected survival."""
        return -self.predict_time(X)


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(title="Survival Analysis Service", version="1.0.0")


class KMRequest(BaseModel):
    times: List[float] = Field(..., description="Observed times")
    events: List[int] = Field(..., description="1=event, 0=censored")


class KMResponse(BaseModel):
    timeline: List[float]
    survival: List[float]
    median_survival: Optional[float]


class RSFRequest(BaseModel):
    X: List[List[float]]
    times: List[float]
    events: List[int]
    X_eval: Optional[List[List[float]]] = None
    n_estimators: int = 100


class RSFResponse(BaseModel):
    risk_scores: List[float]
    c_index: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "survival"}


@app.post("/kaplan-meier", response_model=KMResponse)
def kaplan_meier_endpoint(req: KMRequest) -> KMResponse:
    timeline, survival = kaplan_meier(req.times, req.events)
    return KMResponse(
        timeline=timeline.tolist(),
        survival=survival.tolist(),
        median_survival=median_survival_time(req.times, req.events),
    )


@app.post("/rsf", response_model=RSFResponse)
def rsf_endpoint(req: RSFRequest) -> RSFResponse:
    rsf = RandomSurvivalForest(n_estimators=req.n_estimators).fit(
        req.X, req.times, req.events
    )
    X_eval = req.X_eval if req.X_eval is not None else req.X
    risk = rsf.predict_risk(X_eval)
    # C-index is only meaningful when evaluated on the training labels
    c = (
        concordance_index(req.times, rsf.predict_risk(req.X), req.events)
        if req.X_eval is None
        else float("nan")
    )
    return RSFResponse(risk_scores=risk.tolist(), c_index=c)


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8003)
