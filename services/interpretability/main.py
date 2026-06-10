"""
Interpretability Service (port 8005)
====================================

Model interpretability and causal-inference concepts from the DeepLearning.AI
*AI for Medicine* specialization (C3):

* Permutation feature importance
* SHAP values
* T-learner for individual treatment-effect (CATE) estimation

The importance/T-learner core is dependency-light and importable; SHAP is
imported lazily so it is only required when the ``/shap`` path is exercised.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Permutation feature importance
# ---------------------------------------------------------------------------


def permutation_importance(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: Sequence[Sequence[float]],
    y: Sequence[float],
    metric: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    n_repeats: int = 10,
    random_state: Optional[int] = 0,
) -> np.ndarray:
    """Permutation importance: drop in score when a feature is shuffled.

    A larger value means the model relies on that feature more. ``metric``
    defaults to negative mean-squared-error (higher = better) so that a
    positive importance always indicates a useful feature.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(random_state)

    if metric is None:
        def metric(y_true, y_pred):
            return -np.mean((y_true - y_pred) ** 2)

    baseline = metric(y, predict_fn(X))
    n_features = X.shape[1]
    importances = np.zeros(n_features)
    for j in range(n_features):
        drops = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            drops.append(baseline - metric(y, predict_fn(X_perm)))
        importances[j] = float(np.mean(drops))
    return importances


# ---------------------------------------------------------------------------
# SHAP values
# ---------------------------------------------------------------------------


def shap_values(model, X: Sequence[Sequence[float]], background: Optional[Sequence] = None):
    """Compute SHAP values for a fitted tree/linear model.

    Uses ``shap.Explainer`` and returns a NumPy array of per-sample,
    per-feature attributions. Imported lazily so ``shap`` is only needed when
    this function is actually called.
    """
    import shap  # imported lazily

    X = np.asarray(X, dtype=float)
    explainer = shap.Explainer(model, background if background is not None else X)
    result = explainer(X)
    return np.asarray(result.values)


# ---------------------------------------------------------------------------
# T-learner (causal inference)
# ---------------------------------------------------------------------------


class TLearner:
    """T-learner for conditional average treatment effects (CATE).

    Fits one outcome model on the treated group and another on the control
    group; the individual treatment effect is the difference of their
    predictions: ``tau(x) = mu_1(x) - mu_0(x)``.
    """

    def __init__(self, base_estimator: str = "rf", random_state: Optional[int] = 0):
        self.base_estimator = base_estimator
        self.random_state = random_state
        self._m0 = None
        self._m1 = None

    def _make_model(self):
        if self.base_estimator == "linear":
            from sklearn.linear_model import LinearRegression

            return LinearRegression()
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=100, random_state=self.random_state
        )

    def fit(
        self,
        X: Sequence[Sequence[float]],
        treatment: Sequence[int],
        outcome: Sequence[float],
    ) -> "TLearner":
        X = np.asarray(X, dtype=float)
        w = np.asarray(treatment, dtype=int)
        y = np.asarray(outcome, dtype=float)
        self._m0 = self._make_model().fit(X[w == 0], y[w == 0])
        self._m1 = self._make_model().fit(X[w == 1], y[w == 1])
        return self

    def predict_cate(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        if self._m0 is None or self._m1 is None:
            raise RuntimeError("model is not fitted")
        X = np.asarray(X, dtype=float)
        return self._m1.predict(X) - self._m0.predict(X)

    def average_treatment_effect(self, X: Sequence[Sequence[float]]) -> float:
        return float(np.mean(self.predict_cate(X)))


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(title="Interpretability Service", version="1.0.0")


class ImportanceRequest(BaseModel):
    X: List[List[float]]
    y: List[float]
    n_estimators: int = 100
    n_repeats: int = 10


class ImportanceResponse(BaseModel):
    importances: List[float]


class ShapRequest(BaseModel):
    X: List[List[float]]
    y: List[float]
    n_estimators: int = 100


class ShapResponse(BaseModel):
    shap_values: List[List[float]]


class TLearnerRequest(BaseModel):
    X: List[List[float]]
    treatment: List[int]
    outcome: List[float]
    base_estimator: str = "rf"


class TLearnerResponse(BaseModel):
    cate: List[float]
    ate: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "interpretability"}


@app.post("/importance", response_model=ImportanceResponse)
def importance_endpoint(req: ImportanceRequest) -> ImportanceResponse:
    from sklearn.ensemble import RandomForestRegressor

    X = np.asarray(req.X, dtype=float)
    y = np.asarray(req.y, dtype=float)
    model = RandomForestRegressor(n_estimators=req.n_estimators, random_state=0).fit(X, y)
    imp = permutation_importance(model.predict, X, y, n_repeats=req.n_repeats)
    return ImportanceResponse(importances=imp.tolist())


@app.post("/shap", response_model=ShapResponse)
def shap_endpoint(req: ShapRequest) -> ShapResponse:
    from sklearn.ensemble import RandomForestRegressor

    X = np.asarray(req.X, dtype=float)
    y = np.asarray(req.y, dtype=float)
    model = RandomForestRegressor(n_estimators=req.n_estimators, random_state=0).fit(X, y)
    vals = shap_values(model, X)
    return ShapResponse(shap_values=vals.tolist())


@app.post("/tlearner", response_model=TLearnerResponse)
def tlearner_endpoint(req: TLearnerRequest) -> TLearnerResponse:
    learner = TLearner(base_estimator=req.base_estimator).fit(
        req.X, req.treatment, req.outcome
    )
    cate = learner.predict_cate(req.X)
    return TLearnerResponse(cate=cate.tolist(), ate=float(np.mean(cate)))


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8005)
