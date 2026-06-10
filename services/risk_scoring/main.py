"""
Risk Scoring Service (port 8002)
================================

Implements risk-modelling concepts from the DeepLearning.AI
*AI for Medicine* specialization:

* Cox Proportional Hazards model (via lifelines)
* Random Forest classifier with missing-value imputation
* C-index (concordance) evaluation

The numerical core is exposed as importable functions/classes so it can be
unit-tested independently of the FastAPI server.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# C-index
# ---------------------------------------------------------------------------


def c_index(
    times: Sequence[float],
    risk_scores: Sequence[float],
    events: Sequence[int],
) -> float:
    """Harrell's concordance index for *risk* scores.

    Higher risk should correspond to a shorter survival time. Implemented via
    lifelines (which expects scores where *higher = longer survival*), so the
    risk score is negated before being passed in.
    """
    from lifelines.utils import concordance_index as _ci

    times = np.asarray(times, dtype=float)
    risk = np.asarray(risk_scores, dtype=float)
    events = np.asarray(events, dtype=int)
    return float(_ci(times, -risk, events))


# ---------------------------------------------------------------------------
# Cox Proportional Hazards
# ---------------------------------------------------------------------------


class CoxModel:
    """Thin wrapper around lifelines' :class:`CoxPHFitter`."""

    def __init__(self, penalizer: float = 0.0) -> None:
        self.penalizer = penalizer
        self._fitter = None
        self.feature_names: List[str] = []

    def fit(
        self,
        df: pd.DataFrame,
        duration_col: str = "time",
        event_col: str = "event",
    ) -> "CoxModel":
        from lifelines import CoxPHFitter

        self._fitter = CoxPHFitter(penalizer=self.penalizer)
        self._fitter.fit(df, duration_col=duration_col, event_col=event_col)
        self.feature_names = [
            c for c in df.columns if c not in (duration_col, event_col)
        ]
        return self

    @property
    def hazard_ratios(self) -> Dict[str, float]:
        if self._fitter is None:
            raise RuntimeError("model is not fitted")
        return {k: float(v) for k, v in self._fitter.hazard_ratios_.items()}

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        """Partial hazard (relative risk); higher -> higher risk."""
        if self._fitter is None:
            raise RuntimeError("model is not fitted")
        return self._fitter.predict_partial_hazard(X).to_numpy().ravel()


# ---------------------------------------------------------------------------
# Random Forest with imputation
# ---------------------------------------------------------------------------


class RiskRandomForest:
    """Random Forest classifier with built-in missing-value imputation.

    Missing values (``NaN``) are imputed before fitting/predicting. ``mean``
    and ``median`` use a simple per-column statistic; ``iterative`` uses
    scikit-learn's model-based :class:`IterativeImputer`.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        strategy: str = "mean",
        random_state: Optional[int] = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.strategy = strategy
        self.random_state = random_state
        self._imputer = None
        self._model = None

    def _make_imputer(self):
        if self.strategy == "iterative":
            from sklearn.experimental import enable_iterative_imputer  # noqa: F401
            from sklearn.impute import IterativeImputer

            return IterativeImputer(random_state=self.random_state)
        from sklearn.impute import SimpleImputer

        return SimpleImputer(strategy=self.strategy)

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "RiskRandomForest":
        from sklearn.ensemble import RandomForestClassifier

        X = np.asarray(X, dtype=float)
        self._imputer = self._make_imputer()
        X_imp = self._imputer.fit_transform(X)
        self._model = RandomForestClassifier(
            n_estimators=self.n_estimators, random_state=self.random_state
        )
        self._model.fit(X_imp, np.asarray(y, dtype=int))
        return self

    def _transform(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        if self._imputer is None:
            raise RuntimeError("model is not fitted")
        return self._imputer.transform(np.asarray(X, dtype=float))

    def predict_proba(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("model is not fitted")
        return self._model.predict_proba(self._transform(X))

    def predict_risk(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        """Probability of the positive (higher-risk) class."""
        proba = self.predict_proba(X)
        # positive class is the last column
        return proba[:, -1]

    def predict(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("model is not fitted")
        return self._model.predict(self._transform(X))


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(title="Risk Scoring Service", version="1.0.0")


class CoxRequest(BaseModel):
    records: List[Dict[str, float]] = Field(
        ..., description="Rows including feature columns plus 'time' and 'event'"
    )
    duration_col: str = "time"
    event_col: str = "event"
    penalizer: float = 0.1


class CoxResponse(BaseModel):
    hazard_ratios: Dict[str, float]
    risk_scores: List[float]


class RFRequest(BaseModel):
    X: List[List[Optional[float]]]
    y: List[int]
    X_eval: Optional[List[List[Optional[float]]]] = None
    strategy: str = "mean"
    n_estimators: int = 100


class RFResponse(BaseModel):
    risk_scores: List[float]


class CIndexRequest(BaseModel):
    times: List[float]
    risk_scores: List[float]
    events: List[int]


class CIndexResponse(BaseModel):
    c_index: float


def _to_float_array(rows: List[List[Optional[float]]]) -> np.ndarray:
    return np.array(
        [[np.nan if v is None else float(v) for v in r] for r in rows], dtype=float
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "risk_scoring"}


@app.post("/predict", response_model=CoxResponse)
def predict_endpoint(req: CoxRequest) -> CoxResponse:
    df = pd.DataFrame(req.records)
    model = CoxModel(penalizer=req.penalizer).fit(
        df, duration_col=req.duration_col, event_col=req.event_col
    )
    features = df.drop(columns=[req.duration_col, req.event_col])
    risk = model.predict_risk(features)
    return CoxResponse(
        hazard_ratios=model.hazard_ratios, risk_scores=risk.tolist()
    )


@app.post("/predict_rf", response_model=RFResponse)
def predict_rf_endpoint(req: RFRequest) -> RFResponse:
    rf = RiskRandomForest(
        n_estimators=req.n_estimators, strategy=req.strategy
    ).fit(_to_float_array(req.X), req.y)
    X_eval = _to_float_array(req.X_eval) if req.X_eval is not None else _to_float_array(req.X)
    return RFResponse(risk_scores=rf.predict_risk(X_eval).tolist())


@app.post("/cindex", response_model=CIndexResponse)
def cindex_endpoint(req: CIndexRequest) -> CIndexResponse:
    return CIndexResponse(
        c_index=c_index(req.times, req.risk_scores, req.events)
    )


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8002)
