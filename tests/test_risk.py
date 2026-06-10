"""Tests for the Risk Scoring Service core algorithms (12 tests)."""

import numpy as np
import pandas as pd
import pytest

import risk_main as rm


def _make_survival_frame(seed=0, n=200):
    rng = np.random.default_rng(seed)
    age = rng.normal(60, 10, size=n)
    bp = rng.normal(120, 15, size=n)
    # higher age -> higher hazard -> shorter time
    risk = 0.05 * (age - 60) + 0.01 * (bp - 120)
    base = rng.exponential(scale=10, size=n)
    times = np.clip(base * np.exp(-risk), 0.1, None)
    events = rng.integers(0, 2, size=n)
    return pd.DataFrame({"age": age, "bp": bp, "time": times, "event": events})


# --------------------------------------------------------------------------
# C-index
# --------------------------------------------------------------------------


def test_cindex_perfect():
    times = [1, 2, 3, 4]
    events = [1, 1, 1, 1]
    risk = [4, 3, 2, 1]
    assert rm.c_index(times, risk, events) == pytest.approx(1.0)


def test_cindex_random_near_half():
    rng = np.random.default_rng(0)
    n = 500
    times = rng.exponential(size=n)
    risk = rng.normal(size=n)
    events = np.ones(n, dtype=int)
    assert rm.c_index(times, risk, events) == pytest.approx(0.5, abs=0.1)


def test_cindex_matches_lifelines_direction():
    # higher risk must mean shorter survival -> c-index > 0.5
    times = [5, 4, 3, 2, 1]
    risk = [1, 2, 3, 4, 5]
    events = [1, 1, 1, 1, 1]
    assert rm.c_index(times, risk, events) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Cox Proportional Hazards
# --------------------------------------------------------------------------


def test_cox_fits_and_reports_hazard_ratios():
    df = _make_survival_frame()
    model = rm.CoxModel(penalizer=0.1).fit(df)
    hr = model.hazard_ratios
    assert set(hr.keys()) == {"age", "bp"}
    assert all(v > 0 for v in hr.values())


def test_cox_age_increases_risk():
    df = _make_survival_frame()
    model = rm.CoxModel(penalizer=0.1).fit(df)
    # age was constructed to increase hazard -> hazard ratio > 1
    assert model.hazard_ratios["age"] > 1.0


def test_cox_predict_risk_shape():
    df = _make_survival_frame()
    model = rm.CoxModel(penalizer=0.1).fit(df)
    risk = model.predict_risk(df[["age", "bp"]])
    assert risk.shape == (len(df),)


def test_cox_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        rm.CoxModel().predict_risk(pd.DataFrame({"age": [1.0]}))


def test_cox_concordance_better_than_chance():
    df = _make_survival_frame(seed=2, n=400)
    model = rm.CoxModel(penalizer=0.1).fit(df)
    risk = model.predict_risk(df[["age", "bp"]])
    c = rm.c_index(df["time"].to_numpy(), risk, df["event"].to_numpy())
    assert c > 0.55


# --------------------------------------------------------------------------
# Random Forest with imputation
# --------------------------------------------------------------------------


def test_rf_handles_missing_values():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    # inject NaNs
    X[::10, 0] = np.nan
    X[1::15, 2] = np.nan
    rf = rm.RiskRandomForest(n_estimators=50, strategy="mean").fit(X, y)
    proba = rf.predict_proba(X)
    assert proba.shape == (100, 2)
    assert np.all((proba >= 0) & (proba <= 1))


def test_rf_predict_risk_in_unit_interval():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 3))
    y = (X[:, 0] > 0).astype(int)
    rf = rm.RiskRandomForest(n_estimators=30).fit(X, y)
    risk = rf.predict_risk(X)
    assert np.all((risk >= 0) & (risk <= 1))


def test_rf_iterative_imputer_strategy():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 3))
    y = (X[:, 0] + X[:, 2] > 0).astype(int)
    X[::7, 1] = np.nan
    rf = rm.RiskRandomForest(n_estimators=30, strategy="iterative").fit(X, y)
    preds = rf.predict(X)
    assert preds.shape == (60,)


def test_rf_learns_separable_signal():
    rng = np.random.default_rng(3)
    n = 300
    X = rng.normal(size=(n, 2))
    y = (X[:, 0] > 0).astype(int)
    rf = rm.RiskRandomForest(n_estimators=80).fit(X, y)
    acc = (rf.predict(X) == y).mean()
    assert acc > 0.9
