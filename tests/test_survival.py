"""Tests for the Survival Analysis Service core algorithms (13 tests)."""

import numpy as np
import pytest

import survival_main as sm


# --------------------------------------------------------------------------
# Kaplan-Meier
# --------------------------------------------------------------------------


def test_km_starts_at_one():
    t, s = sm.kaplan_meier([5, 10, 15], [1, 1, 1])
    assert t[0] == 0.0 and s[0] == 1.0


def test_km_known_values():
    t, s = sm.kaplan_meier([1, 2, 3, 4], [1, 1, 1, 1])
    assert s == pytest.approx([1.0, 0.75, 0.5, 0.25, 0.0])


def test_km_monotone_non_increasing():
    _, s = sm.kaplan_meier([2, 3, 5, 5, 7, 8, 11], [1, 1, 1, 0, 1, 0, 1])
    assert np.all(np.diff(s) <= 1e-12)


def test_km_matches_lifelines():
    from lifelines import KaplanMeierFitter

    times = [2, 3, 5, 5, 7, 8, 11]
    events = [1, 1, 1, 0, 1, 0, 1]
    t, s = sm.kaplan_meier(times, events)
    kmf = KaplanMeierFitter().fit(times, events)
    for ti, si in zip(t[1:], s[1:]):
        ref = float(kmf.survival_function_at_times(ti).iloc[0])
        assert si == pytest.approx(ref, abs=1e-9)


def test_km_empty_input():
    t, s = sm.kaplan_meier([], [])
    assert list(t) == [0.0] and list(s) == [1.0]


def test_km_shape_mismatch_raises():
    with pytest.raises(ValueError):
        sm.kaplan_meier([1, 2, 3], [1, 0])


def test_median_survival_time():
    # S(t) first reaches 0.5 at t=2 for [1,2,3,4] with all events
    assert sm.median_survival_time([1, 2, 3, 4], [1, 1, 1, 1]) == 2.0


# --------------------------------------------------------------------------
# Permissible pairs
# --------------------------------------------------------------------------


def test_permissible_both_events():
    assert sm.permissible_pairs([1, 2], [1, 1]) == [(0, 1)]


def test_permissible_both_censored_none():
    assert sm.permissible_pairs([1, 2], [0, 0]) == []


def test_permissible_event_vs_censored():
    assert sm.permissible_pairs([1, 5], [1, 0]) == [(0, 1)]
    assert sm.permissible_pairs([5, 1], [1, 0]) == []


# --------------------------------------------------------------------------
# Concordance index
# --------------------------------------------------------------------------


def test_cindex_perfect_and_worst():
    times, events = [1, 2, 3, 4], [1, 1, 1, 1]
    assert sm.concordance_index(times, [4, 3, 2, 1], events) == pytest.approx(1.0)
    assert sm.concordance_index(times, [1, 2, 3, 4], events) == pytest.approx(0.0)


def test_cindex_ties_half():
    assert sm.concordance_index([1, 2], [5, 5], [1, 1]) == pytest.approx(0.5)


# --------------------------------------------------------------------------
# Random Survival Forest
# --------------------------------------------------------------------------


def test_rsf_learns_signal():
    rng = np.random.default_rng(1)
    n = 200
    x = rng.uniform(0, 1, size=n)
    times = np.clip(20 * (1 - x) + rng.normal(0, 0.5, size=n), 0.1, None)
    events = np.ones(n, dtype=int)
    rsf = sm.RandomSurvivalForest(n_estimators=50, random_state=0).fit(
        x.reshape(-1, 1), times, events
    )
    c = sm.concordance_index(times, rsf.predict_risk(x.reshape(-1, 1)), events)
    assert c > 0.7
