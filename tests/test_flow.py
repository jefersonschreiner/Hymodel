import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from hymodel.hydrology import Flow, FlowResult, LowFlow, LowFlowResult
from hymodel.hydrology import flow as flow_mod


def daily_series(years=30, seed=1, start="1990-01-01"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=int(years * 365.25), freq="D")
    doy = idx.dayofyear.values
    q = 20 + 10 * np.sin(2 * np.pi * doy / 365) + rng.gamma(2, 2, len(idx))
    return pd.Series(q, index=idx)


# ---------------- L-moments and distributions ----------------
def test_lmoments_of_known_sample():
    # for 1..n: l1 = (n+1)/2, t3 = 0 (symmetric)
    l1, l2, t3, t4 = flow_mod._lmoments(np.arange(1, 101))
    assert l1 == pytest.approx(50.5)
    assert t3 == pytest.approx(0.0, abs=1e-9)


def test_lmoments_rejects_small_and_constant_samples():
    with pytest.raises(ValueError):
        flow_mod._lmoments([1, 2, 3])
    with pytest.raises(ValueError):
        flow_mod._lmoments([2.0] * 10)


@pytest.mark.parametrize("dist, rv", [
    ("gumbel_max", stats.gumbel_r(loc=100, scale=20)),
    ("gev", stats.genextreme(c=-0.15, loc=100, scale=20)),  # scipy c = -k  (heavy tail)
])
def test_max_distributions_recover_quantile(dist, rv):
    x = rv.rvs(size=20000, random_state=3)
    spec = flow_mod._DISTS[dist]
    p = spec.fit(*flow_mod._lmoments(x)[:3])
    assert spec.ppf(p, 0.99) == pytest.approx(rv.ppf(0.99), rel=0.03)
    # cdf and ppf are inverses
    u = np.array([0.05, 0.5, 0.9])
    assert spec.cdf(p, spec.ppf(p, u)) == pytest.approx(u, abs=1e-6)


def test_min_distributions_recover_quantile():
    # Gumbel for minima = -(Gumbel for maxima)
    x = -stats.gumbel_r(loc=-50, scale=5).rvs(size=20000, random_state=4)
    spec = flow_mod._DISTS["gumbel_min"]
    p = spec.fit(*flow_mod._lmoments(x)[:3])
    true_q10 = -stats.gumbel_r(loc=-50, scale=5).ppf(0.9)
    assert spec.ppf(p, 0.10) == pytest.approx(true_q10, rel=0.01)
    # 3-parameter Weibull minima
    w = 30 + stats.weibull_min(c=2.5, scale=10).rvs(size=20000, random_state=5)
    spec = flow_mod._DISTS["weibull"]
    p = spec.fit(*flow_mod._lmoments(w)[:3])
    assert spec.ppf(p, 0.10) == pytest.approx(30 + stats.weibull_min(2.5, scale=10).ppf(0.10), rel=0.01)


# ---------------- construction / gaps ----------------
def test_requires_series_with_datetime_index():
    with pytest.raises(TypeError):
        Flow(np.arange(10.0))
    with pytest.raises(TypeError):
        Flow(pd.Series(np.arange(10.0)))
    with pytest.raises(ValueError):
        Flow(pd.Series([], index=pd.DatetimeIndex([]), dtype=float))


def test_rejects_non_daily_series():
    s = pd.Series(np.arange(48.0), index=pd.date_range("2000-01-01", periods=48, freq="h"))
    with pytest.raises(ValueError):
        Flow(s)
    m = pd.Series(np.arange(24.0), index=pd.date_range("2000-01-31", periods=24, freq="30D"))
    with pytest.raises(ValueError):
        Flow(m)


def test_removed_rows_are_treated_as_gaps():
    # The old implementation rolled over ROWS: removing 30 days silently glued
    # the two sides together. Now the 30 days become NaN and kill every window
    # that touches them (30 + 2*3 for a centered 7-day window).
    s = daily_series(3)
    f_ok = Flow(s, min_days_per_year=1)
    f_gap = Flow(s.drop(s.index[400:430]), min_days_per_year=1)
    assert f_gap.missing_days == 30
    r_ok = f_ok._window(7, "center").notna().sum()
    r_gap = f_gap._window(7, "center").notna().sum()
    assert r_ok - r_gap == 30 + 6


def test_year_with_too_many_gaps_is_dropped():
    s = daily_series(10)
    clean = Flow(s).annual_minima(7)
    holes = s.copy()
    holes.loc["1995-03-01":"1995-05-31"] = np.nan          # ~92 days inside hydro year 1995
    f = Flow(holes)
    assert 1995 in clean.index and 1995 not in f.annual_minima(7).index


def test_scattered_one_day_gaps_do_not_drop_the_year():
    # Completeness counts observed days, not complete 7-day windows: three
    # isolated missing days cost 3 days (363 left), not 21 windows (345).
    s = daily_series(10)
    s.loc[["1995-01-10", "1995-04-10", "1995-07-10"]] = np.nan
    assert 1995 in Flow(s).annual_minima(7).index


def test_min_days_per_year_chosen_by_user():
    s = daily_series(10)
    s.loc["1995-03-01":"1995-03-20"] = np.nan              # 20 days missing in 1995
    f = Flow(s)                                            # 345 valid < default 350
    assert 1995 not in f.annual_minima(7).index
    assert 1995 in f.annual_minima(7, min_days_per_year=340).index      # per call
    assert 1995 in Flow(s, min_days_per_year=340).annual_minima(7).index  # per instance
    r = f.min_flow(7, 10, n_boot=0, min_days_per_year=340)
    assert r.diagnostics["min_days_per_year"] == 340
    assert 1995 not in r.diagnostics["dropped_years"]
    for bad in (0, 367):
        with pytest.raises(ValueError):
            Flow(s, min_days_per_year=bad)
        with pytest.raises(ValueError):
            f.annual_minima(7, min_days_per_year=bad)


def test_dropped_years_are_reported():
    s = daily_series(10)
    s.loc["1995-03-01":"1995-05-31"] = np.nan
    with pytest.warns(UserWarning, match="1995"):
        mins = Flow(s).annual_minima(7)
    assert 1995 in mins.attrs["dropped_years"]
    assert mins.attrs["dropped_years"][1995] == 365 - 92


def test_duplicate_dates_warn():
    s = daily_series(2)
    dup = pd.concat([s, s.iloc[:5]])
    with pytest.warns(UserWarning):
        Flow(dup)


def test_start_date_validation():
    s = daily_series(2)
    with pytest.raises(ValueError):
        Flow(s, start_month=13)
    with pytest.raises(ValueError):
        Flow(s, start_month=2, start_day=30)
    with pytest.raises(TypeError):
        Flow(s, start_month="10")


# ---------------- hydrological year ----------------
def test_hydrological_year_labels():
    s = daily_series(4)
    f = Flow(s, start_month=10, start_day=1)
    lab = pd.Series(f._hydro_year_labels(), index=f.series.index)
    assert lab["1991-09-30"] == 1991 and lab["1991-10-01"] == 1992
    assert lab["1992-09-30"] == 1992
    # calendar year
    cal = pd.Series(Flow(s, start_month=1)._hydro_year_labels(), index=f.series.index)
    assert cal["1991-01-01"] == 1991 and cal["1991-12-31"] == 1991


def test_annual_extremes_min_max_and_alignment():
    s = daily_series(10)
    f = Flow(s)
    mn, mx = f.annual_extremes("min", 7), f.annual_extremes("max", 7)
    assert (mx > mn).all()
    assert f.annual_extremes("min", 1).iloc[0] >= s.min()
    # trailing vs centered give different (but close) results
    a, b = f.annual_minima(7, align="center"), f.annual_minima(7, align="trailing")
    assert not np.allclose(a.values, b.values)
    with pytest.raises(ValueError):
        f.annual_extremes("median")
    with pytest.raises(ValueError):
        f.annual_extremes("min", 7, align="left")


# ---------------- frequency analysis ----------------
def test_min_flow_basic_result_and_alias():
    f = Flow(daily_series(30))
    r = f.min_flow(7, 10, seed=1)
    assert isinstance(r, FlowResult) and r.kind == "min"
    assert r.value == pytest.approx(11.878, abs=0.01)           # regression value
    assert r.ci[0] < r.value < r.ci[1]
    assert r.label == "Q7,10" and "Q7,10" in repr(r)
    assert r.annual_minima is r.annual_extremes
    assert LowFlow is Flow and LowFlowResult is FlowResult


def test_min_flow_quantile_monotonic_in_return_period():
    f = Flow(daily_series(30))
    q2 = f.min_flow(7, 2, n_boot=0).value
    q10 = f.min_flow(7, 10, n_boot=0).value
    q50 = f.min_flow(7, 50, n_boot=0).value
    assert q2 > q10 > q50


def test_max_flow_quantile_monotonic_and_greater_than_min():
    f = Flow(daily_series(30), start_month=1)
    q10 = f.max_flow(1, 10, n_boot=0).value
    q100 = f.max_flow(1, 100, n_boot=0).value
    assert q100 > q10 > f.min_flow(7, 10, n_boot=0).value
    r = f.max_flow(1, 100, dist="gev", n_boot=0)
    assert r.label == "Qmax1,100" and "k" in r.params


def test_dist_must_match_kind():
    f = Flow(daily_series(30))
    with pytest.raises(ValueError):
        f.min_flow(7, 10, dist="gev")
    with pytest.raises(ValueError):
        f.max_flow(1, 100, dist="weibull")


def test_argument_validation():
    f = Flow(daily_series(30))
    with pytest.raises(ValueError):
        f.min_flow(7, 1)                      # T must be > 1
    with pytest.raises(ValueError):
        f.min_flow(0, 10)
    with pytest.raises(ValueError):
        f.min_flow(7, 10, method="xyz")            # unknown fitting method
    with pytest.raises(ValueError):
        f.min_flow(7, 10, ci_level=1.5)


def test_too_few_years():
    f = Flow(daily_series(3))
    with pytest.raises(ValueError):
        f.min_flow(7, 10)


def test_bootstrap_is_reproducible_and_pvalue_is_more_conservative():
    f = Flow(daily_series(30))
    a, b = f.min_flow(7, 10, seed=7), f.min_flow(7, 10, seed=7)
    assert a.ci == b.ci
    d = a.diagnostics
    assert d["ks_pvalue_method"] == "bootstrap"
    assert d["ks_pvalue"] < d["ks_pvalue_asymptotic"]       # asymptotic p is optimistic
    off = f.min_flow(7, 10, n_boot=0).diagnostics
    assert off["ks_pvalue"] == off["ks_pvalue_asymptotic"] and f.min_flow(7, 10, n_boot=0).ci is None


def test_start_month_can_be_overridden_per_call():
    f = Flow(daily_series(30), start_month=10)
    cal = f.annual_maxima(1, start_month=1, start_day=1)
    hyd = f.annual_maxima(1)
    assert len(cal) != len(hyd) or not np.array_equal(cal.index, hyd.index)


# ---------------- permanence ----------------
def test_permanence_quantiles():
    s = pd.Series(np.arange(1, 101, dtype=float),
                  index=pd.date_range("2000-01-01", periods=100, freq="D"))
    f = Flow(s, min_days_per_year=1)
    q = f.permanence([50, 90, 95])
    assert list(q.index) == ["Q50", "Q90", "Q95"]
    assert q["Q50"] == pytest.approx(50.5)
    assert q["Q90"] < q["Q50"] and q["Q95"] < q["Q90"]


def test_permanence_ignores_nan_and_filters_months():
    s = daily_series(5)
    s.iloc[10:20] = np.nan
    f = Flow(s)
    assert np.isfinite(f.permanence().values).all()
    wet = f.permanence([90], months=[1, 2, 3])["Q90"]
    assert wet != f.permanence([90])["Q90"]
    with pytest.raises(ValueError):
        f.permanence([0])
    with pytest.raises(ValueError):
        f.permanence([90], months=[13])


def test_permanence_curve_is_decreasing():
    c = Flow(daily_series(5)).permanence_curve()
    assert (np.diff(c["flow"]) <= 0).all() and (np.diff(c["exceedance"]) > 0).all()
    assert c["exceedance"].iloc[-1] < 100
