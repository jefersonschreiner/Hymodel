"""
Low-flow module: fitting methods, flow duration, Qmld and standard output.

Validation strategy: synthetic data drawn from distributions with KNOWN
parameters; the fitted quantiles must recover the theoretical ones within a
tolerance compatible with the sample size.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from hymodel.hydrology import (TABLE_COLUMNS, DurationResult, Flow, FlowResult,
                               MeanFlowResult, read_csv, results_table, to_csv)
from hymodel.hydrology import _freq


# ---------------------------------------------------------------- helpers
class _Shift:
    def __init__(self, rv, a):
        self.rv, self.a = rv, a

    def rvs(self, size, random_state):
        return self.a + self.rv.rvs(size=size, random_state=random_state)

    def ppf(self, u):
        return self.a + self.rv.ppf(u)


class _Neg:   # minima: X = -Y, Y ~ rv
    def __init__(self, rv):
        self.rv = rv

    def rvs(self, size, random_state):
        return -self.rv.rvs(size=size, random_state=random_state)

    def ppf(self, u):
        return -self.rv.ppf(1 - np.asarray(u))


class _Exp:   # log-space distributions
    def __init__(self, rv):
        self.rv = rv

    def rvs(self, size, random_state):
        return np.exp(self.rv.rvs(size=size, random_state=random_state))

    def ppf(self, u):
        return np.exp(self.rv.ppf(u))


TRUE = {
    "weibull": _Shift(stats.weibull_min(c=2.5, scale=10), 30),
    "gumbel_min": stats.gumbel_l(loc=50, scale=5),
    "gev_min": _Neg(stats.genextreme(c=0.2, loc=-40, scale=8)),
    "gumbel_max": stats.gumbel_r(loc=100, scale=20),
    "gev": stats.genextreme(c=-0.1, loc=100, scale=20),     # scipy c = Hosking k
    "lognormal": stats.lognorm(s=0.4, scale=np.exp(3)),
    "lp3": _Exp(stats.pearson3(0.6, loc=3, scale=0.3)),
}
KIND = {d: ("max" if d in ("gumbel_max", "gev") else "min") for d in TRUE}


def _annual_series(values, kind="min", start_year=1800, block=10, seed=0):
    """
    Daily series (hydrological year Oct-Sep) whose annual D-day extreme
    (D <= block) is exactly values[i]: a constant block of `block` days in
    August holds the value; the rest of the year is far from it.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    idx = pd.date_range(f"{start_year - 1}-10-01", f"{start_year + n - 1}-09-30", freq="D")
    rng = np.random.default_rng(seed)
    span = values.max() - values.min() + 1
    if kind == "min":
        q = values.max() + span + rng.random(len(idx)) * span
    else:
        q = np.maximum(values.min() - span - rng.random(len(idx)) * span, 0.001)
    s = pd.Series(q, index=idx)
    for i, v in enumerate(values):
        y = start_year + i
        s.loc[f"{y}-08-05":pd.Timestamp(f"{y}-08-05") + pd.Timedelta(days=block - 1)] = v
    return s


# --------------------------------------------- fitting: all dist x method
@pytest.mark.parametrize("method", _freq.METHODS)
@pytest.mark.parametrize("dist", list(TRUE))
def test_fit_recovers_theoretical_quantiles(dist, method):
    rv = TRUE[dist]
    x = rv.rvs(size=5000, random_state=11)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = _freq.fit(x, dist, method)
    fam = _freq.FAMILIES[dist]
    for T in (2, 10, 50):
        u = 1 / T if KIND[dist] == "min" else 1 - 1 / T
        assert fam.ppf(p, u) == pytest.approx(rv.ppf(u), rel=0.04), (T, p)


@pytest.mark.parametrize("dist", ["gev_min", "lognormal", "lp3"])
def test_new_cdf_ppf_are_inverses(dist):
    x = TRUE[dist].rvs(size=2000, random_state=2)
    fam = _freq.FAMILIES[dist]
    p = _freq.fit(x, dist, "lmoments")
    u = np.array([0.02, 0.1, 0.5, 0.9, 0.98])
    assert fam.cdf(p, fam.ppf(p, u)) == pytest.approx(u, abs=1e-6)


def test_lp3_lmoments_matches_symmetric_case():
    # t3 = 0 -> Pearson III is Normal: sigma = l2*sqrt(pi)
    p = _freq._p3_from_lmoments(3.0, 0.2, 0.0)
    assert p["g"] == 0 and p["sigma"] == pytest.approx(0.2 * np.sqrt(np.pi))


def test_log_distributions_reject_zero_flows():
    x = np.array([0.0, 1.2, 2.0, 3.1, 4.4, 5.0])
    for dist in ("lognormal", "lp3"):
        for method in _freq.METHODS:
            with pytest.raises(ValueError, match="Q > 0"):
                _freq.fit(x, dist, method)


# ---------------------------------------------- end to end: Qn,T from Flow
@pytest.mark.parametrize("dist, method", [
    ("weibull", "lmoments"), ("weibull", "moments"), ("weibull", "mle"),
    ("gumbel_min", "moments"), ("gev_min", "mle"),
    ("lognormal", "lmoments"), ("lp3", "moments"), ("lp3", "mle"),
])
def test_min_flow_recovers_q7_10(dist, method):
    rv = TRUE[dist]
    minima = rv.rvs(size=400, random_state=21)
    f = Flow(_annual_series(minima, "min"), start_month=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = f.min_flow(7, 10, dist=dist, method=method, n_boot=0)
    assert np.allclose(r.annual_extremes.to_numpy(), minima)    # extremes are exact
    assert r.label == "Q7,10" and r.method == method and r.dist == dist
    assert r.value == pytest.approx(rv.ppf(0.1), rel=0.05)


@pytest.mark.parametrize("dist, method", [
    ("gumbel_max", "mle"), ("gev", "lmoments"), ("lognormal", "moments"), ("lp3", "lmoments"),
])
def test_max_flow_recovers_quantile(dist, method):
    rv = TRUE[dist]
    maxima = rv.rvs(size=400, random_state=22)
    f = Flow(_annual_series(maxima, "max"), start_month=10)
    r = f.max_flow(1, 20, dist=dist, method=method, n_boot=0)
    # n = 400: the standard error of the 20-year quantile is ~3 %, so the
    # tolerance is ~3 standard errors (the sample's own empirical Q95 is 9 %
    # above the true value for lognormal with this seed).
    assert r.value == pytest.approx(rv.ppf(1 - 1 / 20), rel=0.10)


def test_generic_duration_qn_t():
    s = _annual_series(TRUE["weibull"].rvs(size=60, random_state=3), "min", block=40)
    f = Flow(s, start_month=10)
    r1, r7, r30 = (f.min_flow(d, 10, n_boot=0) for d in (1, 7, 30))
    assert (r1.label, r7.label, r30.label) == ("Q1,10", "Q7,10", "Q30,10")
    # 40-day constant block: the 1-, 7- and 30-day minima coincide
    assert r1.value == pytest.approx(r7.value) == pytest.approx(r30.value)


def test_bootstrap_works_for_every_method():
    rv = TRUE["weibull"]
    f = Flow(_annual_series(rv.rvs(size=40, random_state=5), "min"), start_month=10)
    for method in _freq.METHODS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = f.min_flow(7, 10, method=method, n_boot=60, seed=1)
        assert r.ci is not None and r.ci[0] < r.value < r.ci[1]
        assert r.diagnostics["ks_pvalue_method"] == "bootstrap"


def test_dist_kind_and_method_validation():
    f = Flow(_annual_series(TRUE["weibull"].rvs(size=20, random_state=1), "min"))
    with pytest.raises(ValueError):
        f.min_flow(7, 10, dist="gumbel_max")
    with pytest.raises(ValueError):
        f.max_flow(1, 10, dist="gev_min")
    with pytest.raises(ValueError):
        f.min_flow(7, 10, method="pwm")


def test_gap_criterion_and_hydro_year_are_operator_choices():
    s = _annual_series(TRUE["weibull"].rvs(size=30, random_state=4), "min")
    s.loc["1810-01-01":"1810-01-25"] = np.nan                # 25 days missing in 1810
    f = Flow(s, start_month=10, min_days_per_year=365)
    with pytest.warns(UserWarning, match="1810"):
        r = f.min_flow(7, 10, n_boot=0)
    assert 1810 in r.diagnostics["dropped_years"]
    r = f.min_flow(7, 10, n_boot=0, min_days_per_year=330)
    assert 1810 not in r.diagnostics["dropped_years"]
    assert r.diagnostics["hydro_year_start"] == "10-01"
    r = f.min_flow(7, 10, n_boot=0, min_days_per_year=330, start_month=3)
    assert r.diagnostics["hydro_year_start"] == "03-01"


# ------------------------------------------------------- flow duration
def _iid_daily(years=40, seed=7):
    idx = pd.date_range("1980-10-01", periods=int(years * 365.25), freq="D")
    rv = stats.lognorm(s=0.8, scale=30)
    return pd.Series(rv.rvs(size=len(idx), random_state=seed), index=idx, name="65310000"), rv


def test_qx_recovers_theoretical_quantile_period_and_annual():
    s, rv = _iid_daily()
    f = Flow(s, start_month=10)
    for x in (50, 90, 95, 98):
        true = rv.ppf(1 - x / 100)
        assert f.qx(x) == pytest.approx(true, rel=0.03)
        assert f.qx(x, mode="annual") == pytest.approx(true, rel=0.04)


def test_flow_duration_interpolation_is_explicit():
    s = pd.Series(np.arange(1, 101, dtype=float),
                  index=pd.date_range("2000-01-01", periods=100, freq="D"))
    f = Flow(s, min_days_per_year=1)
    assert f.qx(90) == pytest.approx(10.9)                     # type 7: 1 + 0.1*99
    assert f.qx(90, interp="weibull") == pytest.approx(10.1)   # p(n+1) = 10.1
    assert f.qx(90, interp="lower") == 10.0


def test_flow_duration_annual_mode_details():
    s, _ = _iid_daily(10)
    s.loc["1985-02-01":"1985-04-30"] = np.nan                   # hydro year 1985 incomplete
    f = Flow(s, start_month=10)
    with pytest.warns(UserWarning, match="1985"):
        r = f.flow_duration([90, 95], mode="anual")             # Portuguese alias
    assert isinstance(r, DurationResult) and r.mode == "annual"
    assert 1985 not in r.by_year.index and 1985 in r.dropped_years
    assert r["Q95"] == pytest.approx(r.by_year["Q95"].median())
    rm = f.flow_duration([95], mode="annual", stat="mean", min_days_per_year=200)
    assert 1985 in rm.by_year.index
    assert rm["Q95"] == pytest.approx(rm.by_year["Q95"].mean())
    # period mode keeps every observed day unless a criterion is given
    assert f.flow_duration([95]).n_days == int(s.notna().sum())
    with pytest.raises(ValueError):
        f.flow_duration([95], mode="monthly")
    with pytest.raises(ValueError):
        f.flow_duration([95], mode="annual", stat="max")


def test_permanence_is_backward_compatible_and_accepts_mode():
    s, _ = _iid_daily(5)
    f = Flow(s)
    old = f.permanence([90, 95])
    assert isinstance(old, pd.Series) and list(old.index) == ["Q90", "Q95"]
    assert old["Q95"] == pytest.approx(f.qx(95))
    assert f.permanence([95], mode="annual")["Q95"] == pytest.approx(f.qx(95, mode="annual"))


# ------------------------------------------------------------- Qmld
def test_mean_flow_annual_vs_daily():
    idx = pd.date_range("2000-10-01", "2002-09-30", freq="D")
    s = pd.Series(np.where(idx < "2001-10-01", 10.0, 20.0), index=idx)
    s.loc["2002-01-01":"2002-03-31"] = np.nan        # 90 days missing in year 2002
    f = Flow(s, start_month=10, min_days_per_year=200)
    a = f.mean_flow()
    assert isinstance(a, MeanFlowResult) and a.value == pytest.approx(15.0)
    d = f.mean_flow(how="daily")
    n1, n2 = 365, 365 - 90
    assert d.value == pytest.approx((10 * n1 + 20 * n2) / (n1 + n2))
    with pytest.warns(UserWarning):
        only1 = f.mean_flow(min_days_per_year=300)
    assert only1.value == pytest.approx(10.0) and only1.n_years == 1
    with pytest.raises(ValueError):
        f.mean_flow(how="median")


# ----------------------------------------------------- standard output
def test_results_table_has_fixed_layout_and_csv_round_trip(tmp_path):
    s, _ = _iid_daily(30)
    f = Flow(s, start_month=10)
    items = [f.min_flow(7, 10, n_boot=50, seed=1), f.max_flow(1, 100, n_boot=0),
             f.flow_duration([90, 95]), f.flow_duration([95], mode="annual"), f.mean_flow()]
    t = results_table(items)
    assert tuple(t.columns) == TABLE_COLUMNS
    assert list(t["label"]) == ["Q7,10", "Qmax1,100", "Q90", "Q95", "Q95", "Qmld"]
    assert list(t["statistic"]) == ["min_flow", "max_flow", "duration", "duration",
                                    "duration", "mean_flow"]
    assert (t["station"] == "65310000").all() and (t["unit"] == "m3/s").all()
    assert t.loc[0, "ci_low"] < t.loc[0, "value"] < t.loc[0, "ci_high"]
    assert np.isnan(t.loc[2, "return_period_y"]) and t.loc[2, "exceedance_pct"] == 90

    path = tmp_path / "res.csv"
    written = to_csv(items, path)
    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert header == ";".join(TABLE_COLUMNS)
    back = read_csv(path)
    assert tuple(back.columns) == TABLE_COLUMNS
    np.testing.assert_allclose(back["value"], written["value"], rtol=1e-5)
    assert list(back["station"]) == list(written["station"])


def test_single_result_to_frame_and_empty_table():
    s, _ = _iid_daily(10)
    r = Flow(s, station="X1").min_flow(7, 10, dist="lognormal", n_boot=0)
    assert isinstance(r, FlowResult)
    row = r.to_frame()
    assert tuple(row.columns) == TABLE_COLUMNS and len(row) == 1 and row.loc[0, "station"] == "X1"
    assert tuple(results_table(r).columns) == TABLE_COLUMNS
    assert tuple(results_table([]).columns) == TABLE_COLUMNS and results_table([]).empty
