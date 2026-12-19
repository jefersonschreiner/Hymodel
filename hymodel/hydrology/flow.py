# Flow Module - Low-flow and high-flow frequency analysis (Q7,10, Qmax,100, ...)
# and flow-duration statistics (Q50, Q90, Q95, ...)

import calendar
import warnings
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import kstest

from ..common.validation import check_positive, check_positive_int

__all__ = [
    "Flow",
    "FlowResult",
    "DurationResult",
    "MeanFlowResult",
    "TABLE_COLUMNS",
    "results_table",
    "to_csv",
    "read_csv",
    "LowFlow",        # backward-compatible alias of Flow
    "LowFlowResult",  # backward-compatible alias of FlowResult
]

from ._freq import (  # noqa: F401  (re-exported for backward compatibility)
    EULER, FAMILIES, METHODS, _DISTS, _Dist, _ks_stat, _lmoments, fit as _fit,
)

# ----------------------------------------------------------------------
# Result

@dataclass
class FlowResult:
    """
    Result of a flow frequency analysis (low or high flows).

    Attributes
    ----------
    value : float
        Estimated quantile (m³/s).
    kind : {'min', 'max'}
    duration : int
        Averaging window in days.
    return_period : float
        Return period in years.
    ci : (float, float) or None
        Confidence interval of ``value`` (parametric bootstrap).
    ci_level : float or None
        Confidence level of ``ci`` (e.g. 0.90).
    """
    value: float
    kind: str
    duration: int
    return_period: float
    dist: str
    method: str
    annual_extremes: pd.Series
    params: dict
    diagnostics: dict = field(default_factory=dict)
    ci: Optional[Tuple[float, float]] = None
    ci_level: Optional[float] = None
    station: Optional[str] = None

    @property
    def annual_minima(self) -> pd.Series:
        # backward-compatible name (LowFlowResult)
        return self.annual_extremes

    @property
    def label(self) -> str:
        t = f"{self.return_period:g}"
        return f"Q{self.duration},{t}" if self.kind == "min" else f"Qmax{self.duration},{t}"

    def __repr__(self):
        ci = ""
        if self.ci is not None:
            ci = f" [IC {self.ci_level:.0%}: {self.ci[0]:.3f} - {self.ci[1]:.3f}]"
        return (
            f"FlowResult({self.label} = {self.value:.3f} m³/s{ci}, "
            f"dist='{self.dist}', n_years={len(self.annual_extremes)})"
        )

    def to_frame(self) -> pd.DataFrame:
        """One row in the standard result layout (see ``TABLE_COLUMNS``)."""
        d = self.diagnostics
        years = self.annual_extremes.index
        lo, hi = self.ci if self.ci is not None else (np.nan, np.nan)
        return _row(
            station=self.station, statistic=f"{self.kind}_flow", label=self.label,
            value=self.value, ci_low=lo, ci_high=hi, ci_level=self.ci_level,
            duration_d=self.duration, return_period_y=self.return_period,
            dist=self.dist, method=self.method, aggregation=d.get("align"),
            n_years=d.get("n_years"),
            period_start=int(years.min()) if len(years) else None,
            period_end=int(years.max()) if len(years) else None,
            hydro_year_start=d.get("hydro_year_start"),
            min_days_per_year=d.get("min_days_per_year"),
            ks_stat=d.get("ks_stat"), ks_pvalue=d.get("ks_pvalue"),
            ks_pvalue_method=d.get("ks_pvalue_method"),
        )


@dataclass
class DurationResult:
    """
    Flow-duration quantiles (Q50, Q95, ...). ``values`` is a Series indexed by
    label; ``by_year`` holds the annual values when mode='annual'.
    """
    values: pd.Series
    probs: np.ndarray
    mode: str
    interp: str
    stat: Optional[str]
    n_days: int
    n_years: int
    period: Tuple[pd.Timestamp, pd.Timestamp]
    hydro_year_start: str
    min_days_per_year: Optional[int]
    months: Optional[Tuple[int, ...]] = None
    dropped_years: dict = field(default_factory=dict)
    by_year: Optional[pd.DataFrame] = None
    station: Optional[str] = None

    def __getitem__(self, label):
        return self.values[label]

    def __repr__(self):
        vals = ", ".join(f"{k} = {v:.3f}" for k, v in self.values.items())
        return f"DurationResult({vals} m³/s, mode='{self.mode}', n_years={self.n_years})"

    def to_frame(self) -> pd.DataFrame:
        """One row per quantile in the standard result layout."""
        agg = self.interp if self.mode == "period" else f"{self.stat}/{self.interp}"
        if self.months is not None:
            agg += " months=" + "-".join(str(m) for m in self.months)
        rows = [
            _row(station=self.station, statistic="duration", label=lab, value=v,
                 exceedance_pct=float(p), mode=self.mode, aggregation=agg,
                 n_years=self.n_years, n_days=self.n_days,
                 period_start=self.period[0].date().isoformat(),
                 period_end=self.period[1].date().isoformat(),
                 hydro_year_start=self.hydro_year_start,
                 min_days_per_year=self.min_days_per_year)
            for (lab, v), p in zip(self.values.items(), self.probs)
        ]
        return pd.concat(rows, ignore_index=True)


@dataclass
class MeanFlowResult:
    """Long-term mean flow (Qmld)."""
    value: float
    how: str
    n_days: int
    n_years: int
    period: Tuple[pd.Timestamp, pd.Timestamp]
    hydro_year_start: str
    min_days_per_year: int
    dropped_years: dict = field(default_factory=dict)
    by_year: Optional[pd.Series] = None
    station: Optional[str] = None

    def __float__(self):
        return float(self.value)

    def __repr__(self):
        return f"MeanFlowResult(Qmld = {self.value:.3f} m³/s, how='{self.how}', n_years={self.n_years})"

    def to_frame(self) -> pd.DataFrame:
        """One row in the standard result layout."""
        return _row(
            station=self.station, statistic="mean_flow", label="Qmld", value=self.value,
            aggregation=self.how, n_years=self.n_years, n_days=self.n_days,
            period_start=self.period[0].date().isoformat(),
            period_end=self.period[1].date().isoformat(),
            hydro_year_start=self.hydro_year_start,
            min_days_per_year=self.min_days_per_year,
        )


# ----------------------------------------------------------------------
# Standard result table

TABLE_COLUMNS = (
    "station",            # station code
    "statistic",          # min_flow | max_flow | duration | mean_flow
    "label",              # Q7,10 | Qmax1,100 | Q95 | Qmld
    "value",              # m³/s
    "unit",
    "ci_low", "ci_high", "ci_level",
    "duration_d",         # averaging window (days)       - min_flow / max_flow
    "return_period_y",    # return period (years)          - min_flow / max_flow
    "exceedance_pct",     # exceedance percentage          - duration
    "mode",               # period | annual                - duration
    "aggregation",        # window align / quantile rule / mean type
    "dist", "method",     # fitted distribution and method - min_flow / max_flow
    "n_years", "n_days",
    "period_start", "period_end",
    "hydro_year_start",   # MM-DD
    "min_days_per_year",
    "ks_stat", "ks_pvalue", "ks_pvalue_method",
)

_NUMERIC = ("value", "ci_low", "ci_high", "ci_level", "duration_d", "return_period_y",
            "exceedance_pct", "n_years", "n_days", "min_days_per_year",
            "ks_stat", "ks_pvalue")


def _row(**kw) -> pd.DataFrame:
    unknown = set(kw) - set(TABLE_COLUMNS)
    if unknown:
        raise KeyError(f"Unknown result columns: {sorted(unknown)}")
    kw.setdefault("unit", "m3/s")
    return _standardize(pd.DataFrame([kw]))


def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reindex(columns=list(TABLE_COLUMNS))
    for c in _NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in set(TABLE_COLUMNS) - set(_NUMERIC):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    return df


def results_table(results: Iterable) -> pd.DataFrame:
    """
    Stack results (FlowResult, DurationResult, MeanFlowResult or DataFrames
    already in the standard layout) into one table with ``TABLE_COLUMNS``.
    """
    if hasattr(results, "to_frame") or isinstance(results, pd.DataFrame):
        results = [results]
    frames = [r if isinstance(r, pd.DataFrame) else r.to_frame() for r in results]
    if not frames:
        return _standardize(pd.DataFrame(columns=list(TABLE_COLUMNS)))
    return _standardize(pd.concat([_standardize(f) for f in frames], ignore_index=True))


def to_csv(results, path, sep: str = ";", decimal: str = ",", float_format: str = "%.6g",
           encoding: str = "utf-8") -> pd.DataFrame:
    """
    Write results to CSV in the standard layout (always the same columns, in
    the same order). Returns the table that was written.
    """
    table = results_table(results)
    table.to_csv(path, sep=sep, decimal=decimal, float_format=float_format,
                 index=False, encoding=encoding)
    return table


def read_csv(path, sep: str = ";", decimal: str = ",", encoding: str = "utf-8") -> pd.DataFrame:
    """Read a CSV written by ``to_csv`` back into the standard layout."""
    return _standardize(pd.read_csv(path, sep=sep, decimal=decimal, encoding=encoding,
                                    dtype={"station": str}))


# ----------------------------------------------------------------------
# Main class

class Flow:
    """
    Flow statistics of a daily streamflow series.

    Covers low flows (Q7,10 ...), high flows (annual maxima) and
    flow-duration statistics (Q90, Q95 ...).

    Parameters
    ----------
    series : pandas.Series
        Daily streamflow with a DatetimeIndex. Days missing from the index
        are treated as gaps (NaN): the series is re-indexed to a full daily
        calendar, so a D-day window always means D consecutive days.
    start_month, start_day : int, default 10, 1
        Start of the hydrological year (October 1st is the usual choice for
        low flows in Brazil). Each method accepts its own value, so low and
        high flows can use different years.
    min_days_per_year : int, default 350
        Minimum number of days with observed flow (1 to 366) required for a
        hydrological year to be kept. It counts days, not D-day windows: a
        single missing day costs one day, not the D windows that contain it.
        A partial year biases minima upwards (and maxima downwards). Each
        frequency method accepts its own value, overriding this one.
    station : str, optional
        Station code, written in the result tables. Default: ``series.name``.
    """

    def __init__(
        self,
        series: pd.Series,
        start_month: int = 10,
        start_day: int = 1,
        min_days_per_year: int = 350,
        station: Optional[str] = None,
    ):
        if not isinstance(series, pd.Series):
            raise TypeError("series must be a pandas.Series with a DatetimeIndex.")
        if not isinstance(series.index, pd.DatetimeIndex):
            raise TypeError(
                "series must have a DatetimeIndex. "
                f"Got index of type {type(series.index).__name__}."
            )
        if series.empty:
            raise ValueError("series must not be empty.")

        self._check_start(start_month, start_day)
        self._check_min_days(min_days_per_year)

        s = series.astype(float).sort_index()
        if s.index.has_duplicates:
            n_dup = int(s.index.duplicated().sum())
            warnings.warn(f"{n_dup} duplicated date(s) in series; keeping the first.")
            s = s[~s.index.duplicated(keep="first")]
        if not (s.index == s.index.normalize()).all():
            raise ValueError(
                "series must be daily (found timestamps with a time of day). "
                "Resample it first, e.g. series.resample('D').mean()."
            )
        if len(s) > 1 and s.index.to_series().diff().median() > pd.Timedelta(days=1):
            raise ValueError("series must have daily resolution.")

        # Full daily calendar: absent days become explicit NaN.
        self.series = s.asfreq("D")
        self.missing_days = int(self.series.isna().sum())
        self.start_month = int(start_month)
        self.start_day = int(start_day)
        self.min_days_per_year = int(min_days_per_year)
        if station is None and series.name is not None:
            station = series.name
        self.station = None if station is None else str(station)

    # ----------------------------------------------------------------------
    # Internal helpers

    @staticmethod
    def _check_start(month, day):
        month = check_positive_int(month, "start_month")
        day = check_positive_int(day, "start_day")
        if month > 12:
            raise ValueError("start_month must be between 1 and 12.")
        if day > calendar.monthrange(2001, month)[1]:
            raise ValueError(f"start_day={day} is not valid for month {month}.")
        return month, day

    @staticmethod
    def _check_min_days(value) -> int:
        value = check_positive_int(value, "min_days_per_year")
        if value > 366:
            raise ValueError(
                f"min_days_per_year must be between 1 and 366. Got {value}."
            )
        return value

    def _hydro_year_labels(self, start_month=None, start_day=None) -> np.ndarray:
        """
        Label of the hydrological year of each day.

        A hydrological year is labelled by the calendar year in which it ENDS.
        With start (Oct, 1), Oct 2020 -> Sep 2021 is year 2021.
        """
        m0, d0 = self._check_start(
            self.start_month if start_month is None else start_month,
            self.start_day if start_day is None else start_day,
        )
        idx = self.series.index
        year = idx.year.to_numpy()
        if (m0, d0) == (1, 1):
            return year
        month, day = idx.month.to_numpy(), idx.day.to_numpy()
        started = (month > m0) | ((month == m0) & (day >= d0))
        return year + started.astype(int)

    def _window(self, duration: int, align: str) -> pd.Series:
        """Rolling mean over `duration` consecutive days (NaN if any is missing)."""
        if duration == 1:
            return self.series
        return self.series.rolling(
            window=duration, center=(align == "center"), min_periods=duration
        ).mean()

    def _valid_values(self, months: Optional[Sequence[int]] = None) -> pd.Series:
        s = self.series.dropna()
        if months is not None:
            s = s[s.index.month.isin(list(months))]
        if s.empty:
            raise ValueError("No valid data for the requested period.")
        return s

    # ----------------------------------------------------------------------
    # Annual extremes

    def annual_extremes(
        self,
        kind: str = "min",
        duration: int = 7,
        start_month: Optional[int] = None,
        start_day: Optional[int] = None,
        align: str = "center",
        min_days_per_year: Optional[int] = None,
    ) -> pd.Series:
        """
        Annual series of the minimum / maximum D-day mean flow.

        Parameters
        ----------
        kind : {'min', 'max'}
        duration : int, default 7
            Averaging window in days (use 1 for annual maximum daily flow).
        start_month, start_day : int, optional
            Override the hydrological year of the instance.
        align : {'center', 'trailing'}, default 'center'
            'center': the window is centred on each day (t-3..t+3 for 7 days).
            'trailing': the window ends on each day (t-6..t).
        min_days_per_year : int, optional
            Minimum number of days with observed flow for a year to be kept
            (1 to 366). Overrides the value of the instance.

        Returns
        -------
        pandas.Series indexed by hydrological year label. Years that were
        discarded are listed in ``result.attrs['dropped_years']`` as
        {year: number of valid days}, and a warning names them.
        """
        if kind not in ("min", "max"):
            raise ValueError("kind must be 'min' or 'max'.")
        if align not in ("center", "trailing"):
            raise ValueError("align must be 'center' or 'trailing'.")
        d = check_positive_int(duration, "duration")
        min_days = (self.min_days_per_year if min_days_per_year is None
                    else self._check_min_days(min_days_per_year))
        if len(self.series) < d:
            raise ValueError(
                f"series has only {len(self.series)} points, "
                f"cannot compute a {d}-day rolling mean."
            )

        rolled = self._window(d, align)
        labels = self._hydro_year_labels(start_month, start_day)
        df = pd.DataFrame({
            "q": rolled.to_numpy(),
            "observed": self.series.notna().to_numpy(),
            "year": labels,
        })

        # Completeness is judged on observed DAYS. Extremes are taken over the
        # D-day windows that are complete (no missing day inside).
        valid_days = df.groupby("year")["observed"].sum().astype(int)
        grouped = df.dropna(subset=["q"]).groupby("year")["q"]
        extremes = grouped.min() if kind == "min" else grouped.max()

        keep = valid_days.index[valid_days >= min_days].intersection(extremes.index)
        dropped = valid_days.drop(keep)
        extremes = extremes.loc[keep]

        if extremes.empty:
            raise ValueError(
                f"No hydrological year has at least {min_days} valid days "
                f"(and one complete {d}-day window). Check gaps in the series "
                "or lower min_days_per_year."
            )
        if not dropped.empty:
            listed = ", ".join(f"{y} ({n} d)" for y, n in dropped.items())
            warnings.warn(
                f"{len(dropped)} hydrological year(s) discarded: fewer than "
                f"{min_days} valid days, or no complete {d}-day window. "
                f"Year (valid days): {listed}."
            )

        extremes.index.name = "year"
        extremes.name = f"{kind}_{d}d"
        extremes.attrs["dropped_years"] = {int(y): int(n) for y, n in dropped.items()}
        extremes.attrs["min_days_per_year"] = min_days
        extremes.attrs["start"] = self._check_start(
            self.start_month if start_month is None else start_month,
            self.start_day if start_day is None else start_day,
        )
        extremes.attrs["align"] = align
        return extremes

    def annual_minima(self, duration: int = 7, **kwargs) -> pd.Series:
        """Shortcut for ``annual_extremes('min', duration)``."""
        return self.annual_extremes("min", duration, **kwargs)

    def annual_maxima(self, duration: int = 1, **kwargs) -> pd.Series:
        """Shortcut for ``annual_extremes('max', duration)``."""
        return self.annual_extremes("max", duration, **kwargs)

    # ----------------------------------------------------------------------
    # Frequency analysis

    def min_flow(
        self,
        duration: int = 7,
        return_period: float = 10,
        dist: str = "weibull",
        method: str = "lmoments",
        start_month: Optional[int] = None,
        start_day: Optional[int] = None,
        align: str = "center",
        n_boot: int = 500,
        ci_level: float = 0.90,
        seed=None,
        min_days_per_year: Optional[int] = None,
    ) -> FlowResult:
        """
        Low-flow quantile Qd,T (e.g. Q7,10).

        dist : {'weibull', 'gumbel_min'}, default 'weibull'
            ('weibull' is the 3-parameter Weibull for minima.)
        n_boot : int, default 500
            Parametric-bootstrap replicates used for the confidence interval
            and for the goodness-of-fit p-value. Use 0 to skip.
        min_days_per_year : int, optional
            Minimum number of observed days for a year to be used (1 to 366).
            Overrides the value given to the constructor.
        See ``annual_extremes`` for the other parameters.
        """
        return self._frequency("min", duration, return_period, dist, method,
                               start_month, start_day, align, n_boot, ci_level, seed,
                               min_days_per_year)

    def max_flow(
        self,
        duration: int = 1,
        return_period: float = 100,
        dist: str = "gumbel_max",
        method: str = "lmoments",
        start_month: Optional[int] = None,
        start_day: Optional[int] = None,
        align: str = "center",
        n_boot: int = 500,
        ci_level: float = 0.90,
        seed=None,
        min_days_per_year: Optional[int] = None,
    ) -> FlowResult:
        """
        High-flow quantile (annual maxima of the D-day mean flow).

        dist : {'gumbel_max', 'gev'}, default 'gumbel_max'
            'gev' has one more parameter (shape); with short records
            (< 30 years) its shape is poorly determined.

        min_days_per_year : int, optional
            Minimum number of observed days for a year to be used (1 to 366).
            Overrides the value given to the constructor.

        Note: with daily means this is the maximum *daily* flow, which is lower
        than the instantaneous peak.
        """
        return self._frequency("max", duration, return_period, dist, method,
                               start_month, start_day, align, n_boot, ci_level, seed,
                               min_days_per_year)

    def _frequency(self, kind, duration, return_period, dist, method,
                   start_month, start_day, align, n_boot, ci_level, seed,
                   min_days_per_year=None) -> FlowResult:
        check_positive_int(duration, "duration")
        check_positive(return_period, "return_period")
        if return_period <= 1:
            raise ValueError("return_period must be greater than 1 year.")
        if not (0 < ci_level < 1):
            raise ValueError("ci_level must be between 0 and 1.")
        if int(n_boot) < 0:
            raise ValueError("n_boot must be >= 0.")

        method = str(method).lower()
        if method not in METHODS:
            raise ValueError(f"method='{method}' is not valid. Choose one of {list(METHODS)}.")

        dist = str(dist).lower()
        fam = FAMILIES.get(dist)
        valid = sorted(k for k, v in FAMILIES.items() if kind in v.kinds)
        if fam is None or kind not in fam.kinds:
            raise ValueError(f"dist='{dist}' is not valid for {kind} flows. "
                             f"Choose one of {valid}.")

        extremes = self.annual_extremes(kind, duration, start_month, start_day,
                                        align, min_days_per_year)
        x = extremes.to_numpy()
        n = len(x)
        if n < 5:
            raise ValueError(
                f"Only {n} valid hydrological years found. "
                "At least 5 are recommended for a stable fit; "
                "at least 4 are required for L-moments."
            )

        l1, l2, t3, t4 = _lmoments(x)
        params = _fit(x, dist, method)
        spec = fam

        # Non-exceedance probability of the requested quantile
        F = 1.0 / return_period if kind == "min" else 1.0 - 1.0 / return_period
        value = float(spec.ppf(params, F))
        if value < 0:
            warnings.warn(
                f"Estimated {kind} flow is negative ({value:.3f}). The fitted "
                "distribution is not bounded at zero; consider another dist."
            )

        # Goodness of fit. kstest's p-value assumes parameters known in advance;
        # here they were estimated from the same data, so it is optimistic.
        ks_stat, ks_p_asym = kstest(x, lambda v: spec.cdf(params, v))

        ci, ks_p_boot, n_ok = None, float("nan"), 0
        if n_boot > 0:
            ci, ks_p_boot, n_ok = self._bootstrap(
                dist, method, params, n, F, ks_stat, int(n_boot), ci_level, seed)

        use_boot = np.isfinite(ks_p_boot)
        diagnostics = {
            "n_years": n,
            "min_days_per_year": extremes.attrs["min_days_per_year"],
            "hydro_year_start": "%02d-%02d" % extremes.attrs["start"],
            "align": extremes.attrs["align"],
            "dropped_years": dict(extremes.attrs["dropped_years"]),
            "l1": l1, "l2": l2, "t3": t3, "t4": t4,
            "ks_stat": float(ks_stat),
            "ks_pvalue": float(ks_p_boot if use_boot else ks_p_asym),
            "ks_pvalue_method": "bootstrap" if use_boot else "asymptotic (optimistic)",
            "ks_pvalue_asymptotic": float(ks_p_asym),
            "n_boot_ok": n_ok,
        }

        return FlowResult(
            value=value, kind=kind, duration=int(duration),
            return_period=float(return_period), dist=dist, method=method,
            annual_extremes=extremes, params=params, diagnostics=diagnostics,
            ci=ci, ci_level=ci_level if ci is not None else None,
            station=self.station,
        )

    @staticmethod
    def _bootstrap(dist, method, params, n, F, ks_obs, n_boot, ci_level, seed):
        # Parametric bootstrap: simulate samples from the fitted distribution,
        # refit each one (same dist and method) and collect (i) the quantile,
        # for the confidence interval, and (ii) the KS distance to its own fit,
        # for a valid p-value.
        fam = FAMILIES[dist]
        rng = np.random.default_rng(seed)
        quantiles, ks_boot = [], []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(n_boot):
                xb = fam.ppf(params, rng.random(n))
                try:
                    pb = _fit(xb, dist, method)
                    q = float(fam.ppf(pb, F))
                    ks = _ks_stat(xb, lambda v: fam.cdf(pb, v))
                except (ValueError, FloatingPointError, RuntimeError):
                    continue
                if np.isfinite(q) and np.isfinite(ks):
                    quantiles.append(q)
                    ks_boot.append(ks)

        n_ok = len(quantiles)
        if n_ok < 0.5 * n_boot:
            warnings.warn(
                f"Bootstrap: only {n_ok} of {n_boot} replicates could be fitted; "
                "confidence interval and bootstrap p-value omitted."
            )
            return None, float("nan"), n_ok

        a = (1 - ci_level) / 2
        lo, hi = np.quantile(quantiles, [a, 1 - a])
        p_boot = (1 + np.sum(np.asarray(ks_boot) >= ks_obs)) / (1 + n_ok)
        return (float(lo), float(hi)), float(p_boot), n_ok

    # ----------------------------------------------------------------------
    # Flow duration (permanence)

    def _year_table(self, start_month, start_day, min_days_per_year, months):
        """Valid daily values with their hydrological year, keeping only the
        years with at least `min_days_per_year` observed days (None: all)."""
        labels = pd.Series(self._hydro_year_labels(start_month, start_day),
                           index=self.series.index)
        observed = self.series.notna()
        valid_days = observed.groupby(labels).sum().astype(int)
        if min_days_per_year is None:
            keep = valid_days.index[valid_days > 0]
        else:
            min_days = self._check_min_days(min_days_per_year)
            keep = valid_days.index[valid_days >= min_days]
        dropped = valid_days.drop(keep) if min_days_per_year is not None else valid_days.iloc[:0]
        df = pd.DataFrame({"q": self.series, "year": labels})[observed]
        df = df[df["year"].isin(keep)]
        if months is not None:
            months = [check_positive_int(m, "months") for m in months]
            if any(m > 12 for m in months):
                raise ValueError("months must be between 1 and 12.")
            df = df[df.index.month.isin(months)]
        if df.empty:
            raise ValueError("No valid data for the requested period.")
        if not dropped.empty and min_days_per_year is not None:
            listed = ", ".join(f"{y} ({n} d)" for y, n in dropped.items())
            warnings.warn(
                f"{len(dropped)} hydrological year(s) discarded: fewer than "
                f"{min_days_per_year} valid days. Year (valid days): {listed}."
            )
        return df, {int(y): int(n) for y, n in dropped.items()}

    @staticmethod
    def _quantiles(values, probs, interp):
        # Qp is the (1 - p/100) quantile of the daily flows
        try:
            return np.quantile(values, 1 - probs / 100.0, method=interp)
        except TypeError:                      # numpy < 1.22
            return np.quantile(values, 1 - probs / 100.0, interpolation=interp)

    def flow_duration(
        self,
        probs: Union[float, Sequence[float]] = (50, 70, 90, 95, 99),
        mode: str = "period",
        interp: str = "linear",
        stat: str = "median",
        min_days_per_year: Optional[int] = None,
        start_month: Optional[int] = None,
        start_day: Optional[int] = None,
        months: Optional[Sequence[int]] = None,
    ) -> "DurationResult":
        """
        Flow-duration quantiles Qp (flow equalled or exceeded p% of the time).

        Parameters
        ----------
        probs : float or sequence of float in (0, 100]
            Exceedance percentages, e.g. 95 -> Q95.
        mode : {'period', 'annual'} (or 'periodo', 'anual'), default 'period'
            'period': one duration curve from all daily flows of the record.
            'annual': one curve per hydrological year; the result is the
            ``stat`` (median or mean) of the annual values, and the annual
            values are kept in ``result.by_year``.
        interp : str, default 'linear'
            Quantile estimator, passed to ``numpy.quantile(method=...)``:
            'linear' (Hyndman-Fan type 7), 'weibull' (m/(n+1), type 6),
            'hazen' (type 5), 'lower', 'higher', 'nearest', ...
        stat : {'median', 'mean'}, default 'median'
            Aggregation of the annual values (mode='annual' only).
        min_days_per_year : int, optional
            Years with fewer observed days are discarded. In mode 'period'
            the default (None) uses every observed day; in mode 'annual' the
            default is the value given to the constructor.
        start_month, start_day : int, optional
            Hydrological year (used to group years). Default: the instance's.
        months : sequence of int, optional
            Restrict to some calendar months (seasonal duration curve).
        """
        probs = np.atleast_1d(np.asarray(probs, dtype=float))
        if probs.size == 0 or np.any(probs <= 0) or np.any(probs > 100):
            raise ValueError("probs must be in the interval (0, 100].")
        mode = _MODES.get(str(mode).lower())
        if mode is None:
            raise ValueError("mode must be 'period' or 'annual'.")
        if stat not in ("median", "mean"):
            raise ValueError("stat must be 'median' or 'mean'.")
        if mode == "annual" and min_days_per_year is None:
            min_days_per_year = self.min_days_per_year

        df, dropped = self._year_table(start_month, start_day, min_days_per_year, months)
        labels = [f"Q{p:g}" for p in probs]

        by_year = None
        if mode == "period":
            q = self._quantiles(df["q"].to_numpy(), probs, interp)
        else:
            rows = {y: self._quantiles(g.to_numpy(), probs, interp)
                    for y, g in df.groupby("year")["q"]}
            by_year = pd.DataFrame.from_dict(rows, orient="index", columns=labels)
            by_year.index.name = "year"
            q = (by_year.median() if stat == "median" else by_year.mean()).to_numpy()

        values = pd.Series(np.asarray(q, dtype=float), index=labels, name="permanence")
        m0, d0 = self._check_start(
            self.start_month if start_month is None else start_month,
            self.start_day if start_day is None else start_day,
        )
        return DurationResult(
            values=values, probs=probs, mode=mode, interp=interp,
            stat=stat if mode == "annual" else None,
            n_days=len(df), n_years=int(df["year"].nunique()),
            period=(df.index.min(), df.index.max()),
            hydro_year_start=f"{m0:02d}-{d0:02d}",
            min_days_per_year=min_days_per_year,
            months=None if months is None else tuple(int(m) for m in months),
            dropped_years=dropped, by_year=by_year, station=self.station,
        )

    def qx(self, x: float, **kwargs) -> float:
        """
        Qx%: flow equalled or exceeded x% of the time (e.g. ``qx(95)``).

        Accepts the same keyword arguments as ``flow_duration``.
        """
        return float(self.flow_duration([x], **kwargs).values.iloc[0])

    def permanence(
        self,
        probs: Sequence[float] = (50, 70, 90, 95, 99),
        months: Optional[Sequence[int]] = None,
        **kwargs,
    ) -> pd.Series:
        """
        Qp: flow equalled or exceeded p% of the time (Q90, Q95, ...).

        Shortcut for ``flow_duration(...).values``; see ``flow_duration`` for
        ``mode``, ``interp``, ``stat`` and the year-completeness criterion.
        """
        return self.flow_duration(probs, months=months, **kwargs).values

    def permanence_curve(self, months: Optional[Sequence[int]] = None) -> pd.DataFrame:
        """
        Flow-duration curve: exceedance probability (%) vs flow.

        Uses the Weibull plotting position m/(n+1).
        """
        s = self._valid_values(months)
        q = np.sort(s.to_numpy())[::-1]
        prob = np.arange(1, len(q) + 1) / (len(q) + 1) * 100
        return pd.DataFrame({"exceedance": prob, "flow": q})

    # ----------------------------------------------------------------------
    # Long-term mean flow

    def mean_flow(
        self,
        how: str = "annual",
        min_days_per_year: Optional[int] = None,
        start_month: Optional[int] = None,
        start_day: Optional[int] = None,
    ) -> "MeanFlowResult":
        """
        Qmld: long-term mean flow.

        Parameters
        ----------
        how : {'annual', 'daily'}, default 'annual'
            'annual': mean of the annual mean flows of the accepted
            hydrological years (each year weighs the same, so gaps
            concentrated in one season do not bias the result).
            'daily': mean of all observed daily flows of the accepted years.
        min_days_per_year : int, optional
            Years with fewer observed days are discarded. Default: the value
            given to the constructor.
        start_month, start_day : int, optional
            Hydrological year. Default: the instance's.
        """
        if how not in ("annual", "daily"):
            raise ValueError("how must be 'annual' or 'daily'.")
        if min_days_per_year is None:
            min_days_per_year = self.min_days_per_year
        df, dropped = self._year_table(start_month, start_day, min_days_per_year, None)
        by_year = df.groupby("year")["q"].mean()
        by_year.name = "mean_flow"
        value = float(by_year.mean() if how == "annual" else df["q"].mean())
        m0, d0 = self._check_start(
            self.start_month if start_month is None else start_month,
            self.start_day if start_day is None else start_day,
        )
        return MeanFlowResult(
            value=value, how=how, n_days=len(df), n_years=len(by_year),
            period=(df.index.min(), df.index.max()),
            hydro_year_start=f"{m0:02d}-{d0:02d}",
            min_days_per_year=int(min_days_per_year),
            dropped_years=dropped, by_year=by_year, station=self.station,
        )


_MODES = {"period": "period", "periodo": "period", "período": "period",
          "annual": "annual", "anual": "annual"}


# Backward-compatible names (previous API)
LowFlow = Flow
LowFlowResult = FlowResult
