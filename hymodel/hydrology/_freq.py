# Frequency-analysis core: L-moments, distributions and fitting methods
# (L-moments, moments, maximum likelihood) used by the Flow module.
#
# Every distribution is described by a _Family: which extremes it applies to
# ('min', 'max' or both), how to fit it by each method, and its cdf / ppf.
# ppf(params, u) takes the NON-EXCEEDANCE probability u.

import warnings
from typing import Callable, Dict, NamedTuple, Tuple

import numpy as np
from scipy import stats
from scipy.optimize import brentq
from scipy.special import gamma as gamma_fn
from scipy.special import gammaln

EULER = 0.57721566490153286060651209  # Euler-Mascheroni constant
_LN2 = np.log(2.0)


# ----------------------------------------------------------------------
# L-moments

def _lmoments(x) -> Tuple[float, float, float, float]:
    """
    Return (l1, l2, t3, t4) of a sample (unbiased PWM estimators).

    l1, l2 : first and second L-moments (location, scale)
    t3, t4 : L-skewness, L-kurtosis (dimensionless ratios)
    """
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n < 4:
        raise ValueError("At least 4 data points are required for L-moments.")

    i = np.arange(1, n + 1)

    b0 = np.mean(x)
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    b3 = np.sum((i - 1) * (i - 2) * (i - 3) /
                ((n - 1) * (n - 2) * (n - 3)) * x) / n

    l1 = b0
    l2 = 2 * b1 - b0
    l3 = 6 * b2 - 6 * b1 + b0
    l4 = 20 * b3 - 30 * b2 + 12 * b1 - b0

    if l2 <= 0:
        raise ValueError("L-scale is zero: the sample is constant.")

    return float(l1), float(l2), float(l3 / l2), float(l4 / l2)


# ----------------------------------------------------------------------
# Distributions. Each one provides fit(l1, l2, t3) -> params dict,
# cdf(params, x) and ppf(params, u) (u = non-exceedance probability).

class _Dist(NamedTuple):
    kind: str          # 'min' or 'max'
    fit: Callable
    cdf: Callable
    ppf: Callable


def _clip01(u):
    return np.clip(u, 1e-12, 1 - 1e-12)


# 3-parameter Weibull for minima (location xi, scale alpha, shape beta)
def _fit_weibull_min(l1, l2, t3):
    # Theoretical L-skewness of the Weibull as a function of beta:
    #   t3 = 3 - 2 (1 - 3^(-1/b)) / (1 - 2^(-1/b))
    def t3_theoretical(beta):
        return 3 - 2 * (1 - 3 ** (-1 / beta)) / (1 - 2 ** (-1 / beta))

    try:
        beta = brentq(lambda b: t3_theoretical(b) - t3, 1e-2, 100.0)
    except ValueError as e:
        raise ValueError(
            f"Could not fit Weibull: L-skewness t3={t3:.4f} is outside "
            "the feasible range for a Weibull (minima)."
        ) from e

    g1 = gamma_fn(1 + 1 / beta)
    alpha = l2 / (g1 * (1 - 2 ** (-1 / beta)))   # l2 = alpha*g1*(1-2^(-1/beta))
    xi = l1 - alpha * g1                          # l1 = xi + alpha*g1
    return {"xi": xi, "alpha": alpha, "beta": beta}


def _cdf_weibull_min(p, x):
    z = np.clip((np.asarray(x, dtype=float) - p["xi"]) / p["alpha"], 0, None)
    return 1 - np.exp(-z ** p["beta"])


def _ppf_weibull_min(p, u):
    u = _clip01(np.asarray(u, dtype=float))
    return p["xi"] + p["alpha"] * (-np.log1p(-u)) ** (1 / p["beta"])


# Gumbel for minima
def _fit_gumbel_min(l1, l2, t3):
    alpha = l2 / _LN2
    return {"xi": l1 + alpha * EULER, "alpha": alpha}   # mean = xi - EULER*alpha


def _cdf_gumbel_min(p, x):
    z = np.clip((np.asarray(x, dtype=float) - p["xi"]) / p["alpha"], -50, 50)
    return 1 - np.exp(-np.exp(z))


def _ppf_gumbel_min(p, u):
    u = _clip01(np.asarray(u, dtype=float))
    return p["xi"] + p["alpha"] * np.log(-np.log1p(-u))


# Gumbel for maxima
def _fit_gumbel_max(l1, l2, t3):
    alpha = l2 / _LN2
    return {"xi": l1 - alpha * EULER, "alpha": alpha}   # mean = xi + EULER*alpha


def _cdf_gumbel_max(p, x):
    z = np.clip((np.asarray(x, dtype=float) - p["xi"]) / p["alpha"], -50, 50)
    return np.exp(-np.exp(-z))


def _ppf_gumbel_max(p, u):
    u = _clip01(np.asarray(u, dtype=float))
    return p["xi"] - p["alpha"] * np.log(-np.log(u))


# GEV for maxima (Hosking parametrization: k > 0 bounded, k < 0 heavy tail)
def _fit_gev(l1, l2, t3):
    c = 2.0 / (3.0 + t3) - _LN2 / np.log(3.0)
    k = 7.8590 * c + 2.9554 * c ** 2          # Hosking (1990) approximation
    if abs(k) < 1e-6:
        alpha = l2 / _LN2
        return {"xi": l1 - alpha * EULER, "alpha": alpha, "k": 0.0}
    if k <= -1:
        raise ValueError(
            f"Could not fit GEV: estimated shape k={k:.3f} <= -1 "
            "(distribution has no finite mean)."
        )
    alpha = l2 * k / ((1 - 2 ** (-k)) * gamma_fn(1 + k))
    xi = l1 - alpha * (1 - gamma_fn(1 + k)) / k
    return {"xi": float(xi), "alpha": float(alpha), "k": float(k)}


def _cdf_gev(p, x):
    x = np.asarray(x, dtype=float)
    xi, alpha, k = p["xi"], p["alpha"], p["k"]
    if k == 0.0:
        return _cdf_gumbel_max(p, x)
    arg = 1 - k * (x - xi) / alpha
    out = np.where(k > 0, 1.0, 0.0) * np.ones_like(x)   # outside the support
    ok = arg > 0
    y = -np.log(arg[ok]) / k
    out[ok] = np.exp(-np.exp(-y))
    return out


def _ppf_gev(p, u):
    u = _clip01(np.asarray(u, dtype=float))
    xi, alpha, k = p["xi"], p["alpha"], p["k"]
    if k == 0.0:
        return _ppf_gumbel_max(p, u)
    return xi + alpha / k * (1 - (-np.log(u)) ** k)


_DISTS: Dict[str, _Dist] = {
    "weibull":    _Dist("min", _fit_weibull_min, _cdf_weibull_min, _ppf_weibull_min),
    "gumbel_min": _Dist("min", _fit_gumbel_min, _cdf_gumbel_min, _ppf_gumbel_min),
    "gumbel_max": _Dist("max", _fit_gumbel_max, _cdf_gumbel_max, _ppf_gumbel_max),
    "gev":        _Dist("max", _fit_gev, _cdf_gev, _ppf_gev),
}


def _ks_stat(x, cdf) -> float:
    # Kolmogorov-Smirnov distance between the sample and a fitted CDF
    x = np.sort(x)
    n = len(x)
    F = cdf(x)
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - F), np.max(F - (i - 1) / n)))


# ----------------------------------------------------------------------
# Sample statistics shared by the method of moments

def _moments(x) -> Tuple[float, float, float]:
    """Mean, standard deviation (n-1) and bias-adjusted skewness (G1)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 4:
        raise ValueError("At least 4 data points are required for moments.")
    m = float(np.mean(x))
    s = float(np.std(x, ddof=1))
    if s <= 0:
        raise ValueError("Standard deviation is zero: the sample is constant.")
    g = float(stats.skew(x, bias=False))
    return m, s, g


def _positive(x, dist):
    x = np.asarray(x, dtype=float)
    if np.any(x <= 0):
        n0 = int(np.sum(x <= 0))
        raise ValueError(
            f"dist='{dist}' works on log(Q) and needs Q > 0, but the sample has "
            f"{n0} value(s) <= 0. Choose a distribution that is not log-based, "
            "or treat the zero flows explicitly before fitting."
        )
    return x


def _check_params(params, name):
    if not all(np.isfinite(v) for v in params.values()):
        raise ValueError(f"Could not fit {name}: non-finite parameters {params}.")
    return {k: float(v) for k, v in params.items()}


def _mle_check(nll, name):
    if not np.isfinite(nll):
        raise ValueError(
            f"Maximum likelihood for {name} did not converge to a valid solution "
            "(the likelihood is infinite at the estimate)."
        )


# ----------------------------------------------------------------------
# Weibull (3 parameters, minima): F = 1 - exp(-((x - xi)/alpha)^beta)

def _weibull_skew(beta):
    g1, g2, g3 = (gamma_fn(1 + i / beta) for i in (1, 2, 3))
    return (g3 - 3 * g1 * g2 + 2 * g1 ** 3) / (g2 - g1 ** 2) ** 1.5


def _weibull_mom(x):
    m, s, g = _moments(x)
    lo, hi = 0.15, 60.0
    if not (_weibull_skew(hi) < g < _weibull_skew(lo)):
        raise ValueError(
            f"Could not fit Weibull by moments: skewness g={g:.4f} is outside "
            "the feasible range for a 3-parameter Weibull."
        )
    beta = brentq(lambda b: _weibull_skew(b) - g, lo, hi)
    g1, g2 = gamma_fn(1 + 1 / beta), gamma_fn(1 + 2 / beta)
    alpha = s / np.sqrt(g2 - g1 ** 2)
    return {"xi": m - alpha * g1, "alpha": alpha, "beta": beta}


def _weibull_mle(x):
    x = np.asarray(x, dtype=float)
    try:
        p0 = _fit_weibull_min(*_lmoments(x)[:3])
    except ValueError:
        p0 = {"xi": x.min() - 0.1 * np.ptp(x), "alpha": np.std(x), "beta": 2.0}
    loc0 = min(p0["xi"], x.min() - 0.05 * np.ptp(x))
    c, loc, scale = stats.weibull_min.fit(x, p0["beta"], loc=loc0, scale=p0["alpha"])
    _mle_check(stats.weibull_min.nnlf((c, loc, scale), x), "Weibull")
    if c <= 1:
        warnings.warn(
            f"Weibull MLE shape beta={c:.3f} <= 1: the 3-parameter likelihood is "
            "unbounded near the sample minimum and the estimate is unreliable."
        )
    return {"xi": loc, "alpha": scale, "beta": c}


# ----------------------------------------------------------------------
# Gumbel (minima and maxima)

def _gumbel_min_mom(x):
    m, s, _ = _moments(x)
    alpha = s * np.sqrt(6) / np.pi
    return {"xi": m + EULER * alpha, "alpha": alpha}


def _gumbel_max_mom(x):
    m, s, _ = _moments(x)
    alpha = s * np.sqrt(6) / np.pi
    return {"xi": m - EULER * alpha, "alpha": alpha}


def _gumbel_min_mle(x):
    x = np.asarray(x, dtype=float)
    loc, scale = stats.gumbel_l.fit(x)
    return {"xi": loc, "alpha": scale}


def _gumbel_max_mle(x):
    x = np.asarray(x, dtype=float)
    loc, scale = stats.gumbel_r.fit(x)
    return {"xi": loc, "alpha": scale}


# ----------------------------------------------------------------------
# GEV (Hosking k; scipy's genextreme uses c = k)

_GEV_SKEW0 = 12 * np.sqrt(6) * 1.2020569031595942 / np.pi ** 3   # Gumbel skewness


def _gev_skew(k):
    if abs(k) < 1e-5:
        return _GEV_SKEW0
    g1, g2, g3 = (gamma_fn(1 + i * k) for i in (1, 2, 3))
    return np.sign(k) * (-g3 + 3 * g1 * g2 - 2 * g1 ** 3) / (g2 - g1 ** 2) ** 1.5


def _gev_mom(x):
    m, s, g = _moments(x)
    lo, hi = -1 / 3 + 1e-4, 20.0
    if not (_gev_skew(hi) < g < _gev_skew(lo)):
        raise ValueError(
            f"Could not fit GEV by moments: skewness g={g:.4f} is outside the "
            "range where the third moment exists (k > -1/3)."
        )
    if abs(g - _GEV_SKEW0) < 1e-6:
        alpha = s * np.sqrt(6) / np.pi
        return {"xi": m - EULER * alpha, "alpha": alpha, "k": 0.0}
    k = brentq(lambda v: _gev_skew(v) - g, lo, hi)
    g1, g2 = gamma_fn(1 + k), gamma_fn(1 + 2 * k)
    alpha = s * abs(k) / np.sqrt(g2 - g1 ** 2)
    return {"xi": m - alpha * (1 - g1) / k, "alpha": alpha, "k": k}


def _gev_mle(x):
    x = np.asarray(x, dtype=float)
    try:
        p0 = _fit_gev(*_lmoments(x)[:3])
    except ValueError:
        p0 = {"xi": np.mean(x), "alpha": np.std(x), "k": 0.0}
    c, loc, scale = stats.genextreme.fit(x, p0["k"], loc=p0["xi"], scale=p0["alpha"])
    _mle_check(stats.genextreme.nnlf((c, loc, scale), x), "GEV")
    return {"xi": loc, "alpha": scale, "k": c}


# GEV for minima: if X is a minimum, Y = -X follows a GEV for maxima.
# Stored parameters refer to X: Y ~ GEV(-xi, alpha, k).

def _gev_min_from(fit_max):
    def fit(x):
        p = fit_max(-np.asarray(x, dtype=float))
        return {"xi": -p["xi"], "alpha": p["alpha"], "k": p["k"]}
    return fit


def _gev_min_lmom(x):
    l1, l2, t3, _ = _lmoments(-np.asarray(x, dtype=float))
    p = _fit_gev(l1, l2, t3)
    return {"xi": -p["xi"], "alpha": p["alpha"], "k": p["k"]}


def _neg(p):
    return {"xi": -p["xi"], "alpha": p["alpha"], "k": p["k"]}


def _cdf_gev_min(p, x):
    return 1 - _cdf_gev(_neg(p), -np.asarray(x, dtype=float))


def _ppf_gev_min(p, u):
    u = _clip01(np.asarray(u, dtype=float))
    return -_ppf_gev(_neg(p), 1 - u)


# ----------------------------------------------------------------------
# Log-normal (2 parameters): ln(Q) ~ Normal(mu, sigma)

def _ln_lmom(x):
    l1, l2, _, _ = _lmoments(np.log(_positive(x, "lognormal")))
    return {"mu": l1, "sigma": l2 * np.sqrt(np.pi)}      # Normal: l2 = sigma/sqrt(pi)


def _ln_mom(x):
    # Moments of Q itself (not of its logarithm)
    m, s, _ = _moments(_positive(x, "lognormal"))
    sigma2 = np.log(1 + (s / m) ** 2)
    return {"mu": np.log(m) - sigma2 / 2, "sigma": np.sqrt(sigma2)}


def _ln_mle(x):
    y = np.log(_positive(x, "lognormal"))
    if len(y) < 4:
        raise ValueError("At least 4 data points are required.")
    return {"mu": np.mean(y), "sigma": np.std(y, ddof=0)}


def _cdf_ln(p, x):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    ok = x > 0
    out[ok] = stats.norm.cdf((np.log(x[ok]) - p["mu"]) / p["sigma"])
    return out


def _ppf_ln(p, u):
    u = _clip01(np.asarray(u, dtype=float))
    return np.exp(p["mu"] + p["sigma"] * stats.norm.ppf(u))


# ----------------------------------------------------------------------
# Log-Pearson III: ln(Q) ~ Pearson III(mean mu, std sigma, skewness g)

def _p3_from_lmoments(l1, l2, t3):
    # Hosking & Wallis (1997), rational approximation for alpha(t3)
    a3 = abs(t3)
    if a3 < 1e-6:
        return {"mu": l1, "sigma": l2 * np.sqrt(np.pi), "g": 0.0}
    if a3 >= 1:
        raise ValueError(f"Could not fit Pearson III: |t3|={a3:.4f} >= 1.")
    if a3 < 1 / 3:
        z = 3 * np.pi * a3 ** 2
        alpha = (1 + 0.2906 * z) / (z + 0.1882 * z ** 2 + 0.0442 * z ** 3)
    else:
        z = 1 - a3
        alpha = ((0.36067 * z - 0.59567 * z ** 2 + 0.25361 * z ** 3)
                 / (1 - 2.78861 * z + 2.56096 * z ** 2 - 0.77045 * z ** 3))
    g = 2 / np.sqrt(alpha) * np.sign(t3)
    sigma = l2 * np.sqrt(np.pi * alpha) * np.exp(gammaln(alpha) - gammaln(alpha + 0.5))
    return {"mu": l1, "sigma": sigma, "g": g}


def _lp3_lmom(x):
    l1, l2, t3, _ = _lmoments(np.log(_positive(x, "lp3")))
    return _p3_from_lmoments(l1, l2, t3)


def _lp3_mom(x):
    # Moments of ln(Q) (as in Bulletin 17B, without regional skew)
    m, s, g = _moments(np.log(_positive(x, "lp3")))
    return {"mu": m, "sigma": s, "g": g}


def _lp3_mle(x):
    y = np.log(_positive(x, "lp3"))
    p0 = _lp3_mom(x)
    g, loc, scale = stats.pearson3.fit(y, p0["g"], loc=p0["mu"], scale=p0["sigma"])
    _mle_check(stats.pearson3.nnlf((g, loc, scale), y), "log-Pearson III")
    return {"mu": loc, "sigma": scale, "g": g}


def _cdf_lp3(p, x):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    ok = x > 0
    out[ok] = stats.pearson3.cdf(np.log(x[ok]), p["g"], loc=p["mu"], scale=p["sigma"])
    return out


def _ppf_lp3(p, u):
    u = _clip01(np.asarray(u, dtype=float))
    return np.exp(stats.pearson3.ppf(u, p["g"], loc=p["mu"], scale=p["sigma"]))


# ----------------------------------------------------------------------
# Registry

METHODS = ("lmoments", "moments", "mle")


class _Family(NamedTuple):
    kinds: Tuple[str, ...]           # ('min',), ('max',) or ('min', 'max')
    fitters: Dict[str, Callable]     # method -> fit(x) -> params
    cdf: Callable
    ppf: Callable


def _lmom(fit_l):
    return lambda x: fit_l(*_lmoments(x)[:3])


FAMILIES: Dict[str, _Family] = {
    "weibull": _Family(("min",), {
        "lmoments": _lmom(_fit_weibull_min), "moments": _weibull_mom, "mle": _weibull_mle,
    }, _cdf_weibull_min, _ppf_weibull_min),
    "gumbel_min": _Family(("min",), {
        "lmoments": _lmom(_fit_gumbel_min), "moments": _gumbel_min_mom, "mle": _gumbel_min_mle,
    }, _cdf_gumbel_min, _ppf_gumbel_min),
    "gev_min": _Family(("min",), {
        "lmoments": _gev_min_lmom, "moments": _gev_min_from(_gev_mom),
        "mle": _gev_min_from(_gev_mle),
    }, _cdf_gev_min, _ppf_gev_min),
    "gumbel_max": _Family(("max",), {
        "lmoments": _lmom(_fit_gumbel_max), "moments": _gumbel_max_mom, "mle": _gumbel_max_mle,
    }, _cdf_gumbel_max, _ppf_gumbel_max),
    "gev": _Family(("max",), {
        "lmoments": _lmom(_fit_gev), "moments": _gev_mom, "mle": _gev_mle,
    }, _cdf_gev, _ppf_gev),
    "lognormal": _Family(("min", "max"), {
        "lmoments": _ln_lmom, "moments": _ln_mom, "mle": _ln_mle,
    }, _cdf_ln, _ppf_ln),
    "lp3": _Family(("min", "max"), {
        "lmoments": _lp3_lmom, "moments": _lp3_mom, "mle": _lp3_mle,
    }, _cdf_lp3, _ppf_lp3),
}


def fit(x, dist: str, method: str) -> dict:
    """Fit `dist` to sample `x` by `method`; returns a dict of floats."""
    fam = FAMILIES[dist]
    with np.errstate(all="ignore"):
        params = fam.fitters[method](np.asarray(x, dtype=float))
    return _check_params(params, dist)
