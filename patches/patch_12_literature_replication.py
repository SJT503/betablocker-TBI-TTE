#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
patch_12_literature_replication.py  --  corrected estimators for
`scripts/12_literature_replication_v31.py` (and the identical code in
`12b_zhang_rules_experiment.py`).

TWO ESTIMATOR BUGS ARE FIXED
----------------------------
(C1) `cox_python()` claims to be a "piecewise-exponential Poisson = discrete-time
     Cox" but is fitted with a BINOMIAL family:

         sm.GLM(y, x, family=sm.families.Binomial(), offset=np.log(risktime))

     A log-person-time offset is only interpretable under a LOG link.  Binomial()
     defaults to the LOGIT link, so log(risktime) is added on the logit scale and
     exp(beta) is not a hazard ratio.  The same construction is used for the
     multivariable and PSM-matched models (`mv`, `mv2`), so every "Cox" number in
     step1a / step1b / step2 shares this defect.

(C2) The IPTW block does not fit a weighted regression at all:

         y  = rows_w['ev'] / rows_w['weight']        # outcome divided by weight
         xw = tx * weight                            # exposure multiplied by weight
         sm.GLM(y, xw, family=Poisson(), offset=log(risktime))

     Dividing the event indicator by the weight and multiplying the exposure
     indicator by the weight turns a binary regressor into a continuous one
     (values 0 or 1/ps).  exp(beta) is then a per-unit-of-1/ps effect, not a
     hazard ratio, and the model-based SE ignores the weights entirely.  This is
     why the reported IPW SEs (0.048 MIMIC-IV / 0.061 eICU, back-calculated from
     the published CIs) are 2.0x and 2.7x SMALLER than the information-theoretic
     floor 1/sqrt(D*p*(1-p)) for the same number of events - a mathematically
     impossible value for any correctly specified weighted analysis.

USAGE
-----
    from patch_12_literature_replication import cox_pe_poisson, iptw_cox
    crude = cox_pe_poisson(rows)                       # replaces cox_python(rows)
    ipw   = iptw_cox(d_time, d_event, treat, w_ipw)    # replaces the IPW block

Both return the same dict shape as the original (log_hr, se, hr, ci, p) so the
JSON schema does not change.

Run `python patch_12_literature_replication.py --selftest` to reproduce the
estimator validation described in the review report.  The self-test uses
SIMULATED data with a KNOWN true hazard ratio for the sole purpose of validating
code; none of its numbers are study results and none may enter the manuscript.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

Z = 1.959963984540054


def _pack(b, se):
    b, se = float(b), float(se)
    return dict(log_hr=b, se=se, hr=math.exp(b),
                ci=[math.exp(b - Z * se), math.exp(b + Z * se)],
                p=float(2 * norm.sf(abs(b / se))))


# --------------------------------------------------------------------------- #
# (C1) piecewise-exponential Poisson, the model the original claimed to fit
# --------------------------------------------------------------------------- #
def cox_pe_poisson(rows: pd.DataFrame, covariates=None, cluster=None):
    """Poisson regression with a log person-time offset = piecewise-exponential
    proportional-hazards model.

    rows must contain 'ev' (0/1 event), 'risktime' (>0 person-time), 'tx' (0/1).
    covariates : optional DataFrame aligned to rows, added as adjustment terms.
    cluster    : optional array of patient ids; when supplied a cluster-robust
                 (sandwich) SE is returned instead of the model-based SE, which
                 is required whenever a patient contributes more than one row.
    """
    y = rows["ev"].astype(float).to_numpy()
    des = pd.DataFrame({"tx": rows["tx"].astype(float).to_numpy()})
    if covariates is not None:
        cov = covariates.reset_index(drop=True).astype(float)
        cov = cov.loc[:, cov.nunique() > 1]
        des = pd.concat([des, cov], axis=1)
    X = sm.add_constant(des, has_constant="add")
    off = np.log(rows["risktime"].astype(float).to_numpy())
    m = sm.GLM(y, X, family=sm.families.Poisson(), offset=off)
    if cluster is not None:
        fit = m.fit(maxiter=300, disp=0, cov_type="cluster",
                    cov_kwds={"groups": np.asarray(cluster)})
    else:
        fit = m.fit(maxiter=300, disp=0)
    return _pack(fit.params["tx"], fit.bse["tx"])


# --------------------------------------------------------------------------- #
# (C2) IPTW-weighted Cox with robust variance - the estimator Zhang-type papers
#      actually report
# --------------------------------------------------------------------------- #
def iptw_cox(time, event, treat, weights, cluster=None, n_boot: int = 0,
             seed: int = 20260824):
    """Inverse-probability-of-treatment-weighted Cox model.

    Uses lifelines with robust=True (Lin-Wei sandwich), which is the standard
    variance for a weighted Cox model.  If lifelines is unavailable it falls back
    to a weighted piecewise-exponential Poisson fit with a cluster-robust
    sandwich, which targets the same parameter.

    n_boot > 0 additionally returns a patient-level nonparametric bootstrap CI;
    with non-integer IPT weights the bootstrap is the most defensible variance
    and is what we recommend reporting.
    """
    df = pd.DataFrame({"t": np.asarray(time, float),
                       "e": np.asarray(event, float),
                       "tx": np.asarray(treat, float),
                       "w": np.asarray(weights, float)})
    df = df[np.isfinite(df).all(axis=1) & (df["t"] > 0)].reset_index(drop=True)
    cluster = np.arange(len(df)) if cluster is None else np.asarray(cluster)[: len(df)]

    out = None
    try:
        from lifelines import CoxPHFitter
        cph = CoxPHFitter()
        cph.fit(df[["t", "e", "tx", "w"]], duration_col="t", event_col="e",
                weights_col="w", robust=True)
        out = _pack(cph.params_["tx"], cph.standard_errors_["tx"])
        out["engine"] = "lifelines CoxPHFitter(weights_col, robust=True)"
    except Exception as exc:                                   # pragma: no cover
        rows = pd.DataFrame({"ev": df["e"], "risktime": df["t"], "tx": df["tx"]})
        X = sm.add_constant(rows[["tx"]], has_constant="add")
        fit = sm.GLM(rows["ev"], X, family=sm.families.Poisson(),
                     offset=np.log(rows["risktime"]), freq_weights=df["w"]).fit(
            maxiter=300, disp=0, cov_type="cluster",
            cov_kwds={"groups": cluster})
        out = _pack(fit.params["tx"], fit.bse["tx"])
        out["engine"] = f"weighted Poisson fallback ({type(exc).__name__})"

    if n_boot > 0:
        rng = np.random.default_rng(seed)
        ids = np.unique(cluster)
        bs = []
        for _ in range(n_boot):
            pick = rng.choice(ids, size=len(ids), replace=True)
            idx = np.concatenate([np.flatnonzero(cluster == p) for p in pick])
            s = df.iloc[idx]
            try:
                from lifelines import CoxPHFitter
                c = CoxPHFitter()
                c.fit(s[["t", "e", "tx", "w"]], duration_col="t", event_col="e",
                      weights_col="w")
                bs.append(float(c.params_["tx"]))
            except Exception:
                continue
        if len(bs) >= max(50, n_boot // 2):
            bs = np.asarray(bs)
            out["bootstrap"] = dict(
                n_ok=int(len(bs)), se=float(bs.std(ddof=1)),
                ci=[float(math.exp(np.percentile(bs, 2.5))),
                    float(math.exp(np.percentile(bs, 97.5)))])
    return out


def information_floor_se(n_events, p_treated):
    """Smallest SE(log HR) attainable with n_events events and treated fraction p.

    Any reported SE below this floor indicates a mis-specified variance, not a
    precise study.  Floor = 1 / sqrt(D * p * (1 - p)).
    """
    return float(1.0 / math.sqrt(float(n_events) * float(p_treated) * (1 - float(p_treated))))


# --------------------------------------------------------------------------- #
# verbatim reproductions of the shipped code, kept only for the self-test
# --------------------------------------------------------------------------- #
def _cox_python_ORIGINAL(rows):
    y = rows["ev"].astype(float)
    x = sm.add_constant(rows[["tx"]].astype(float), has_constant="add")
    fit = sm.GLM(y, x, family=sm.families.Binomial(),
                 offset=np.log(rows["risktime"])).fit(maxiter=200, disp=0)
    return _pack(fit.params["tx"], fit.bse["tx"])


def _ipw_ORIGINAL(rows_w):
    y = rows_w["ev"].astype(float) / rows_w["weight"]
    expo = np.log(rows_w["risktime"])
    xw = sm.add_constant(rows_w[["tx"]].astype(float) * rows_w["weight"].to_numpy()[:, None],
                         has_constant="add")
    fit = sm.GLM(y, xw, family=sm.families.Poisson(), offset=expo).fit(maxiter=200, disp=0)
    return _pack(fit.params["tx"], fit.bse["tx"])


# --------------------------------------------------------------------------- #
# estimator validation (SIMULATED data, known truth, code validation only)
# --------------------------------------------------------------------------- #
def selftest(n=4000, true_hr=0.70, seed=20260826):
    rng = np.random.default_rng(seed)
    zc = rng.normal(size=n)                                   # confounder
    ps = 1.0 / (1.0 + np.exp(-(-0.7 + 1.0 * zc)))             # treatment model
    tx = rng.binomial(1, ps).astype(float)
    base = 0.02
    lam = base * np.exp(math.log(true_hr) * tx + 0.8 * zc)    # true hazard
    tev = rng.exponential(1.0 / lam)
    tcen = np.full(n, 28.0)
    t = np.minimum(tev, tcen)
    ev = (tev <= tcen).astype(float)
    rows = pd.DataFrame({"pid": np.arange(n), "tx": tx, "risktime": t, "ev": ev,
                         "weight": 1.0})

    w = np.where(tx == 1, 1 / ps, 1 / (1 - ps))
    rows_w = rows.copy()
    rows_w["weight"] = w

    from lifelines import CoxPHFitter
    ref = CoxPHFitter().fit(pd.DataFrame({"t": t, "e": ev, "tx": tx}),
                            duration_col="t", event_col="e")
    ref_hr = float(math.exp(ref.params_["tx"]))

    res = {
        "n": n, "events": int(ev.sum()), "treated_fraction": float(tx.mean()),
        "true_marginal_hr_unadjusted_is_confounded": True,
        "reference_unweighted_cox_lifelines_hr": ref_hr,
        "cox_ORIGINAL_binomial_offset": _cox_python_ORIGINAL(rows),
        "cox_FIXED_poisson_offset": cox_pe_poisson(rows),
        "true_conditional_hr": true_hr,
        "ipw_ORIGINAL_y_over_w": _ipw_ORIGINAL(rows_w),
        "ipw_FIXED_weighted_cox_robust": iptw_cox(t, ev, tx, w),
        "information_floor_se": information_floor_se(ev.sum(), tx.mean()),
    }
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        import json
        r = selftest()
        print(json.dumps(r, indent=2, default=float))
    else:
        print(__doc__)
