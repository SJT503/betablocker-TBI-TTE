#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
patch_13_calibration.py  --  drop-in replacements for the statistical core of
`scripts/13_calibration_v31.py`.

WHAT IS WRONG IN THE ORIGINAL AND WHAT THIS FILE FIXES
------------------------------------------------------
(E)  Calibrated CI ignores the variance of the principal estimate.
     original :  ci = exp(logHR - mu +/- 1.96 * tau)
     correct  :  ci = exp(logHR - mu +/- 1.96 * sqrt(SE_A^2 + tau^2 + SE_mu^2))
     SE_A  = bootstrap SE of the principal log HR
     SE_mu = SE of the empirical-null mean = 1/sqrt(sum 1/(tau^2+s_i^2))
             (= tau/sqrt(k) when per-control SEs are unavailable)

(F)  E-value for the confidence limit.  VanderWeele & Ding (Ann Intern Med 2017)
     define the E-value for the CI as the value for the limit CLOSEST TO THE NULL,
     and it is 1 whenever the interval CONTAINS the null.  The original code
     computes E for the closest limit but never applies the "contains null" rule,
     so an interval such as 0.66-1.10 is reported with E = 1.43 instead of 1.

(J)  Schuemie null fit ignores the sampling SE of each negative control
     (`schuemie(loghrs, None)`).  tau then absorbs within-control sampling noise
     and is biased upward.  `schuemie_null()` below accepts per-control SEs and
     reduces exactly to the original likelihood when ses is None.

(O)  Dead code:  `bound = a['ci_high'] if a['ci_high'] < 2 else a['ci_high']`
     (identical branches) is removed.

The functions are pure (no I/O, no database); import them into
13_calibration_v31.py or call `python patch_13_calibration.py <results_json_dir>`
to recompute the corrected quantities from the shipped definitive JSON.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

Z = 1.959963984540054  # two-sided 95%


# --------------------------------------------------------------------------- #
# (J)  empirical null fit, optionally weighted by per-control sampling SE
# --------------------------------------------------------------------------- #
def schuemie_null(log_hrs, ses=None, min_controls: int = 5):
    """Random-effects MLE of the empirical null N(mu, tau^2) on log HRs.

    log_hrs : sequence of log hazard ratios of the negative controls
    ses     : sequence of their sampling SEs (same length) or None.
              With ses the marginal variance of control i is tau^2 + se_i^2,
              which is the estimator used by Schuemie et al.  With ses=None the
              likelihood collapses to the original unweighted version, so this
              function is a strict superset of the shipped `schuemie()`.

    Returns dict(mu, tau, se_mu, n_controls, converged, weighted).
    """
    x = np.asarray(log_hrs, float)
    keep = np.isfinite(x)
    if ses is None:
        s = np.zeros(x.shape)
    else:
        s = np.asarray(ses, float)
        keep &= np.isfinite(s) & (s >= 0)
    x, s = x[keep], s[keep]
    if len(x) < min_controls:
        return None

    def nll(p):
        mu, log_tau = p
        v = math.exp(log_tau) ** 2 + s ** 2
        return float(0.5 * np.sum(np.log(v) + (x - mu) ** 2 / v))

    best = None
    for x0 in ((-0.2, -1.5), (0.0, -1.0), (0.1, -0.7)):
        for meth in ("Nelder-Mead", "L-BFGS-B"):
            r = minimize(nll, x0, method=meth)
            if best is None or r.fun < best.fun:
                best = r
    mu, tau = float(best.x[0]), float(math.exp(best.x[1]))
    se_mu = float(1.0 / math.sqrt(np.sum(1.0 / (tau ** 2 + s ** 2))))
    return dict(mu=mu, tau=tau, se_mu=se_mu, n_controls=int(len(x)),
                converged=bool(best.success), weighted=ses is not None)


# --------------------------------------------------------------------------- #
# (E)  calibrated estimate with the full variance
# --------------------------------------------------------------------------- #
def calibrate(log_hr, se_log_hr, mu, tau, se_mu=None, k=None):
    """Empirical calibration of one estimate against the fitted null.

    se_mu may be supplied directly (preferred, from schuemie_null) or derived as
    tau/sqrt(k).  Setting se_log_hr=0 and se_mu=0 reproduces the original
    (anti-conservative) interval, which is useful for side-by-side reporting.
    """
    if se_mu is None:
        se_mu = 0.0 if not k else tau / math.sqrt(k)
    sd = math.sqrt(float(se_log_hr) ** 2 + float(tau) ** 2 + float(se_mu) ** 2)
    c = float(log_hr) - float(mu)
    return dict(
        calibrated_hr=math.exp(c),
        ci=[math.exp(c - Z * sd), math.exp(c + Z * sd)],
        sd_total=sd,
        components=dict(se_principal=float(se_log_hr), tau=float(tau), se_mu=float(se_mu)),
        empirical_null_center_hr=math.exp(float(mu)),
        systematic_bias_sd_hr=float(tau),
        p_calibrated=float(2 * norm.sf(abs(c) / sd)),
        note=("sd_total = sqrt(SE_principal^2 + tau^2 + SE_mu^2); still slightly "
              "anti-conservative because uncertainty in tau itself is not propagated"),
    )


def se_from_ci(lo, hi, z=Z):
    """Back out SE(log HR) from a symmetric-on-the-log-scale 95% interval."""
    return (math.log(float(hi)) - math.log(float(lo))) / (2 * z)


# --------------------------------------------------------------------------- #
# (F)  E-values, VanderWeele & Ding rules
# --------------------------------------------------------------------------- #
def evalue_point(rr):
    rr = float(rr)
    if rr < 1:
        rr = 1.0 / rr
    if rr <= 1:
        return 1.0
    return float(rr + math.sqrt(rr * (rr - 1.0)))


def evalue_ci(lo, hi):
    """E-value for the confidence limit closest to the null.

    Returns 1.0 when the interval contains the null (VanderWeele & Ding 2017):
    no unmeasured confounding is needed to explain away an interval that is
    already compatible with the null.  Also reports which limit was used.
    """
    lo, hi = float(lo), float(hi)
    if lo <= 1.0 <= hi:
        return dict(evalue=1.0, limit_used=None, contains_null=True)
    limit = hi if hi < 1.0 else lo          # the limit nearer the null
    return dict(evalue=evalue_point(limit), limit_used=limit, contains_null=False)


# --------------------------------------------------------------------------- #
# recomputation driver over the shipped definitive JSON
# --------------------------------------------------------------------------- #
def recompute(results_dir: Path):
    out = {}
    pairs = [("MIMIC-IV", "v31_outerboot_mimic4_d28_g48", "v31_step5_calibration_mimic4"),
             ("eICU", "v31_outerboot_eicu_hosp_g48", "v31_step5_calibration_eicu")]
    for db, boot_key, cal_key in pairs:
        boot = json.loads((results_dir / f"{boot_key}.json").read_text())
        cal = json.loads((results_dir / f"{cal_key}.json").read_text())
        a = boot["lines"]["A"]["hr"]
        se_a = se_from_ci(a["ci_low"], a["ci_high"])
        hrs = [v["hr"] for v in cal["nc_panel"].values() if "hr" in v]
        fit = schuemie_null(np.log(hrs), ses=None)          # per-control SEs not in JSON
        cc = calibrate(math.log(a["point"]), se_a, fit["mu"], fit["tau"], se_mu=fit["se_mu"])
        orig = calibrate(math.log(a["point"]), 0.0, fit["mu"], fit["tau"], se_mu=0.0)
        out[db] = dict(
            k=fit["n_controls"], mu=fit["mu"], tau=fit["tau"], se_mu=fit["se_mu"],
            se_principal=se_a,
            null_centre_hr=math.exp(fit["mu"]),
            null_centre_ci=[math.exp(fit["mu"] - Z * fit["se_mu"]),
                            math.exp(fit["mu"] + Z * fit["se_mu"])],
            null_95_span=[math.exp(fit["mu"] - Z * fit["tau"]),
                          math.exp(fit["mu"] + Z * fit["tau"])],
            calibrated_hr=cc["calibrated_hr"],
            calibrated_ci_ORIGINAL=orig["ci"],
            calibrated_ci_FULL_VARIANCE=cc["ci"],
            width_ratio=(math.log(cc["ci"][1]) - math.log(cc["ci"][0])) /
                        (math.log(orig["ci"][1]) - math.log(orig["ci"][0])),
            excludes_0p43=cc["ci"][0] > 0.43,
            evalue_point=evalue_point(a["point"]),
            evalue_ci=evalue_ci(a["ci_low"], a["ci_high"]),
            evalue_point_calibrated=evalue_point(cc["calibrated_hr"]),
            evalue_ci_calibrated=evalue_ci(*cc["ci"]),
            reported_evalue_ci=cal["evalues"]["closest_null_bound"],
            reported_calibrated_ci=cal["calibrated_principal"]["ci"],
        )
    return out


if __name__ == "__main__":
    rd = Path(sys.argv[1] if len(sys.argv) > 1 else "results_json")
    r = recompute(rd)
    print(json.dumps(r, indent=2))
