#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
patch_16_negctrl_se_bootstrap.py
================================================================================
Per-negative-control standard errors + a PROPER random-effects (Schuemie)
empirical-null fit for CCW48 v3.1 Step 5.

--------------------------------------------------------------------------------
WHY THIS PATCH EXISTS
--------------------------------------------------------------------------------
`scripts/13_calibration_v31.py` fits the empirical null with

        schuemie(loghrs, sds=None)

i.e. an unweighted normal MLE on the 16 (MIMIC-IV) / 15 (eICU) control log
hazard ratios.  Its docstring is explicit that this is deliberate ("point
estimate only -- the empirical null needs many controls at modest precision,
not per-control CIs").  The consequence, however, is that the fitted tau is the
OBSERVED dispersion of the control point estimates:

        tau_obs^2  ~=  tau_sys^2  +  mean(SE_i^2)

so tau_obs conflates SYSTEMATIC error (what calibration is supposed to measure)
with the SAMPLING noise of each control (which is not systematic error at all).
The correct hierarchical model, and the one Schuemie et al. actually specify, is

        log HR_i  ~  N(theta_i, SE_i^2)          (sampling)
        theta_i   ~  N(mu, tau_sys^2)            (systematic error)
   =>   log HR_i  ~  N(mu, tau_sys^2 + SE_i^2)   (marginal, what we maximise)

Because tau_sys <= tau_obs by construction, the calibrated confidence interval
can only NARROW when this is done properly.  Frozen v3.1 numbers, for scale:

    MIMIC-IV : SE_principal 0.129267, tau_obs 0.271694, SE_mu 0.067923
               calibrated CI  0.569 - 1.906     (excludes 0.43)
    eICU     : SE_principal 0.325275, tau_obs 0.162578, SE_mu 0.041977
               calibrated CI  0.415 - 1.743     (does NOT exclude 0.43)

The eICU interval misses 0.43 by very little.  Its half-width is
z*sqrt(0.325275^2 + 0.162578^2 + 0.041977^2) = z*0.366.  If the control SEs turn
out to average 0.20-0.25 then tau_sys is pushed towards the 0 boundary, the
half-width falls to roughly z*0.332, and the lower bound rises from 0.415 to
about 0.44 -- i.e. eICU could START excluding 0.43.  That is precisely the sort
of result that must NOT be selected after the fact, which is why the reporting
rules below are pre-committed IN THIS FILE, before the script is ever run on
patient-level data.

--------------------------------------------------------------------------------
PRE-COMMITTED INTERPRETATION RULES  (fixed 2026-08-27, before any real run)
--------------------------------------------------------------------------------
R1  PRIMACY.  The random-effects (tau_sys) calibration replaces the unweighted
    (tau_obs) calibration as the PRIMARY reported calibration if and only if the
    cluster bootstrap converged in >= 90% of replicates for >= 90% of controls in
    that database.  Otherwise tau_obs stays primary and tau_sys is a sensitivity.
    The script sets `primary` on this rule alone; it never looks at the answer.

R2  BOUNDARY.  If the tau_sys MLE sits on the zero boundary (< TAU_BOUNDARY_TOL)
    the script reports tau_sys = 0 AND the profile-likelihood 95% upper bound,
    and the PRIMARY calibrated interval uses the UPPER BOUND, not 0.  Rationale
    committed in advance: with k <= 16 controls a boundary estimate is not
    evidence that systematic error is absent, and plugging in 0 would be
    anticonservative exactly where the conclusion is most fragile.

R3  BOTH SPECIFICATIONS ARE ALWAYS REPORTED.  Whatever happens to the eICU
    interval relative to 0.43, the manuscript reports the tau_obs and tau_sys
    intervals side by side in the same table and the same abstract sentence:
      * if eICU now excludes 0.43 -> abstract reads "excluded in both databases
        under the random-effects null and in MIMIC-IV only under the unweighted
        null", and Limitations gains an explicit sentence that this conclusion
        is specification-dependent;
      * if eICU still includes 0.43 -> the current abstract sentence stands and
        the random-effects fit is reported in the supplement.
    Under no circumstance is only the more favourable specification reported.

R4  DIRECTION CHECK.  tau_sys <= tau_obs must hold to numerical tolerance.  A
    violation is a FAILED FIT, not a finding; the script raises and reports it.

R5  MODEL SEs ARE DIAGNOSTIC ONLY.  `se_model` (the Poisson GLM standard error
    of the arm coefficient) is returned free of charge but is NEVER used in the
    null fit: the person-period rows of one patient are not independent, so
    se_model is anticonservative.  It is reported only as the ratio
    se_boot / se_model, which quantifies how badly the independence assumption
    fails for this design.

R6  THE PANEL IS FROZEN.  No control is added, dropped or re-specified on the
    basis of its estimated SE.  The panel is exactly the 16 / 15 controls that
    the frozen Step 5 run produced.  Panel-composition robustness is a separate
    analysis (06_negctrl_panel_sensitivity.py) and is not revisited here.

R7  DRY-RUN OUTPUT IS NOT DATA.  `--dryrun` uses synthetic numbers to exercise
    code paths.  Every dry-run artefact is stamped DRYRUN_DO_NOT_CITE and every
    printed line is prefixed [DRYRUN].  No dry-run number may enter the
    manuscript, a table, a figure or a reply to reviewers.

--------------------------------------------------------------------------------
WHAT THE SCRIPT DOES  (real mode)
--------------------------------------------------------------------------------
For each database (mimic4, eicu):
 1. Reproduces the Step 5 extraction by importing `scripts/13_calibration_v31.py`
    unchanged and reusing its NEG dictionary and extract_nc_* functions, so the
    exposure definitions cannot drift from the frozen run.
 2. For each estimable control it rebuilds the locked A-line person-period frame
    once, then runs a PATIENT-LEVEL CLUSTER BOOTSTRAP of the arm coefficient:
        --nuisance fixed  (default, main analysis): the ATO weights and the
            spline basis are held at their full-sample values and only the
            patient resampling multiplicities change.  This is the same device
            as scripts/06_cluster_bootstrap_fixed_nuisance.py.
        --nuisance refit  (sensitivity): the propensity model is refitted inside
            every replicate, so propensity-estimation uncertainty is propagated.
            Slower; report as a sensitivity, since fixed-nuisance SEs are known
            to be slightly too small.
 3. SE_i = sd(bootstrap replicates, ddof=1); the per-control state dictionary is
    checkpointed to disk after EVERY completed control, so a crash costs at most
    one control (re-run with --resume).  --ckpt only toggles the within-control
    progress print (every 25 replicates when >0); it is not a save interval.
 4. Fits (a) the unweighted null (exact reproduction of the frozen fit, used as a
    numerical gate) and (b) the random-effects null with the estimated SE_i.
 5. Decomposes the observed variance:  mean(SE_i^2) / tau_obs^2.
 6. Calibrates the principal estimate under both nulls and applies R1-R4.

Outputs (real mode), written next to the other results JSONs:
    results/v31_patch16_negctrl_se_{db}.json
    results/v31_patch16_ckpt_{db}.pkl        (removable after success)

--------------------------------------------------------------------------------
RUNTIME
--------------------------------------------------------------------------------
Fixed-nuisance mode is cheap: the expensive parts (DuckDB extraction, the
person-period build and the propensity fit) happen ONCE per control, and each
replicate is two np.bincount calls plus a Poisson GLM on 2*P aggregated cells.
Expect a few seconds per control, i.e. of the order of minutes per database at
B=200, plus roughly 25 s of extraction.  `--nuisance refit` adds one logistic
fit per replicate (~0.9 s in this project's own timings), which is what makes it
the ~45-50 min per database option.  Memory < 1 GB either way.

--------------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------------
    # code-path validation on synthetic data (safe anywhere, no databases)
    python patch_16_negctrl_se_bootstrap.py --dryrun

    # real run, one database at a time
    python patch_16_negctrl_se_bootstrap.py --db mimic4 --B 200
    python patch_16_negctrl_se_bootstrap.py --db eicu   --B 200

    # resume after a crash
    python patch_16_negctrl_se_bootstrap.py --db mimic4 --B 200 --resume

    # sensitivity with the propensity model refitted per replicate
    python patch_16_negctrl_se_bootstrap.py --db eicu --B 200 --nuisance refit
================================================================================
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pickle
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, brentq
from scipy.stats import chi2

# --------------------------------------------------------------------------- #
# constants -- keep in lockstep with patch_13_calibration.py
# --------------------------------------------------------------------------- #
Z = 1.959963984540054          # two-sided 95% normal quantile
SEED = 20260828                # bootstrap seed, fixed by the analysis plan
TAU_BOUNDARY_TOL = 1e-6        # R2 boundary test
TAU_DIRECTION_TOL = 1e-6       # R4 direction test
CONVERGENCE_FLOOR = 0.90       # R1 threshold, both per-control and across panel
BENCHMARK_HR = 0.43            # Zhang 2025 pooled matched estimate
DB_OFFSET = {"mimic4": 1, "eicu": 2}

# frozen v3.1 quantities, used only as numerical gates (never re-estimated here)
# Values transcribed VERBATIM from patch13_output.json (the frozen v3.1
# calibration).  `se_mu_obs` is stored explicitly rather than recomputed as
# tau/sqrt(k): the two agree to machine precision, but re-deriving it from a
# rounded tau shifts the calibrated CI in the 9th decimal and then the
# reproduction gate below fails for a purely cosmetic reason.
FROZEN = {
    "mimic4": dict(outcome="d28",
                   se_principal=0.12926671114901045,
                   log_hr_principal=-0.13146871282383019,   # log(0.8768067075145786)
                   mu_obs=-0.1719790945457836,
                   tau_obs=0.2716938887658593,
                   se_mu_obs=0.06792347219146483,
                   k=16,
                   calibrated_hr_frozen=1.0413421205707538,
                   calibrated_ci_frozen=[0.5689063820908654, 1.9061016824761083]),
    "eicu":   dict(outcome="hosp",
                   se_principal=0.3252750262005888,
                   log_hr_principal=-0.3379022459497235,    # log(0.7132650090340186)
                   mu_obs=-0.17588794319027706,
                   tau_obs=0.16257807067555932,
                   se_mu_obs=0.04197747734566491,
                   k=15,
                   calibrated_hr_frozen=0.8504290409712476,
                   calibrated_ci_frozen=[0.4150017898993806, 1.7427142998651326]),
}


def _stable_tag(name: str) -> int:
    """Process-stable integer tag for a control name (seeding)."""
    return int(zlib.crc32(name.encode("utf-8")) % 100_000)


# =========================================================================== #
# 1.  empirical-null likelihood machinery
# =========================================================================== #
def _nll(mu: float, tau: float, x: np.ndarray, s2: np.ndarray) -> float:
    """Negative marginal log-likelihood of N(mu, tau^2 + s_i^2)."""
    v = tau * tau + s2
    return float(0.5 * np.sum(np.log(2.0 * np.pi * v) + (x - mu) ** 2 / v))


def _profile_mu(tau: float, x: np.ndarray, s2: np.ndarray) -> float:
    """mu that maximises the likelihood at a given tau (inverse-variance mean)."""
    w = 1.0 / (tau * tau + s2)
    return float(np.sum(w * x) / np.sum(w))


def schuemie_null_re(log_hrs, ses=None, min_controls: int = 5) -> dict:
    """Random-effects MLE of the empirical null.

    ses=None reproduces the frozen unweighted fit exactly (tau = population sd,
    mu = mean), so this function is a strict superset of the shipped
    `schuemie()` and of `patch_13_calibration.schuemie_null()`.

    Returns dict(mu, tau, se_mu, n_controls, converged, weighted, nll).
    """
    x = np.asarray(log_hrs, float)
    keep = np.isfinite(x)
    if ses is None:
        s = np.zeros(x.shape)
    else:
        s = np.asarray(ses, float)
        keep &= np.isfinite(s) & (s >= 0.0)
    x, s = x[keep], s[keep]
    k = int(x.size)
    if k < min_controls:
        return dict(mu=float("nan"), tau=float("nan"), se_mu=float("nan"),
                    n_controls=k, converged=False, weighted=ses is not None,
                    nll=float("nan"))
    s2 = s * s

    if ses is None:
        mu = float(x.mean())
        tau = float(x.std(ddof=0))
        se_mu = tau / math.sqrt(k)
        return dict(mu=mu, tau=tau, se_mu=se_mu, n_controls=k, converged=True,
                    weighted=False, nll=_nll(mu, tau, x, s2))

    def obj(log_tau: float) -> float:
        tau = math.exp(log_tau)
        return _nll(_profile_mu(tau, x, s2), tau, x, s2)

    best, best_val = None, float("inf")
    for start in (-4.0, -2.5, -1.5, -0.7, 0.0):
        for method in ("Nelder-Mead", "L-BFGS-B"):
            try:
                r = minimize(lambda p: obj(float(p[0])), [start], method=method)
            except Exception:
                continue
            if r.fun < best_val:
                best, best_val = r, float(r.fun)
    tau_hat = math.exp(float(best.x[0])) if best is not None else 0.0

    # explicit boundary check: is tau = 0 at least as good as the interior MLE?
    nll0 = _nll(_profile_mu(0.0, x, s2), 0.0, x, s2)
    if best is None or nll0 <= best_val + 1e-10:
        tau_hat, best_val = 0.0, nll0
    if tau_hat < TAU_BOUNDARY_TOL:
        tau_hat = 0.0
        best_val = _nll(_profile_mu(0.0, x, s2), 0.0, x, s2)

    mu = _profile_mu(tau_hat, x, s2)
    se_mu = float(1.0 / math.sqrt(np.sum(1.0 / (tau_hat ** 2 + s2))))
    return dict(mu=float(mu), tau=float(tau_hat), se_mu=se_mu, n_controls=k,
                converged=True, weighted=True, nll=float(best_val))


def profile_tau_upper(log_hrs, ses, alpha: float = 0.05,
                      tau_max: float = 5.0) -> float:
    """One-sided profile-likelihood upper confidence limit for tau_sys.

    Solves  2*(nll(tau) - nll(tau_hat)) = chi2_{1, 1-alpha}  above tau_hat.
    Used by rule R2 when the MLE is on the zero boundary.
    """
    x = np.asarray(log_hrs, float)
    s = np.asarray(ses, float)
    keep = np.isfinite(x) & np.isfinite(s) & (s >= 0)
    x, s2 = x[keep], (s[keep]) ** 2
    fit = schuemie_null_re(x, np.sqrt(s2))
    base = fit["nll"]
    crit = 0.5 * chi2.ppf(1.0 - alpha, 1)

    def g(tau: float) -> float:
        return (_nll(_profile_mu(tau, x, s2), tau, x, s2) - base) - crit

    lo = max(fit["tau"], 0.0)
    if g(tau_max) < 0:
        return float(tau_max)
    try:
        return float(brentq(g, lo + 1e-9, tau_max, xtol=1e-9))
    except ValueError:
        return float("nan")


def calibrate(log_hr: float, se_principal: float, mu: float, tau: float,
              se_mu: float) -> dict:
    """Calibrated estimate with the full variance (identical to patch_13)."""
    half = Z * math.sqrt(se_principal ** 2 + tau ** 2 + se_mu ** 2)
    centre = log_hr - mu
    return dict(calibrated_hr=math.exp(centre),
                ci=[math.exp(centre - half), math.exp(centre + half)],
                half_width_log=half)


# =========================================================================== #
# 2.  cluster bootstrap of one negative control (real mode helper)
# =========================================================================== #
def bootstrap_control(eng, sm, d, early, ppA, P, gbA, B: int, rng,
                      nuisance: str = "fixed",
                      progress=None) -> dict:
    # `progress`, when given, must be a callable taking a dict; it is called
    # every 25 replicates.  This function is NOT a generator.
    """Patient-level cluster bootstrap of the locked A-line arm coefficient.

    Reproduces `eng.lineA_estimate` cell algebra exactly; the only change is the
    patient resampling weight.  Returns point estimate, model SE, bootstrap SE
    and the replicate vector.

    nuisance='fixed'  -- ATO weights and spline basis held at full-sample values
    nuisance='refit'  -- propensity model refitted inside each replicate
    """
    X = eng.locked_ps_matrix(d)
    Xa = X.to_numpy()
    ea = np.asarray(early, dtype=int)
    ps = eng.fit_prob(Xa, ea)
    w_ato = np.where(ea == 1, 1.0 - ps, ps)

    pid = ppA.pid.to_numpy(int)
    cell = ppA.cell.to_numpy(int)
    dur = (ppA.tstop - ppA.tstart).to_numpy(float)
    evt = ppA.event.to_numpy(float)
    ncell = 2 * P
    n = len(d)

    import pandas as pd
    xh = pd.DataFrame({"arm": np.repeat([0.0, 1.0], len(gbA))})
    for c in gbA.columns:
        xh[c] = np.tile(gbA[c].to_numpy(), 2)
    xh = sm.add_constant(xh, has_constant="add")

    def arm_coef(wpat: np.ndarray, want_se: bool = False):
        w = wpat[pid]
        E = np.bincount(cell, weights=w * dur, minlength=ncell)
        D = np.bincount(cell, weights=w * evt, minlength=ncell)
        keep = E > 0
        if keep.sum() < xh.shape[1] + 1:
            raise RuntimeError("too few informative cells")
        model = sm.GLM(D[keep], xh.loc[keep],
                       family=sm.families.Poisson(), offset=np.log(E[keep]))
        fit = model.fit(maxiter=100, disp=0)
        if want_se:
            return float(fit.params["arm"]), float(fit.bse["arm"])
        return float(fit.params["arm"])

    point, se_model = arm_coef(w_ato, want_se=True)

    reps, fails = [], 0
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        try:
            if nuisance == "refit":
                psb = eng.fit_prob(Xa[idx], ea[idx])
                wrow = np.where(ea[idx] == 1, 1.0 - psb, psb)
            else:
                wrow = w_ato[idx]
            wpat = np.bincount(idx, weights=wrow, minlength=n)
            reps.append(arm_coef(wpat))
        except Exception:
            fails += 1
            reps.append(float("nan"))
        if callable(progress) and (b + 1) % 25 == 0:
            progress(dict(done=b + 1, fails=fails))

    a = np.asarray(reps, float)
    ok = np.isfinite(a)
    se_boot = float(np.std(a[ok], ddof=1)) if ok.sum() > 2 else float("nan")
    return dict(log_hr=point, se_model=se_model, se_boot=se_boot,
                n_reps=int(B), n_ok=int(ok.sum()),
                conv_rate=float(ok.sum() / B) if B else 0.0,
                reps=a.tolist())


# =========================================================================== #
# 3.  panel-level assembly and the pre-committed verdict
# =========================================================================== #
def assemble(db: str, per_control: dict, tau_obs_frozen: float,
             mu_obs_frozen: float, se_principal: float,
             log_hr_principal: float) -> dict:
    """Fit both nulls, decompose the variance, and apply rules R1-R4."""
    names = [k for k, v in per_control.items() if np.isfinite(v.get("log_hr", np.nan))]
    x = np.array([per_control[k]["log_hr"] for k in names], float)
    se = np.array([per_control[k]["se_boot"] for k in names], float)
    conv = np.array([per_control[k]["conv_rate"] for k in names], float)

    unweighted = schuemie_null_re(x, None)
    gate_mu = abs(unweighted["mu"] - mu_obs_frozen)
    gate_tau = abs(unweighted["tau"] - tau_obs_frozen)

    re_fit = schuemie_null_re(x, se)
    boundary = re_fit["tau"] < TAU_BOUNDARY_TOL
    tau_ub = profile_tau_upper(x, se) if np.isfinite(se).all() else float("nan")

    # R4 direction check
    direction_ok = re_fit["tau"] <= unweighted["tau"] + TAU_DIRECTION_TOL

    # R1 primacy
    frac_controls_ok = float(np.mean(conv >= CONVERGENCE_FLOOR)) if conv.size else 0.0
    r1_pass = bool(frac_controls_ok >= CONVERGENCE_FLOOR and direction_ok)

    # R2 boundary: primary interval uses the profile upper bound when tau_hat = 0
    tau_for_primary = tau_ub if (boundary and np.isfinite(tau_ub)) else re_fit["tau"]
    se_mu_primary = float(1.0 / math.sqrt(np.sum(1.0 / (tau_for_primary ** 2 + se ** 2)))) \
        if np.isfinite(se).all() and np.isfinite(tau_for_primary) else re_fit["se_mu"]

    cal_obs = calibrate(log_hr_principal, se_principal,
                        unweighted["mu"], unweighted["tau"], unweighted["se_mu"])
    cal_re = calibrate(log_hr_principal, se_principal,
                       re_fit["mu"], re_fit["tau"], re_fit["se_mu"])
    cal_re_r2 = calibrate(log_hr_principal, se_principal,
                          re_fit["mu"], tau_for_primary, se_mu_primary)

    mean_se2 = float(np.mean(se ** 2))
    noise_fraction = float(mean_se2 / unweighted["tau"] ** 2) if unweighted["tau"] > 0 else float("nan")

    primary = "random_effects_R2" if r1_pass else "unweighted"
    primary_ci = cal_re_r2["ci"] if r1_pass else cal_obs["ci"]

    return dict(
        database=db,
        controls=names,
        k=len(names),
        gate_unweighted_mu_absdiff=gate_mu,
        gate_unweighted_tau_absdiff=gate_tau,
        gate_reproduces_frozen=bool(gate_mu < 1e-6 and gate_tau < 1e-6),
        null_unweighted=unweighted,
        null_random_effects=re_fit,
        tau_obs=unweighted["tau"],
        tau_sys=re_fit["tau"],
        tau_sys_on_boundary=bool(boundary),
        tau_sys_profile_upper_95=tau_ub,
        tau_used_for_primary=tau_for_primary,
        mean_se2=mean_se2,
        sampling_noise_fraction_of_tau_obs2=noise_fraction,
        se_boot=dict(zip(names, se.tolist())),
        se_model=dict((k, per_control[k]["se_model"]) for k in names),
        se_boot_over_se_model=dict(
            (k, float(per_control[k]["se_boot"] / per_control[k]["se_model"]))
            for k in names if per_control[k]["se_model"] > 0),
        convergence_rate=dict(zip(names, conv.tolist())),
        fraction_controls_meeting_R1=frac_controls_ok,
        R1_random_effects_is_primary=r1_pass,
        R4_direction_ok=bool(direction_ok),
        calibrated_unweighted=cal_obs,
        calibrated_random_effects=cal_re,
        calibrated_random_effects_R2=cal_re_r2,
        primary_specification=primary,
        primary_ci=primary_ci,
        excludes_benchmark_unweighted=bool(cal_obs["ci"][0] > BENCHMARK_HR),
        excludes_benchmark_random_effects=bool(cal_re_r2["ci"][0] > BENCHMARK_HR),
        benchmark_hr=BENCHMARK_HR,
    )


def verdict_text(res: dict) -> str:
    """Render the pre-committed R3 reporting instruction for this result."""
    a = res["excludes_benchmark_unweighted"]
    b = res["excludes_benchmark_random_effects"]
    lines = [
        f"[{res['database']}] tau_obs={res['tau_obs']:.6f}  "
        f"tau_sys={res['tau_sys']:.6f}"
        + ("  (ON ZERO BOUNDARY; profile 95% UB "
           f"{res['tau_sys_profile_upper_95']:.6f} used per R2)" if res["tau_sys_on_boundary"] else ""),
        f"[{res['database']}] sampling noise = "
        f"{100*res['sampling_noise_fraction_of_tau_obs2']:.1f}% of tau_obs^2",
        f"[{res['database']}] primary specification per R1 = {res['primary_specification']}",
        f"[{res['database']}] calibrated CI  unweighted    = "
        f"[{res['calibrated_unweighted']['ci'][0]:.4f}, {res['calibrated_unweighted']['ci'][1]:.4f}]"
        f"  excludes {BENCHMARK_HR}: {a}",
        f"[{res['database']}] calibrated CI  random-effects = "
        f"[{res['calibrated_random_effects_R2']['ci'][0]:.4f}, "
        f"{res['calibrated_random_effects_R2']['ci'][1]:.4f}]"
        f"  excludes {BENCHMARK_HR}: {b}",
    ]
    if a == b:
        lines.append(f"[{res['database']}] R3: the two specifications AGREE; "
                     "report both, no change to the abstract sentence.")
    else:
        lines.append(f"[{res['database']}] R3: the two specifications DISAGREE; "
                     "both must be reported side by side and Limitations must "
                     "state that this conclusion is specification-dependent.")
    if not res["R4_direction_ok"]:
        lines.append(f"[{res['database']}] R4 VIOLATED: tau_sys > tau_obs. "
                     "Treat as a FAILED FIT, not a finding.")
    if not res["gate_reproduces_frozen"]:
        lines.append(f"[{res['database']}] GATE FAILED: the unweighted refit does "
                     "not reproduce the frozen mu/tau. Do not use these results.")
    return "\n".join(lines)


# =========================================================================== #
# 4.  real run
# =========================================================================== #
def run_real(db: str, root: Path, B: int, nuisance: str, ckpt_every: int,
             resume: bool) -> dict:
    import duckdb
    import pandas as pd
    import statsmodels.api as sm

    scripts = root / "scripts"
    def _load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    ccw = _load("ccw", scripts / "03_run_ccw.py")
    eng = _load("eng", scripts / "06c_outer_boot_mp_v31.py")
    cal13 = _load("cal13", scripts / "13_calibration_v31.py")

    fro = FROZEN[db]
    outcome = fro["outcome"]
    cache = root / "cache"
    results = root / "results"
    ckpt_path = results / f"v31_patch16_ckpt_{db}.pkl"

    d0 = pd.read_parquet(cache / f"{db}_analysis_v2.2.parquet")
    d0 = d0[d0.prevalent.eq(0)].copy().reset_index(drop=True)
    con = duckdb.connect()
    nc = cal13.extract_nc_mimic4(con, d0) if db == "mimic4" else cal13.extract_nc_eicu(con, d0)
    con.close()
    key = "hadm_id" if db == "mimic4" else "patientunitstayid"
    d0 = d0.merge(nc, on=key, how="left")

    state = {}
    if resume and ckpt_path.exists():
        state = pickle.loads(ckpt_path.read_bytes())
        print(f"[resume] {len(state)} controls already complete", flush=True)

    started = time.time()
    for nm in cal13.NEG:
        if nm in state:
            continue
        tcol, precol = f"{nm}_t", f"{nm}_pre"
        if tcol not in d0.columns:
            continue
        pre = d0[precol].fillna(0).astype(int)
        if db == "mimic4":
            init_h = (pd.to_datetime(d0[tcol]) - pd.to_datetime(d0.intime)).dt.total_seconds() / 3600
        else:
            init_h = pd.to_numeric(d0[tcol], errors="coerce") / 60.0
        keep = pre.eq(0)
        dsub = d0[keep].reset_index(drop=True)
        isub = init_h[keep].reset_index(drop=True)
        dsub = dsub.copy()
        dsub["init_h"] = isub
        early = ccw.eligible_start(dsub, cal13.GRACE).to_numpy(int)
        if early.sum() < 30:
            print(f"  [{db}] {nm}: skipped (exposed<30)", flush=True)
            continue
        ppA, P = eng.build_lineA(dsub, db, cal13.GRACE, outcome, ccw)
        xcellA, gbA = eng.spline_xcell(ppA, P)
        # NOTE: Python's builtin hash() of a str is salted per process unless
        # PYTHONHASHSEED is fixed, so it must NOT be used to seed anything that
        # has to be reproducible.  crc32 is stable across processes and
        # machines.
        rng = np.random.default_rng([SEED, DB_OFFSET[db], _stable_tag(nm)])
        prog = (lambda st, _nm=nm: print(f"    [{db}] {_nm}: {st['done']}/{B} "
                                         f"reps, {st['fails']} failed", flush=True)) \
            if ckpt_every and ckpt_every > 0 else None
        bres = bootstrap_control(eng, sm, dsub, early, ppA, P, gbA, B, rng,
                                 nuisance=nuisance, progress=prog)
        assert isinstance(bres, dict), "bootstrap_control must return a dict"
        state[nm] = bres
        ckpt_path.write_bytes(pickle.dumps(state))
        print(f"  [{db}] {nm}: logHR={bres['log_hr']:+.6f} "
              f"HR={math.exp(bres['log_hr']):.4f} se_boot={bres['se_boot']:.4f} "
              f"se_model={bres['se_model']:.4f} conv={bres['conv_rate']:.3f} "
              f"({time.time()-started:.0f}s)", flush=True)

    res = assemble(db, state, fro["tau_obs"], fro["mu_obs"],
                   fro["se_principal"], fro["log_hr_principal"])
    res.update(analysis_version="ccw48_v3.1_patch16_negctrl_se_random_effects_null",
               dryrun=False, B=B, nuisance=nuisance, seed=SEED,
               generated_utc=datetime.now(timezone.utc).isoformat(),
               elapsed_seconds=float(time.time() - started))
    out = results / f"v31_patch16_negctrl_se_{db}.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(verdict_text(res), flush=True)
    print(f"[{db}] -> {out}", flush=True)
    return res


# =========================================================================== #
# 5.  dry run -- SYNTHETIC, code-path validation only
# =========================================================================== #
def run_dryrun(B: int = 60) -> dict:
    """Exercise every statistical code path on synthetic numbers.

    DRYRUN OUTPUT IS NOT DATA (rule R7).  The synthetic panel is generated from
    a known (mu, tau_sys, SE) so the estimators can be checked for correctness;
    the numbers have no connection to MIMIC-IV or eICU.
    """
    print("[DRYRUN] synthetic panel -- DRYRUN_DO_NOT_CITE", flush=True)
    rng = np.random.default_rng(SEED)

    checks = []

    # -- check 1: ses=None reproduces mean / population sd exactly ------------
    x = rng.normal(-0.17, 0.27, size=16)
    unw = schuemie_null_re(x, None)
    ok1 = (abs(unw["mu"] - x.mean()) < 1e-12 and
           abs(unw["tau"] - x.std(ddof=0)) < 1e-12)
    checks.append(("unweighted fit == frozen closed form", ok1))

    # -- check 2: random-effects recovers a known tau_sys ---------------------
    TRUE_MU, TRUE_TAU, K = -0.20, 0.25, 400
    se_true = rng.uniform(0.10, 0.30, size=K)
    theta = rng.normal(TRUE_MU, TRUE_TAU, size=K)
    xk = rng.normal(theta, se_true)
    re = schuemie_null_re(xk, se_true)
    ok2 = (abs(re["mu"] - TRUE_MU) < 0.05 and abs(re["tau"] - TRUE_TAU) < 0.05)
    checks.append((f"random-effects recovers mu={TRUE_MU} tau={TRUE_TAU} at k={K} "
                   f"(got mu={re['mu']:.4f} tau={re['tau']:.4f})", ok2))

    # -- check 3: tau_sys <= tau_obs (rule R4) --------------------------------
    unw_k = schuemie_null_re(xk, None)
    ok3 = re["tau"] <= unw_k["tau"] + TAU_DIRECTION_TOL
    checks.append((f"tau_sys {re['tau']:.4f} <= tau_obs {unw_k['tau']:.4f}", ok3))

    # -- check 4: zero-boundary case triggers R2 and the profile bound is finite
    se_big = rng.uniform(0.28, 0.34, size=15)
    x_pure_noise = rng.normal(-0.18, 1.0, size=15) * 0.0 + rng.normal(-0.18, se_big)
    re0 = schuemie_null_re(x_pure_noise, se_big)
    ub = profile_tau_upper(x_pure_noise, se_big)
    ok4 = np.isfinite(ub) and ub >= re0["tau"]
    checks.append((f"profile upper bound finite and >= tau_hat "
                   f"(tau_hat={re0['tau']:.6f}, UB={ub:.6f})", ok4))

    # -- check 5: calibrate() matches patch_13 algebra on frozen inputs -------
    fro = FROZEN["eicu"]
    c = calibrate(fro["log_hr_principal"], fro["se_principal"],
                  fro["mu_obs"], fro["tau_obs"], fro["se_mu_obs"])
    tgt_hr, tgt_ci = fro["calibrated_hr_frozen"], fro["calibrated_ci_frozen"]
    ok5 = (abs(c["calibrated_hr"] - tgt_hr) < 1e-12 and
           abs(c["ci"][0] - tgt_ci[0]) < 1e-12 and
           abs(c["ci"][1] - tgt_ci[1]) < 1e-12)
    checks.append((f"calibrate() reproduces the frozen eICU patch_13 numbers "
                   f"(got {c['calibrated_hr']:.10f}, "
                   f"[{c['ci'][0]:.10f}, {c['ci'][1]:.10f}])", ok5))

    # -- check 6: full assemble() + verdict on a synthetic panel --------------
    per = {}
    for i in range(15):
        per[f"synthetic_control_{i:02d}"] = dict(
            log_hr=float(xk[i]), se_boot=float(se_true[i]),
            se_model=float(se_true[i] * 0.7), conv_rate=1.0)
    frozen_like = schuemie_null_re([v["log_hr"] for v in per.values()], None)
    res = assemble("DRYRUN", per, frozen_like["tau"], frozen_like["mu"],
                   FROZEN["eicu"]["se_principal"], FROZEN["eicu"]["log_hr_principal"])
    ok6 = res["gate_reproduces_frozen"] and res["k"] == 15
    checks.append(("assemble() runs end to end and passes its own gate", ok6))

    # -- check 7: bootstrap_control() algebra on a synthetic person-period set
    ok7, why7 = _dryrun_bootstrap_control(B, rng)
    checks.append((f"bootstrap_control() cluster resampling path ({why7})", ok7))

    print("", flush=True)
    for label, ok in checks:
        print(f"[DRYRUN] {'PASS' if ok else 'FAIL'}  {label}", flush=True)
    all_ok = all(ok for _, ok in checks)
    print("", flush=True)
    print(verdict_text(res), flush=True)
    print("", flush=True)
    print(f"[DRYRUN] {'ALL CHECKS PASS' if all_ok else 'SOME CHECKS FAILED'} "
          "-- DRYRUN_DO_NOT_CITE: none of the numbers above are study results.",
          flush=True)
    return dict(dryrun=True, all_checks_pass=bool(all_ok),
                checks=[(l, bool(o)) for l, o in checks],
                synthetic_result=res, stamp="DRYRUN_DO_NOT_CITE")


class _FakeEng:
    """Minimal stand-in for 06c_outer_boot_mp_v31 used only by --dryrun."""

    def __init__(self, rng):
        self.rng = rng

    @staticmethod
    def locked_ps_matrix(d):
        return d[["x1", "x2"]]

    @staticmethod
    def fit_prob(x, y):
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=100.0, solver="lbfgs", max_iter=2000,
                               random_state=SEED)
        m.fit(x, y)
        return np.clip(m.predict_proba(x)[:, 1], 0.005, 0.995)


def _dryrun_bootstrap_control(B: int, rng) -> tuple:
    """Build a small synthetic person-period frame and run bootstrap_control."""
    try:
        import pandas as pd
        import statsmodels.api as sm
    except Exception as exc:                                   # pragma: no cover
        return False, f"import failed: {exc}"

    n, P = 500, 6
    x1 = rng.normal(0, 1, n)
    x2 = rng.binomial(1, 0.4, n)
    lp = -0.5 + 0.6 * x1 + 0.4 * x2
    early = rng.binomial(1, 1.0 / (1.0 + np.exp(-lp)), n)
    d = pd.DataFrame({"x1": x1, "x2": x2})

    rows = []
    for i in range(n):
        cut = rng.integers(1, P + 1)
        for p in range(cut):
            tx = int(early[i] == 1 and p >= 1)
            rows.append((i, tx, float(p), float(p + 1),
                         float(rng.binomial(1, 0.05 if tx else 0.06)), 0.0, p,
                         tx * P + p))
    ppA = pd.DataFrame(rows, columns=["pid", "tx", "tstart", "tstop", "event",
                                      "competing", "period", "cell"])
    gbA = pd.DataFrame({"s0": np.linspace(0, 1, P), "s1": np.linspace(0, 1, P) ** 2})

    eng = _FakeEng(rng)
    try:
        out = bootstrap_control(eng, sm, d, early, ppA, P, gbA, B,
                                np.random.default_rng(SEED), nuisance="fixed")
        out2 = bootstrap_control(eng, sm, d, early, ppA, P, gbA, max(10, B // 4),
                                 np.random.default_rng(SEED), nuisance="refit")
    except Exception as exc:
        return False, f"raised {type(exc).__name__}: {exc}"
    ok = (np.isfinite(out["log_hr"]) and np.isfinite(out["se_boot"])
          and out["conv_rate"] > 0.9 and np.isfinite(out2["se_boot"]))
    return ok, (f"fixed: logHR={out['log_hr']:+.4f} se_boot={out['se_boot']:.4f} "
                f"se_model={out['se_model']:.4f} conv={out['conv_rate']:.2f}; "
                f"refit: se_boot={out2['se_boot']:.4f}")


# =========================================================================== #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[2],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", choices=sorted(FROZEN), help="database (real run)")
    ap.add_argument("--root", default=r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2",
                    help="project ROOT containing scripts/, cache/, results/")
    ap.add_argument("--B", type=int, default=200, help="bootstrap replicates")
    ap.add_argument("--nuisance", choices=("fixed", "refit"), default="fixed")
    ap.add_argument("--ckpt", type=int, default=25,
                    help="progress-printing switch, NOT a checkpoint interval. "
                         ">0 prints a within-control progress line every 25 "
                         "bootstrap replicates; 0 silences it. The checkpoint "
                         "itself is written after EVERY completed control "
                         "regardless of this value, so a crash never costs "
                         "more than one control.")
    ap.add_argument("--resume", action="store_true",
                    help="resume from results/v31_patch16_ckpt_{db}.pkl, "
                         "skipping controls already completed")
    ap.add_argument("--dryrun", action="store_true",
                    help="synthetic code-path validation; writes nothing")
    a = ap.parse_args(argv)

    if a.dryrun:
        r = run_dryrun(B=min(a.B, 60))
        return 0 if r["all_checks_pass"] else 1
    if not a.db:
        ap.error("--db is required unless --dryrun is given")
    run_real(a.db, Path(a.root), a.B, a.nuisance, a.ckpt, a.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
