#!/usr/bin/env python3
"""
06_negctrl_panel_sensitivity.py
--------------------------------------------------------------------------
Negative-control PANEL SELECTION sensitivity analyses (S1-S9) for the
beta-blocker / TBI target-trial-emulation manuscript (v3.3 patch layer).

PURPOSE
  Pre-emptively answer the reviewer question "how was the negative-control
  panel chosen, and would your conclusions survive a different choice?" by
  exhausting the choice space instead of arguing about it.

INPUTS (read-only, frozen; NO patient-level data required)
  results_json/v31_step5_calibration_mimic4.json   -> nc_panel point HRs
  results_json/v31_step5_calibration_eicu.json     -> nc_panel point HRs
  results_json/v31_outerboot_mimic4_d28_g48.json   -> principal HR + CI
  results_json/v31_outerboot_eicu_hosp_g48.json    -> principal HR + CI
  results_json/v31_step5_loo_sensitivity.json      -> hard gate only
  manuscript_v3.2/patch13_output.json              -> hard gate only

ESTIMATOR CONVENTION
  Empirical null (identical to 13_calibration_v31.py with sds=None, i.e. the
  normal-MLE degenerate case of Schuemie calibration):
      mu_hat  = mean(log HR_i)
      tau_hat = sd(log HR_i, ddof=0)
      SE(mu)  = tau_hat / sqrt(k)
  Robust alternatives (S7).  For the median, the 10% symmetric trimmed
  mean and the Huber M-estimate the reported scale is a sigma estimate
  (1.4826 x MAD, or the Huber proposal-2 scale) and tau/sqrt(k) is NOT the
  standard error of the location estimator: sigma/sqrt(k) is the SE of a
  mean only.  For these three rows SE(mu) is therefore
      PRIMARY   control-level nonparametric bootstrap of the estimator
                (B = B_PANEL, seed SEED), which makes no normality assumption
      CROSSCHK  the estimator-specific asymptotic SE
                  median  sqrt(pi/2) * sigma/sqrt(k)
                  trim10  Tukey-McLaughlin winsorised SE, t(k-2g-1) quantile
                  huber   empirical sandwich
                          s*sqrt(mean(psi^2)) / (|mean(psi')|*sqrt(k))
  The reported centre interval is the wider of the two, SE(mu) entering the
  calibrated variance is max(bootstrap SD, asymptotic SE), and FLAG_A is
  declared only when BOTH intervals exclude 1.00.

  Calibration (identical to patch_13_calibration.py, the CORRECTED variance
  used throughout manuscript v3.2/v3.3; note z is the exact normal quantile
  1.959963984540054, not 1.96):
      calibrated log HR = log HR_main - mu_hat
      calibrated 95% CI = exp( logHR_main - mu_hat
                               +- z*sqrt(SE_main^2 + tau_hat^2 + SE(mu)^2) )
      SE_main = (log ci_high - log ci_low) / (2z) from the outer bootstrap

TWO DECISION FLAGS reported for every scenario
  FLAG_A  mu 95% CI excludes 1.00
          = "the analytic pipeline itself manufactures apparent protection"
            (the paper's central methodological claim)
  FLAG_B  calibrated 95% CI excludes 0.43
          = "our calibrated estimate is incompatible with the published
             PSM-Cox benchmark HR 0.43 (Zhang 2025, PMID 39911850)"

DATA INTEGRITY
  Every number is a deterministic function of the frozen JSON point
  estimates. No simulation, no imputation, no placeholder.
--------------------------------------------------------------------------
"""
from __future__ import annotations

import json
import os
import sys
import zlib
from itertools import combinations
from math import pi, sqrt

import numpy as np
import pandas as pd
from scipy import stats

PKG = "/workspace/review_pkg"
RJ = os.path.join(PKG, "results_json")
OUTDIR = "/mnt/results/review_betablocker_TTE_v31"
FIGDIR = os.path.join(OUTDIR, "figures")
WORKFIG = "/workspace/figs_negctrl"
P13 = os.path.join(OUTDIR, "manuscript_v3.2", "patch13_output.json")

Z = 1.959963984540054           # exact two-sided 97.5% normal quantile (patch_13)
BENCH = 0.43                    # Zhang 2025 PSM-Cox benchmark HR
SEED = 20260828
B_PANEL = 10000
KMIN = 8                        # smallest panel size considered interpretable

CLASSES = {
    "laxative":              ["docusate", "senna", "bisacodyl", "peg"],
    "antiemetic":            ["ondansetron", "metoclopramide"],
    "acid_suppression":      ["famotidine", "pantoprazole"],
    "micronutrient":         ["multivitamin", "thiamine", "folic"],
    "analgesic_antipyretic": ["acetaminophen"],
    "antiseptic":            ["chlorhexidine"],
    "electrolyte":           ["magnesium", "kcl"],
    "prophylactic_anticoag": ["heparin_sc"],
}
NONINERT = ["heparin_sc", "acetaminophen", "thiamine", "multivitamin", "folic"]
DBLAB = {"mimic4": "MIMIC-IV", "eicu": "eICU"}


# ==========================================================================
def scenario(loghr, main_loghr, main_se, z=Z):
    k = int(np.asarray(loghr).size)
    loghr = np.asarray(loghr, float)
    mu = float(loghr.mean())
    tau = float(loghr.std(ddof=0))
    se_mu = tau / sqrt(k)
    cal_log = main_loghr - mu
    half = z * sqrt(main_se ** 2 + tau ** 2 + se_mu ** 2)
    mu_lo, mu_hi = float(np.exp(mu - z * se_mu)), float(np.exp(mu + z * se_mu))
    cal_lo, cal_hi = float(np.exp(cal_log - half)), float(np.exp(cal_log + half))
    return dict(k=k, mu_log=mu, mu_hr=float(np.exp(mu)),
                mu_ci_low=mu_lo, mu_ci_high=mu_hi, tau=tau, se_mu=se_mu,
                cal_hr=float(np.exp(cal_log)), cal_ci_low=cal_lo, cal_ci_high=cal_hi,
                flag_A_mu_excl_1=bool(mu_hi < 1.0 or mu_lo > 1.0),
                flag_B_cal_excl_043=bool(cal_lo > BENCH or cal_hi < BENCH))


FIELDS = list(scenario(np.array([0.0, 0.1]), 0.0, 0.1).keys())


def row(label, group, db, dropped, res, note=""):
    d = dict(scenario=label, group=group, database=DBLAB.get(db, db),
             dropped="|".join(dropped) if dropped else "(none)",
             n_dropped=len(dropped))
    d.update({f: res[f] for f in FIELDS})
    d["note"] = note
    return d


def huber(x, c=1.345, tol=1e-12, maxit=500):
    """Huber M-estimate of location + proposal-2 scale."""
    x = np.asarray(x, float)
    loc = float(np.median(x))
    s = float(1.4826 * np.median(np.abs(x - loc)))
    if s <= 0:
        return loc, 0.0
    for _ in range(maxit):
        r = (x - loc) / s
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(np.abs(r) <= c, 1.0, c / np.where(np.abs(r) == 0, 1.0, np.abs(r)))
        new = float((w * x).sum() / w.sum())
        if abs(new - loc) < tol:
            loc = new
            break
        loc = new
    beta = 2 * ((c ** 2) * (1 - stats.norm.cdf(c)) +
                stats.norm.cdf(c) - 0.5 - c * stats.norm.pdf(c))
    for _ in range(maxit):
        rc = np.clip((x - loc) / s, -c, c)
        new_s = s * sqrt((rc ** 2).mean() / beta)
        if abs(new_s - s) < tol:
            s = new_s
            break
        s = new_s
    return loc, float(s)


# ==========================================================================
def _se_median_analytic(x, sigma):
    """Asymptotic SE of the sample median, sqrt(pi/2)*sigma/sqrt(k); this is
    1.2533 x the SE of the mean, not 1.0 x it."""
    k = x.size
    return sqrt(pi / 2.0) * sigma / sqrt(k), float("nan"), k - 1


def _se_trim_analytic(x, gamma=0.10):
    """Tukey-McLaughlin winsorised SE of a symmetric trimmed mean, with its
    matching t reference distribution (df = k - 2g - 1)."""
    x = np.sort(np.asarray(x, float))
    k = x.size
    g = int(np.floor(gamma * k))
    w = x.copy()
    if g > 0:
        w[:g] = x[g]
        w[k - g:] = x[k - g - 1]
    s_w = float(np.std(w, ddof=1))
    se = s_w / ((1.0 - 2.0 * gamma) * sqrt(k))
    df = k - 2 * g - 1
    return se, float(stats.t.ppf(0.975, df)), df


def _se_huber_analytic(x, loc, s, c=1.345):
    """Empirical sandwich SE, s*sqrt(mean(psi^2))/(|mean(psi')|*sqrt(k))."""
    x = np.asarray(x, float)
    k = x.size
    r = (x - loc) / s
    psi = np.clip(r, -c, c)
    dpsi = (np.abs(r) <= c).astype(float)
    den = abs(float(dpsi.mean()))
    if den == 0:
        return float("nan"), float("nan"), k - 1
    return s * sqrt(float((psi ** 2).mean())) / (den * sqrt(k)), float("nan"), k - 1


def _loc_median(x):
    return float(np.median(x))


def _loc_trim(x):
    return float(stats.trim_mean(x, 0.10))


def _loc_huber(x):
    return huber(x)[0]


LOCF = {"S7_median_MAD": _loc_median,
        "S7_trimmed10_MAD": _loc_trim,
        "S7_huber_c1.345": _loc_huber}
DB_OFFSET = {"mimic4": 1, "eicu": 2}


def load():
    D = {}
    for db, calf, obf in [("mimic4", "v31_step5_calibration_mimic4.json",
                           "v31_outerboot_mimic4_d28_g48.json"),
                          ("eicu", "v31_step5_calibration_eicu.json",
                           "v31_outerboot_eicu_hosp_g48.json")]:
        cal = json.load(open(os.path.join(RJ, calf)))
        ob = json.load(open(os.path.join(RJ, obf)))
        names, hrs, nexp, ess, skipped = [], [], [], [], []
        for nm, v in cal["nc_panel"].items():
            if "skipped" in v:
                skipped.append(nm)
                continue
            names.append(nm); hrs.append(v["hr"])
            nexp.append(v["n_exposed"]); ess.append(v["ess_ato"])
        a = ob["lines"]["A"]["hr"]
        D[db] = dict(names=names, hr=np.array(hrs, float),
                     loghr=np.log(np.array(hrs, float)),
                     n_exposed=np.array(nexp, int), ess=np.array(ess, float),
                     skipped=skipped, main_hr=float(a["point"]),
                     main_loghr=float(np.log(a["point"])),
                     main_se=float((np.log(a["ci_high"]) - np.log(a["ci_low"])) / (2 * Z)),
                     main_ci=(float(a["ci_low"]), float(a["ci_high"])),
                     frozen_mu=cal["schuemie_null"]["mu"],
                     frozen_tau=cal["schuemie_null"]["tau"],
                     frozen_k=cal["n_nc_used"],
                     frozen_cal_hr=cal["calibrated_principal"]["calibrated_hr"],
                     n_cohort=ob["n"])
    D["_loo"] = json.load(open(os.path.join(RJ, "v31_step5_loo_sensitivity.json")))
    D["_p13"] = json.load(open(P13))
    return D


def hard_gates(D):
    log, ok = [], True
    for db, mu_ref, tau_ref in [("mimic4", -0.17197909481080695, 0.27169388924100996),
                                ("eicu", -0.1758879447001068, 0.16257807051862455)]:
        d = D[db]
        r = scenario(d["loghr"], d["main_loghr"], d["main_se"])
        dmu, dtau, dcal = (abs(r["mu_log"] - mu_ref), abs(r["tau"] - tau_ref),
                           abs(r["cal_hr"] - d["frozen_cal_hr"]))
        p = dmu < 1e-6 and dtau < 1e-6 and dcal < 1e-6 and r["k"] == d["frozen_k"]
        ok &= p
        log.append(f"GATE 1 [{DBLAB[db]}] reproduce frozen empirical null: k={r['k']} "
                   f"(frozen {d['frozen_k']}), mu={r['mu_log']:.14f} (|d|={dmu:.1e}), "
                   f"tau={r['tau']:.14f} (|d|={dtau:.1e}), calibrated HR="
                   f"{r['cal_hr']:.14f} (|d|={dcal:.1e})  -> {'PASS' if p else 'FAIL'}")

    ref = D["_loo"]
    for db in ("mimic4", "eicu"):
        d = D[db]
        idx = [i for i, n in enumerate(d["names"]) if n != "metoclopramide"]
        r = scenario(d["loghr"][idx], d["main_loghr"], d["main_se"])
        e = ref[db]["drop_metoclopramide"]
        p = (round(r["mu_hr"], 3) == e["mu_hr"] and round(r["tau"], 3) == e["tau"]
             and r["k"] == e["n"]
             and round(r["cal_hr"], 3) == ref[db]["calibrated_hr_drop_mcp"])
        ok &= p
        log.append(f"GATE 2 [{DBLAB[db]}] reproduce v31_step5_loo_sensitivity.json: "
                   f"k={r['k']}/{e['n']}, mu_HR={r['mu_hr']:.3f}/{e['mu_hr']}, "
                   f"tau={r['tau']:.3f}/{e['tau']}, calibrated="
                   f"{r['cal_hr']:.3f}/{ref[db]['calibrated_hr_drop_mcp']}  "
                   f"-> {'PASS' if p else 'FAIL'}")

    d = D["mimic4"]
    idx = [i for i, n in enumerate(d["names"]) if n not in NONINERT]
    r = scenario(d["loghr"][idx], d["main_loghr"], d["main_se"])
    p = (r["k"] == 11 and round(r["mu_hr"], 4) == 0.9399 and round(r["tau"], 4) == 0.2520
         and round(r["mu_ci_low"], 3) == 0.810 and round(r["mu_ci_high"], 3) == 1.091)
    ok &= p
    log.append(f"GATE 3 [MIMIC-IV] reproduce report 3-H drop-5-non-inert: k={r['k']}/11, "
               f"mu_HR={r['mu_hr']:.4f}/0.9399, tau={r['tau']:.4f}/0.2520, "
               f"mu CI=[{r['mu_ci_low']:.3f},{r['mu_ci_high']:.3f}]/[0.810,1.091]  "
               f"-> {'PASS' if p else 'FAIL'}")

    n1, n2 = 2 ** len(D["mimic4"]["names"]) - 1, 2 ** len(D["eicu"]["names"]) - 1
    p = (n1 == 65535 and n2 == 32767)
    ok &= p
    log.append(f"GATE 4 subset-enumeration counts: MIMIC-IV {n1}/65535, eICU {n2}/32767  "
               f"-> {'PASS' if p else 'FAIL'}")

    for db, key in [("mimic4", "MIMIC-IV"), ("eicu", "eICU")]:
        d, e = D[db], D["_p13"][key]
        r = scenario(d["loghr"], d["main_loghr"], d["main_se"])
        d1 = abs(r["cal_ci_low"] - e["calibrated_ci_FULL_VARIANCE"][0])
        d2 = abs(r["cal_ci_high"] - e["calibrated_ci_FULL_VARIANCE"][1])
        d3 = abs(d["main_se"] - e["se_principal"])
        # tolerance 1e-6: patch_13 fits mu/tau by Nelder-Mead/L-BFGS-B, which leaves
        # ~1e-8 optimiser residual against the exact closed-form normal MLE used here.
        p = d1 < 1e-6 and d2 < 1e-6 and d3 < 1e-12
        ok &= p
        log.append(f"GATE 5 [{key}] reproduce patch_13 corrected calibration: "
                   f"SE_main={d['main_se']:.16f} (|d|={d3:.1e}), CI_FULL_VARIANCE="
                   f"[{r['cal_ci_low']:.13f},{r['cal_ci_high']:.13f}] "
                   f"(|d|={d1:.1e},{d2:.1e}; tol 1e-6, residual = patch_13 optimiser "
                   f"tolerance vs closed-form MLE)  -> {'PASS' if p else 'FAIL'}")

    log.append(f"ALL GATES: {'PASS' if ok else 'FAIL'}")
    if not ok:
        print("\n".join(log))
        sys.exit("HARD GATE FAILURE - no sensitivity numbers produced.")
    return log


def enumerate_subsets(loghr, main_loghr, main_se, kmin=KMIN):
    k = loghr.size
    masks = np.arange(1, 2 ** k, dtype=np.int64)
    bits = ((masks[:, None] >> np.arange(k)[None, :]) & 1).astype(np.float64)
    cnt = bits.sum(1)
    keep = cnt >= kmin
    bits, cnt, masks = bits[keep], cnt[keep], masks[keep]
    s1, s2 = bits @ loghr, bits @ (loghr ** 2)
    mu = s1 / cnt
    tau = np.sqrt(np.maximum(s2 / cnt - mu ** 2, 0.0))
    se_mu = tau / np.sqrt(cnt)
    mu_lo, mu_hi = np.exp(mu - Z * se_mu), np.exp(mu + Z * se_mu)
    cal_log = main_loghr - mu
    half = Z * np.sqrt(main_se ** 2 + tau ** 2 + se_mu ** 2)
    cal_lo, cal_hi = np.exp(cal_log - half), np.exp(cal_log + half)
    return dict(masks=masks, k=cnt.astype(int), mu=mu, tau=tau, se_mu=se_mu,
                mu_lo=mu_lo, mu_hi=mu_hi, cal=np.exp(cal_log),
                cal_lo=cal_lo, cal_hi=cal_hi,
                flagA=(mu_hi < 1.0) | (mu_lo > 1.0),
                flagB=(cal_lo > BENCH) | (cal_hi < BENCH))


def mask_dropped(mask, names):
    return [n for i, n in enumerate(names) if not (mask >> i) & 1]


def pack(E, i):
    return dict(k=int(E["k"][i]), mu_log=float(E["mu"][i]),
                mu_hr=float(np.exp(E["mu"][i])), mu_ci_low=float(E["mu_lo"][i]),
                mu_ci_high=float(E["mu_hi"][i]), tau=float(E["tau"][i]),
                se_mu=float(E["se_mu"][i]), cal_hr=float(E["cal"][i]),
                cal_ci_low=float(E["cal_lo"][i]), cal_ci_high=float(E["cal_hi"][i]),
                flag_A_mu_excl_1=bool(E["flagA"][i]),
                flag_B_cal_excl_043=bool(E["flagB"][i]))


# ==========================================================================
def run():
    os.makedirs(WORKFIG, exist_ok=True)
    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(FIGDIR, exist_ok=True)
    D = load()
    gate_log = hard_gates(D)
    rows, X = [], {}

    for db in ("mimic4", "eicu"):
        d = D[db]
        names, loghr = d["names"], d["loghr"]
        ml, ms, k = d["main_loghr"], d["main_se"], len(d["names"])

        full = scenario(loghr, ml, ms)
        X[f"{db}_full"] = full
        rows.append(row("S0_full_panel", "S0", db, [], full,
                        "frozen primary calibration panel"))

        # ---- S1 leave-one-out
        loo = []
        for i, nm in enumerate(names):
            r = scenario(loghr[[j for j in range(k) if j != i]], ml, ms)
            rows.append(row(f"S1_LOO_drop_{nm}", "S1", db, [nm], r,
                            f"jackknife delta_mu(log)={r['mu_log']-full['mu_log']:+.6f}"))
            loo.append(dict(control=nm, hr=float(d["hr"][i]),
                            n_exposed=int(d["n_exposed"][i]), ess_ato=float(d["ess"][i]),
                            delta_mu_log=r["mu_log"] - full["mu_log"], **r))
        X[f"{db}_loo"] = pd.DataFrame(loo).sort_values("delta_mu_log", ascending=False)

        # ---- S2 leave-two-out (exhaustive)
        l2 = [dict(pair=f"{names[a]}|{names[b]}",
                   **scenario(loghr[[j for j in range(k) if j not in (a, b)]], ml, ms))
              for a, b in combinations(range(k), 2)]
        l2 = pd.DataFrame(l2)
        X[f"{db}_l2"] = l2
        for lab, sel, why in [
            ("S2_L2O_worst_for_flagA", l2.loc[l2["mu_hr"].idxmax()],
             f"pair maximising mu_HR among all {len(l2)} drop-2 panels"),
            ("S2_L2O_worst_for_flagB", l2.loc[l2["cal_ci_low"].idxmin()],
             f"pair minimising calibrated CI lower bound among all {len(l2)}")]:
            rows.append(row(lab, "S2", db, sel["pair"].split("|"),
                            {f: sel[f] for f in FIELDS},
                            f"{why}; drop-2 panels retaining FLAG_A="
                            f"{l2['flag_A_mu_excl_1'].mean():.4f}, FLAG_B="
                            f"{l2['flag_B_cal_excl_043'].mean():.4f}"))

        # ---- S3 exhaustive tipping point
        E = enumerate_subsets(loghr, ml, ms)
        X[f"{db}_enum"] = E
        nd = k - E["k"]
        rate = pd.DataFrame({"n_dropped": nd, "A": E["flagA"], "B": E["flagB"]}) \
            .groupby("n_dropped").agg(n_subsets=("A", "size"),
                                      pct_FLAG_A=("A", "mean"),
                                      pct_FLAG_B=("B", "mean")).reset_index()
        X[f"{db}_rate"] = rate
        tip = {}
        for flag in ("A", "B"):
            held = full[f"flag_{'A_mu_excl_1' if flag == 'A' else 'B_cal_excl_043'}"]
            arr = E[f"flag{flag}"]
            cand = np.where(~arr)[0] if held else np.where(arr)[0]
            target = "break" if held else "restore"
            if cand.size == 0:
                tip[flag] = dict(target=target, min_drop=None, n_ways=0,
                                 n_at_size=0, combos=[], held_at_full=held,
                                 n_total=int(arr.size), n_flag_true=int(arr.sum()))
                continue
            mmin = int(nd[cand].min())
            sel = cand[nd[cand] == mmin]
            combos = [mask_dropped(E["masks"][i], names) for i in sel]
            key = E["mu"] if flag == "A" else E["cal_lo"]
            best = sel[np.argmax(key[sel])] if (flag == "A") == (target == "break") \
                else sel[np.argmin(key[sel])]
            if flag == "B" and target == "break":
                best = sel[np.argmin(E["cal_lo"][sel])]
            if flag == "B" and target == "restore":
                best = sel[np.argmax(E["cal_lo"][sel])]
            tip[flag] = dict(target=target, min_drop=mmin, n_ways=int(sel.size),
                             n_at_size=int((nd == mmin).sum()), combos=combos,
                             held_at_full=held, n_total=int(arr.size),
                             n_flag_true=int(arr.sum()))
            rows.append(row(f"S3_tipping_FLAG_{flag}_{target}", "S3", db,
                            mask_dropped(E["masks"][best], names), pack(E, best),
                            f"minimum-size {target} of FLAG_{flag}: {sel.size} of "
                            f"{(nd == mmin).sum()} panels at n_dropped={mmin}"))
        X[f"{db}_tip"] = tip

        # ---- S3b adversarial greedy path
        remaining, path = list(range(k)), []
        for step in range(1, k - KMIN + 1):
            best_i, best_mu, best_r = None, -np.inf, None
            for i in remaining:
                idx = [j for j in remaining if j != i]
                if len(idx) < KMIN:
                    continue
                r = scenario(loghr[idx], ml, ms)
                if r["mu_log"] > best_mu:
                    best_mu, best_i, best_r = r["mu_log"], i, r
            if best_i is None:
                break
            remaining.remove(best_i)
            path.append(dict(step=step, removed=names[best_i], **best_r))
            rows.append(row(f"S3b_adversarial_step{step}", "S3b", db,
                            [n for n in names if names.index(n) not in remaining],
                            best_r, "greedy adversarial deletion (maximise mu each step)"))
        X[f"{db}_greedy"] = pd.DataFrame(path)

        # ---- S4 panel bootstrap
        rng = np.random.default_rng(SEED)
        bl = loghr[rng.integers(0, k, size=(B_PANEL, k))]
        bmu, btau = bl.mean(1), bl.std(axis=1, ddof=0)
        bse = btau / sqrt(k)
        bhalf = Z * np.sqrt(ms ** 2 + btau ** 2 + bse ** 2)
        bcal_lo, bcal_hi = np.exp(ml - bmu - bhalf), np.exp(ml - bmu + bhalf)
        bA = (np.exp(bmu + Z * bse) < 1) | (np.exp(bmu - Z * bse) > 1)
        bB = (bcal_lo > BENCH) | (bcal_hi < BENCH)
        X[f"{db}_boot"] = dict(B=B_PANEL, seed=SEED,
                               mu_hr=np.exp(np.percentile(bmu, [2.5, 50, 97.5])),
                               tau=np.percentile(btau, [2.5, 50, 97.5]),
                               cal_hr=np.exp(np.percentile(ml - bmu, [2.5, 50, 97.5])),
                               cal_lo=np.percentile(bcal_lo, [2.5, 50, 97.5]),
                               cal_hi=np.percentile(bcal_hi, [2.5, 50, 97.5]),
                               pA=float(bA.mean()), pB=float(bB.mean()))
        rows.append(row("S4_panel_bootstrap", "S4", db, [],
                        dict(k=k, mu_log=float(np.median(bmu)),
                             mu_hr=float(np.exp(np.median(bmu))),
                             mu_ci_low=float(np.exp(np.percentile(bmu, 2.5))),
                             mu_ci_high=float(np.exp(np.percentile(bmu, 97.5))),
                             tau=float(np.median(btau)), se_mu=float(np.median(bse)),
                             cal_hr=float(np.exp(ml - np.median(bmu))),
                             cal_ci_low=float(np.percentile(bcal_lo, 2.5)),
                             cal_ci_high=float(np.percentile(bcal_hi, 97.5)),
                             flag_A_mu_excl_1=bool(bA.mean() >= 0.95),
                             flag_B_cal_excl_043=bool(bB.mean() >= 0.95)),
                        f"B={B_PANEL} control-level resamples, seed {SEED}; interval "
                        f"columns are percentile intervals across resampled panels, NOT "
                        f"analytic CIs; P(FLAG_A)={bA.mean():.4f}, P(FLAG_B)={bB.mean():.4f}"))

        # ---- S6 leave-one-class-out
        for cls, members in CLASSES.items():
            drop = [n for n in members if n in names]
            idx = [j for j in range(k) if names[j] not in drop]
            if not drop or len(idx) < KMIN:
                continue
            rows.append(row(f"S6_drop_class_{cls}", "S6", db, drop,
                            scenario(loghr[idx], ml, ms),
                            f"drop entire clinical class ({len(drop)} of {k} controls)"))

        # ---- S7 robust estimators + normality
        med = float(np.median(loghr))
        mad = float(1.4826 * np.median(np.abs(loghr - med)))
        trim = float(stats.trim_mean(loghr, 0.10))
        hl, hs = huber(loghr)
        sw = stats.shapiro(loghr)
        s7se = []
        for lab, mu_, tau_, note in [
            ("S7_median_MAD", med, mad, "median + 1.4826xMAD"),
            ("S7_trimmed10_MAD", trim, mad, "10% symmetric trimmed mean + 1.4826xMAD"),
            ("S7_huber_c1.345", hl, hs, "Huber M-estimate (c=1.345) + proposal-2 scale")]:
            # tau_ is a SIGMA estimate; tau_/sqrt(k) is the SE of a MEAN and is
            # not the SE of any of these three location estimators.  PRIMARY =
            # control-level nonparametric bootstrap; CROSSCHK = the correct
            # asymptotic SE; the wider interval is reported.
            # crc32, not the builtin hash(): str hashing is salted per process.
            rng = np.random.default_rng(
                [SEED, DB_OFFSET[db],
                 int(zlib.crc32(lab.encode("utf-8")) % 100000)])
            bidx = rng.integers(0, k, size=(B_PANEL, k))
            bl = np.array([LOCF[lab](loghr[i]) for i in bidx], float)
            b_lo, b_hi = np.percentile(bl, [2.5, 97.5])
            se_boot = float(bl.std(ddof=1))

            if lab == "S7_median_MAD":
                se_an, tq, dfree = _se_median_analytic(loghr, mad)
            elif lab == "S7_trimmed10_MAD":
                se_an, tq, dfree = _se_trim_analytic(loghr)
            else:
                se_an, tq, dfree = _se_huber_analytic(loghr, hl, hs)
            crit = Z if not np.isfinite(tq) else tq
            a_lo, a_hi = mu_ - crit * se_an, mu_ + crit * se_an

            flagA = bool(((np.exp(b_hi) < 1.0) or (np.exp(b_lo) > 1.0)) and
                         ((np.exp(a_hi) < 1.0) or (np.exp(a_lo) > 1.0)))
            se_ = max(se_boot, se_an)
            half = Z * sqrt(ms ** 2 + tau_ ** 2 + se_ ** 2)
            lo, hi = float(np.exp(min(b_lo, a_lo))), float(np.exp(max(b_hi, a_hi)))
            clo, chi = float(np.exp(ml - mu_ - half)), float(np.exp(ml - mu_ + half))
            note = (f"{note}; mu 95% CI = control-level bootstrap percentile "
                    f"(B={B_PANEL}, seed {SEED}) widened to the correct analytic "
                    f"asymptotic SE where that is larger; se_boot={se_boot:.6f}, "
                    f"se_analytic={se_an:.6f}"
                    + (f" (t{dfree} crit {crit:.4f})" if np.isfinite(tq) else "")
                    + f"; se_mu used for calibration = {se_:.6f}; the naive "
                      f"tau/sqrt(k)={tau_ / sqrt(k):.6f} is the SE of a MEAN and "
                      f"is not valid for this estimator; FLAG_A requires both "
                      f"intervals to exclude 1.00")
            s7se.append(dict(scenario=lab, se_boot=se_boot, se_analytic=se_an,
                             se_naive=tau_ / sqrt(k), se_used=se_, crit=crit,
                             df=dfree,
                             boot_lo=float(np.exp(b_lo)), boot_hi=float(np.exp(b_hi)),
                             an_lo=float(np.exp(a_lo)), an_hi=float(np.exp(a_hi))))
            rows.append(row(lab, "S7", db, [],
                            dict(k=k, mu_log=mu_, mu_hr=float(np.exp(mu_)),
                                 mu_ci_low=lo, mu_ci_high=hi, tau=tau_, se_mu=se_,
                                 cal_hr=float(np.exp(ml - mu_)),
                                 cal_ci_low=clo, cal_ci_high=chi,
                                 flag_A_mu_excl_1=flagA,
                                 flag_B_cal_excl_043=bool(clo > BENCH or chi < BENCH)),
                            note))
        X[f"{db}_s7se"] = s7se
        X[f"{db}_norm"] = dict(shapiro_W=float(sw.statistic), shapiro_p=float(sw.pvalue),
                               skew=float(stats.skew(loghr, bias=False)),
                               kurtosis=float(stats.kurtosis(loghr, bias=False)))

        # ---- S8 tau uncertainty
        s2 = float(loghr.var(ddof=1))
        X[f"{db}_tauci"] = dict(
            tau_hat=full["tau"], s_ddof1=sqrt(s2),
            chi2_ci=(sqrt((k - 1) * s2 / stats.chi2.ppf(0.975, k - 1)),
                     sqrt((k - 1) * s2 / stats.chi2.ppf(0.025, k - 1))),
            boot_ci=(float(np.percentile(btau, 2.5)), float(np.percentile(btau, 97.5))))

        # ---- S9 pre-existing scenarios, unified variance
        for lab, base in [("S9_drop5_noninert", NONINERT),
                          ("S9_drop5_noninert_plus_mcp", NONINERT + ["metoclopramide"])]:
            drop = [n for n in base if n in names]
            idx = [j for j in range(k) if names[j] not in drop]
            rows.append(row(lab, "S9", db, drop, scenario(loghr[idx], ml, ms),
                            "pre-existing report scenario recomputed with the "
                            "full-variance calibrated CI"))

    # ---- S5 common panel
    common = [n for n in D["mimic4"]["names"] if n in D["eicu"]["names"]]
    X["common"] = common
    for db in ("mimic4", "eicu"):
        d = D[db]
        idx = [j for j, n in enumerate(d["names"]) if n in common]
        rows.append(row("S5_common_panel", "S5", db,
                        [n for n in d["names"] if n not in common],
                        scenario(d["loghr"][idx], d["main_loghr"], d["main_se"]),
                        f"panel restricted to the {len(common)} controls estimable in "
                        f"BOTH databases"))

    df = pd.DataFrame(rows)[["scenario", "group", "database", "k", "n_dropped", "dropped",
                             "mu_hr", "mu_ci_low", "mu_ci_high", "mu_log", "tau", "se_mu",
                             "cal_hr", "cal_ci_low", "cal_ci_high",
                             "flag_A_mu_excl_1", "flag_B_cal_excl_043", "note"]]
    return D, df, X, gate_log


if __name__ == "__main__":
    D, df, X, gate_log = run()
    print("\n".join(gate_log))
    print(f"\nscenarios = {len(df)}")
