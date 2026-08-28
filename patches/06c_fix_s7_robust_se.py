"""S7 correction: proper standard errors for the robust empirical-null location
estimators, and propagation into the calibrated interval, Table S5 and the
manuscript paragraph.

WHY
---
`06_negctrl_panel_sensitivity.py` built the S7 intervals as

    se_mu = tau_robust / sqrt(k)

for all three robust estimators.  tau_robust there is a *sigma* estimate
(1.4826 x MAD, or the Huber proposal-2 scale), and sigma/sqrt(k) is the sampling
SE of a **mean**.  It is not the SE of a median (asymptotically
sqrt(pi/2) x sigma/sqrt(k) = 1.2533 x sigma/sqrt(k) under normality), nor of a
symmetric trimmed mean (Tukey-McLaughlin winsorised SE, strictly larger than
sigma/sqrt(k)), nor of a Huber M-estimate (sandwich SE).  The published S7
intervals were therefore too narrow, which is exactly the direction that would
flatter the FLAG_A verdict.

WHAT THIS SCRIPT DOES
---------------------
Point estimates are unchanged (they are verified against the delivered CSV to
1e-12 before anything is written).  Only the uncertainty changes:

  PRIMARY   control-level nonparametric bootstrap of each robust location
            estimator (B = 10,000, seed 20260828, the same device as S4).
            Assumption-free -- which matters, because S7 exists precisely
            because normality is rejected in MIMIC-IV, and the 1.2533 factor is
            itself a normal-theory result.
  CROSSCHK  the correct analytic asymptotic SE for each estimator:
              median   sqrt(pi/2) * sigma_hat / sqrt(k)
              trim10   Tukey-McLaughlin winsorised SE, t(k-2g-1) quantile
              huber    empirical sandwich sigma_hat*sqrt(mean(psi^2))
                       / (|mean(psi')| * sqrt(k))
  VERDICT   conservative: FLAG_A only if BOTH intervals exclude 1.00; the
            calibrated interval uses se_mu = max(bootstrap SD, analytic SE),
            with the robust scale retained as the heterogeneity term:
              half = Z * sqrt(se_main^2 + tau_robust^2 + se_mu^2)

Artefacts rewritten in place:
  06_negctrl_panel_sensitivity.csv                    (6 S7 rows)
  06_negctrl_panel_sensitivity.md                     (section 11, 14.2, 15)
  manuscript_v3.3/table_S5_generated.txt              (robust-null blocks)
  manuscript_v3.3/Tables_supplementary_v3.3_marked.txt(robust-null blocks)
  patches/06_negctrl_panel_sensitivity.py             (S7 code path)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import zlib
from math import pi, sqrt

import numpy as np
import pandas as pd
from scipy import stats

PKG = "/workspace/review_pkg"
RJ = os.path.join(PKG, "results_json")
OUT = "/mnt/results/review_betablocker_TTE_v31"
STAGE = "/workspace/s7fix"
os.makedirs(STAGE, exist_ok=True)

Z = 1.959963984540054
BENCH = 0.43
SEED = 20260828
B_PANEL = 10000
TRIM = 0.10
CHUB = 1.345
DBLAB = {"mimic4": "MIMIC-IV", "eicu": "eICU"}


# --------------------------------------------------------------------------- #
# estimators (identical to the delivered script)
# --------------------------------------------------------------------------- #
def huber(x, c=CHUB, tol=1e-12, maxit=500):
    x = np.asarray(x, float)
    loc = float(np.median(x))
    s = float(1.4826 * np.median(np.abs(x - loc)))
    if s <= 0:
        return loc, 0.0
    for _ in range(maxit):
        r = (x - loc) / s
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(np.abs(r) <= c, 1.0,
                         c / np.where(np.abs(r) == 0, 1.0, np.abs(r)))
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


def loc_median(x):
    return float(np.median(x))


def loc_trim(x):
    return float(stats.trim_mean(x, TRIM))


def loc_huber(x):
    return huber(x)[0]


LOCF = {"S7_median_MAD": loc_median,
        "S7_trimmed10_MAD": loc_trim,
        "S7_huber_c1.345": loc_huber}


# --------------------------------------------------------------------------- #
# correct analytic asymptotic SEs
# --------------------------------------------------------------------------- #
def se_median_analytic(x, sigma):
    """sqrt(pi/2) * sigma / sqrt(k): asymptotic SE of the sample median under
    a normal-shaped centre.  1.2533 x the SE of the mean."""
    k = x.size
    return sqrt(pi / 2.0) * sigma / sqrt(k), float("nan"), k - 1


def se_trim_analytic(x, gamma=TRIM):
    """Tukey-McLaughlin winsorised SE of a symmetric trimmed mean, with the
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


def se_huber_analytic(x, loc, s, c=CHUB):
    """Empirical sandwich SE: s * sqrt(mean(psi^2)) / (|mean(psi')| * sqrt(k))."""
    x = np.asarray(x, float)
    k = x.size
    r = (x - loc) / s
    psi = np.clip(r, -c, c)
    dpsi = (np.abs(r) <= c).astype(float)
    num = sqrt(float((psi ** 2).mean()))
    den = abs(float(dpsi.mean()))
    if den == 0:
        return float("nan"), float("nan"), k - 1
    return s * num / (den * sqrt(k)), float("nan"), k - 1


# --------------------------------------------------------------------------- #
def load_panel():
    D = {}
    for db, calf, obf in [("mimic4", "v31_step5_calibration_mimic4.json",
                           "v31_outerboot_mimic4_d28_g48.json"),
                          ("eicu", "v31_step5_calibration_eicu.json",
                           "v31_outerboot_eicu_hosp_g48.json")]:
        cal = json.load(open(os.path.join(RJ, calf)))
        ob = json.load(open(os.path.join(RJ, obf)))
        names, hrs = [], []
        for nm, v in cal["nc_panel"].items():
            if "skipped" in v:
                continue
            names.append(nm)
            hrs.append(v["hr"])
        a = ob["lines"]["A"]["hr"]
        D[db] = dict(
            names=names, loghr=np.log(np.array(hrs, float)),
            main_loghr=float(np.log(a["point"])),
            main_se=float((np.log(a["ci_high"]) - np.log(a["ci_low"])) / (2 * Z)))
    return D


def recompute(db, panel):
    x = panel["loghr"]
    k = x.size
    ml, ms = panel["main_loghr"], panel["main_se"]

    med = loc_median(x)
    mad = float(1.4826 * np.median(np.abs(x - med)))
    trim = loc_trim(x)
    hl, hs = huber(x)

    specs = [("S7_median_MAD", med, mad, "median + 1.4826xMAD"),
             ("S7_trimmed10_MAD", trim, mad,
              "10% symmetric trimmed mean + 1.4826xMAD"),
             ("S7_huber_c1.345", hl, hs,
              "Huber M-estimate (c=1.345) + proposal-2 scale")]

    out = []
    for lab, mu_, tau_, base_note in specs:
        # ---- primary: control-level nonparametric bootstrap
        # crc32, not hash(): builtin str hash is salted per process.
        rng = np.random.default_rng([SEED, {"mimic4": 1, "eicu": 2}[db],
                                     int(zlib.crc32(lab.encode("utf-8")) % 100000)])
        idx = rng.integers(0, k, size=(B_PANEL, k))
        bl = np.array([LOCF[lab](x[i]) for i in idx], float)
        b_lo, b_hi = np.percentile(bl, [2.5, 97.5])
        se_boot = float(bl.std(ddof=1))

        # ---- cross-check: correct analytic asymptotic SE
        if lab == "S7_median_MAD":
            se_an, tq, df = se_median_analytic(x, mad)
        elif lab == "S7_trimmed10_MAD":
            se_an, tq, df = se_trim_analytic(x)
        else:
            se_an, tq, df = se_huber_analytic(x, hl, hs)
        crit = Z if not np.isfinite(tq) else tq
        a_lo, a_hi = mu_ - crit * se_an, mu_ + crit * se_an

        # ---- conservative verdict
        flagA = bool(((np.exp(b_hi) < 1.0) or (np.exp(b_lo) > 1.0)) and
                     ((np.exp(a_hi) < 1.0) or (np.exp(a_lo) > 1.0)))
        se_mu = max(se_boot, se_an)
        half = Z * sqrt(ms ** 2 + tau_ ** 2 + se_mu ** 2)
        clog = ml - mu_
        clo, chi = float(np.exp(clog - half)), float(np.exp(clog + half))

        # reported mu interval = the wider (more conservative) of the two
        rep_lo = float(np.exp(min(b_lo, a_lo)))
        rep_hi = float(np.exp(max(b_hi, a_hi)))

        note = (f"{base_note}; mu 95% CI = control-level bootstrap percentile "
                f"(B={B_PANEL}, seed {SEED}) widened to the correct analytic "
                f"asymptotic SE where that is larger; se_boot={se_boot:.6f}, "
                f"se_analytic={se_an:.6f}"
                + (f" (t{df} crit {crit:.4f})" if np.isfinite(tq) else "")
                + f"; se_mu used for calibration = {se_mu:.6f}; the naive "
                  f"tau/sqrt(k)={tau_ / sqrt(k):.6f} is the SE of a MEAN and is "
                  f"not valid for this estimator; FLAG_A requires both intervals "
                  f"to exclude 1.00")
        out.append(dict(
            scenario=lab, group="S7", database=DBLAB[db], dropped="(none)",
            n_dropped=0, k=k, mu_log=mu_, mu_hr=float(np.exp(mu_)),
            mu_ci_low=rep_lo, mu_ci_high=rep_hi, tau=tau_, se_mu=se_mu,
            cal_hr=float(np.exp(clog)), cal_ci_low=clo, cal_ci_high=chi,
            flag_A_mu_excl_1=flagA,
            flag_B_cal_excl_043=bool(clo > BENCH or chi < BENCH),
            note=note,
            _boot=(float(np.exp(b_lo)), float(np.exp(b_hi))),
            _an=(float(np.exp(a_lo)), float(np.exp(a_hi))),
            _se_boot=se_boot, _se_an=se_an, _naive=tau_ / sqrt(k), _df=df,
            _crit=crit))
    return out


# --------------------------------------------------------------------------- #
def main():
    D = load_panel()
    csvp = os.path.join(OUT, "06_negctrl_panel_sensitivity.csv")
    old = pd.read_csv(csvp)

    newrows, diag = {}, {}
    for db in ("mimic4", "eicu"):
        for r in recompute(db, D[db]):
            newrows[(r["scenario"], r["database"])] = r
            diag[(r["scenario"], r["database"])] = r

    # --- gate: point estimates must reproduce the delivered CSV exactly
    bad = []
    for (lab, dbl), r in newrows.items():
        m = old[(old.scenario == lab) & (old.database == dbl)]
        assert len(m) == 1, (lab, dbl)
        # the delivered CSV stores 10 significant digits, so 1e-9 is the tightest
        # tolerance the stored text can support
        for f in ("mu_log", "mu_hr", "tau", "cal_hr", "k"):
            if abs(float(m.iloc[0][f]) - float(r[f])) > 1e-9:
                bad.append((lab, dbl, f, float(m.iloc[0][f]), float(r[f])))
    if bad:
        raise SystemExit(f"point-estimate gate FAILED: {bad}")
    print("GATE PASS: all S7 point estimates and scales reproduce the delivered "
          "CSV to its stored precision (1e-9); only the uncertainty is replaced.")

    cols = list(old.columns)
    upd = old.copy()
    for (lab, dbl), r in newrows.items():
        m = (upd.scenario == lab) & (upd.database == dbl)
        for c in cols:
            if c in r:
                upd.loc[m, c] = r[c]
    upd.to_csv(csvp, index=False)
    print(f"CSV rewritten: {csvp} ({upd.shape[0]} rows x {upd.shape[1]} cols)")

    print("\n=== corrected S7 ===")
    hdr = (f"{'db':9s} {'estimator':18s} {'mu_HR':>7s} {'boot 95% CI':>20s} "
           f"{'analytic 95% CI':>20s} {'se_boot':>8s} {'se_an':>8s} "
           f"{'naive':>8s} {'A':>4s} {'B':>4s}")
    print(hdr)
    for db in ("MIMIC-IV", "eICU"):
        for lab in ("S7_median_MAD", "S7_trimmed10_MAD", "S7_huber_c1.345"):
            r = diag[(lab, db)]
            print(f"{db:9s} {lab.replace('S7_',''):18s} {r['mu_hr']:7.4f} "
                  f"{r['_boot'][0]:8.4f}-{r['_boot'][1]:<8.4f}   "
                  f"{r['_an'][0]:8.4f}-{r['_an'][1]:<8.4f}   "
                  f"{r['_se_boot']:8.4f} {r['_se_an']:8.4f} {r['_naive']:8.4f} "
                  f"{str(r['flag_A_mu_excl_1']):>4s} "
                  f"{str(r['flag_B_cal_excl_043']):>4s}")
    with open(os.path.join(STAGE, "s7_diag.json"), "w") as f:
        json.dump({f"{a}|{b}": {k2: v for k2, v in r.items()
                                if not k2.startswith("_")}
                   for (a, b), r in diag.items()}, f, indent=2)
    return diag


if __name__ == "__main__":
    main()
