"""CCW48 v2.2 outcome-blind sequential-trials support check (2026-08-04).

Context: the window-end (48 h) recent-initiator CCW support check (script 09)
FAILed in all three databases (recent initiators < 50 at w = 12 h in every
database; stand-in SMD >= 0.10 in mimic4/eicu). Per protocol §15 and spec §15,
sequential trials is promoted to the principal design. This script checks its
feasibility outcome-blind, before any death-effect estimate.

Design checked (dynamic-treatment-regime sequential trials):
  - Decision time points t on the same grid as script 09: 6 h for
    MIMIC-IV/eICU (t = 0, 6, ..., 42), 24 h for MIMIC-III (t = 0, 24).
  - Trial t: eligible = {alive at t, still in the complete continuous ICU
    episode, not yet initiated}. Exposure = initiate a principal-set
    beta-blocker within [t, t + dt) vs not initiate within [t, t + dt).
    Non-initiators who start in [t + dt, 48 h) are counted as n_start_later_48h
    (future censoring under "not initiate"); they are re-evaluated in later
    trials. No future information enters any risk set.
  - Per-trial propensity P(start in [t, t+dt) | X): L2 logistic (C = 100,
    lbfgs, max_iter 3000), StandardScaler, clip [0.005, 0.995].
  - IPTW weights: initiators 1/PS, non-initiators 1/(1-PS); ESS for the
    initiation arm; two-group SMD (initiators vs non-initiators), unweighted
    and IPTW-weighted, non-initiator SD in the denominator (Webster-Clark
    05a structure with the control group as reference).
  - Prespecified thresholds: min_at_risk 100, min_started 10,
    min_not_started 50, IPTW-weighted max SMD < 0.10, near-deterministic
    propensity < 1%, IPTW weight p99 <= 20, ESS fraction >= 0.30.

Outcome-blind: no death RD/RR/HR anywhere. Deaths enter only through the
alive-at-t risk-set definition.
"""
from __future__ import annotations
import sys
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2")
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
GRACE_H = 48.0
PS_CLIP = (0.005, 0.995)
THRESHOLDS = {
    "min_at_risk": 100,
    "min_started": 10,
    "min_not_started": 50,
    "max_smd": 0.10,
    "near_deterministic": 0.01,
    "max_iptw_weight_p99": 20.0,
    "min_ess_fraction": 0.30,
}

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CONT_VARS = ["base_gcs", "base_hr", "base_map", "comorbidity_count"]
MISS_VARS = ["base_gcs__miss", "base_hr__miss", "base_map__miss"]
BIN_VARS = [
    "male", "htn", "afib", "ihd", "chf", "diabetes", "renal", "chronic_pulm",
    "cancer", "dementia", "tbi_hemorrhage", "tbi_concussion", "tbi_other_code",
    "baseline_vasopressor", "baseline_sedative", "baseline_mechvent",
    "baseline_icp_monitor",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cohort(d: pd.DataFrame, db: str) -> pd.DataFrame:
    d = d[d["prevalent"].eq(0)].copy()
    if "same_day_anybb" in d.columns:
        d = d[d["same_day_anybb"].ne(True)]  # NaN kept: no same-day ambiguity
    age_col = "age_num" if (db == "eicu" or "age" not in d.columns) else "age"
    d["_age"] = d[age_col]
    for v in MISS_VARS:
        if v not in d.columns:
            base = v.replace("__miss", "")
            d[v] = d[base].isna().astype(int)
    for v in CONT_VARS:
        if v in d.columns:
            d[v] = pd.to_numeric(d[v], errors="coerce").fillna(0.0)
    for v in BIN_VARS:
        if v in d.columns:
            d[v] = d[v].fillna(0).astype(int)
    return d


def _x_matrix(d: pd.DataFrame) -> pd.DataFrame:
    cols = ["_age"] + [v for v in CONT_VARS + MISS_VARS + BIN_VARS if v in d.columns]
    return d[cols].reset_index(drop=True)


def _logit_prob(X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """L2 logistic with C=100, lbfgs; clip to PS_CLIP. Drops constant columns
    and standardizes the design matrix (predictions only - no coefficients used)."""
    X = X.copy()
    for c in X.columns:
        if X[c].nunique() <= 1:
            X[c] = 0.0
    X = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)
    m = LogisticRegression(C=100.0, max_iter=3000, solver="lbfgs")
    m.fit(X, y)
    return np.clip(m.predict_proba(X)[:, 1], PS_CLIP[0], PS_CLIP[1])


def _smd_table(recent: pd.DataFrame, overall: pd.DataFrame) -> dict:
    """SMD of group A (recent) vs group B (overall = reference); the reference
    group's weighted SD is the denominator (Webster-Clark 05a structure).
    recent/overall carry columns: variable, value, weight, kind."""
    out = {}
    for col in recent["variable"].unique():
        r = recent[recent["variable"] == col]
        o = overall[overall["variable"] == col]
        w1 = r["weight"]; w0 = o["weight"]
        if r["kind"].iloc[0] == "cont":
            m1 = np.average(r["value"], weights=w1)
            mo = np.average(o["value"], weights=w0)
            sdo = np.sqrt(np.sum(w0 * (o["value"] - mo) ** 2) / w0.sum())
            smd = (m1 - mo) / sdo if sdo > 0 else np.nan
        else:
            p1 = np.average(r["value"], weights=w1)
            po = np.average(o["value"], weights=w0)
            denom = np.sqrt((p1 * (1 - p1) + po * (1 - po)) / 2)
            smd = (p1 - po) / denom if denom > 0 else np.nan
        out[col] = round(float(smd), 4)
    return out


def _died_before(d: pd.DataFrame, db: str, t: float) -> pd.Series:
    if db == "eicu":
        return d["hosp_death"].eq(1) & d["death_h"].notna() & d["death_h"].lt(t)
    return d["death_h"].notna() & d["death_h"].lt(t)


def _trial_support(d: pd.DataFrame, db: str, t: float, dt: float) -> dict:
    t_next = t + dt
    died_lt_t = _died_before(d, db, t)
    at_risk = ((~died_lt_t) & (d["init_h"].isna() | d["init_h"].ge(t))
               & d["episode_end_h"].gt(t))
    started = at_risk & d["init_h"].notna() & d["init_h"].ge(t) & d["init_h"].lt(t_next)
    not_started = at_risk & ~started
    start_later = (not_started & d["init_h"].notna() & d["init_h"].ge(t_next)
                   & d["init_h"].lt(GRACE_H))
    n_ar, n_s, n_ns = int(at_risk.sum()), int(started.sum()), int(not_started.sum())

    trial = {"t_h": round(t, 4), "dt_h": dt,
             "n_at_risk": n_ar, "n_started": n_s, "n_not_started": n_ns,
             "n_start_later_48h": int(start_later.sum()),
             "start_rate": round(n_s / n_ar, 4) if n_ar else None}

    if (n_ar < THRESHOLDS["min_at_risk"] or n_s < THRESHOLDS["min_started"]
            or n_ns < THRESHOLDS["min_not_started"]):
        trial["propensity"] = {"fitted": False, "reason": "insufficient trial size"}
        trial["iptw"] = {"weight_quantiles": None, "ess": None, "ess_fraction": None}
        trial["smd_unweighted"] = None
        trial["smd_iptw_weighted"] = None
        trial["detail_smd_ge_0.10"] = {}
        trial["pass_fail"] = {
            "at_risk_ge_100": n_ar >= THRESHOLDS["min_at_risk"],
            "started_ge_10": n_s >= THRESHOLDS["min_started"],
            "not_started_ge_50": n_ns >= THRESHOLDS["min_not_started"],
            "iptw_weighted_smd_lt_0.10": False,
            "near_deterministic_lt_1pct": False,
            "iptw_weight_p99_le_20": False,
            "ess_fraction_ge_0.30": False,
        }
        trial["overall"] = "FAIL"
        return trial

    X = _x_matrix(d.loc[at_risk])
    y_mask = started.loc[at_risk].values  # boolean mask, aligned to X rows
    ps = _logit_prob(X, y_mask.astype(int))
    w_s = (1.0 / ps)[y_mask]
    w_n = (1.0 / (1.0 - ps))[~y_mask]

    ess = (w_s.sum() ** 2) / (w_s ** 2).sum()
    ess_frac = ess / len(w_s)

    idx_s = d.index[started]
    idx_n = d.index[not_started]
    parts_s, parts_n = [], []
    for var in CONT_VARS + MISS_VARS + BIN_VARS:
        if var not in d.columns:
            continue
        kind = "cont" if var in CONT_VARS else "bin"
        parts_s.append(pd.DataFrame({"variable": var,
                                     "value": d.loc[idx_s, var].astype(float),
                                     "weight": w_s, "kind": kind}))
        parts_n.append(pd.DataFrame({"variable": var,
                                     "value": d.loc[idx_n, var].astype(float),
                                     "weight": w_n, "kind": kind}))
    s_df = pd.concat(parts_s, ignore_index=True)
    n_df = pd.concat(parts_n, ignore_index=True)
    smd_u = _smd_table(s_df.assign(weight=1.0), n_df.assign(weight=1.0))
    smd_w = _smd_table(s_df, n_df)

    near_det = float((ps < 0.01).mean()) + float((ps > 0.99).mean())
    wq = [round(float(v), 4) for v in np.quantile(w_s, [0, 0.01, 0.5, 0.99, 1])]
    max_smd_w = max(smd_w.values(), default=np.nan)

    pf = {
        "at_risk_ge_100": bool(n_ar >= THRESHOLDS["min_at_risk"]),
        "started_ge_10": bool(n_s >= THRESHOLDS["min_started"]),
        "not_started_ge_50": bool(n_ns >= THRESHOLDS["min_not_started"]),
        "iptw_weighted_smd_lt_0.10": bool(max_smd_w < THRESHOLDS["max_smd"]),
        "near_deterministic_lt_1pct": bool(near_det < THRESHOLDS["near_deterministic"]),
        "iptw_weight_p99_le_20": bool(wq[3] <= THRESHOLDS["max_iptw_weight_p99"]),
        "ess_fraction_ge_0.30": bool(ess_frac >= THRESHOLDS["min_ess_fraction"]),
    }
    trial["propensity"] = {
        "fitted": True,
        "p01": round(float(np.quantile(ps, 0.01)), 4),
        "p05": round(float(np.quantile(ps, 0.05)), 4),
        "median": round(float(np.median(ps)), 4),
        "p95": round(float(np.quantile(ps, 0.95)), 4),
        "p99": round(float(np.quantile(ps, 0.99)), 4),
        "near_deterministic": round(near_det, 5),
    }
    trial["iptw"] = {
        "weight_quantiles": {"0": wq[0], "0.01": wq[1], "0.5": wq[2],
                             "0.99": wq[3], "1": wq[4]},
        "ess": round(float(ess), 1),
        "ess_fraction": round(float(ess_frac), 4),
    }
    trial["smd_unweighted"] = round(float(max(smd_u.values(), default=np.nan)), 4)
    trial["smd_iptw_weighted"] = round(float(max_smd_w), 4)
    trial["detail_smd_ge_0.10"] = {k: v for k, v in smd_w.items() if abs(v) >= 0.10}
    trial["pass_fail"] = pf
    trial["overall"] = "PASS" if all(pf.values()) else "FAIL"
    return trial


def analyze(db: str, d: pd.DataFrame) -> dict:
    d = _cohort(d, db)
    dt = 24.0 if db == "mimic3" else 6.0
    trials = []
    t = 0.0
    while t < GRACE_H:
        trials.append(_trial_support(d, db, t, dt))
        t += dt
    return {
        "database": db,
        "analysis_n": int(len(d)),
        "decision_dt_h": dt,
        "trials": trials,
        "overall": "PASS" if all(x["overall"] == "PASS" for x in trials) else "FAIL",
    }


def render_report(payload: dict) -> str:
    L = []
    ap = L.append
    ap("# CCW48 v2.2 sequential-trials support check (outcome-blind)")
    ap("")
    ap("**Report version:** v2.2 sequential-trials support v1")
    ap("**Date:** 2026-08-04")
    ap("**Status:** outcome-blind technical report. Contains **no** death RD/RR/HR. Feasibility input for the v2.2 principal-design gate after the sequential-trials promotion rule (protocol §15, spec §15).")
    ap("**Scripts:** `scripts/10_sequential_trials_support.py`, `scripts/02c_build_continuous_icu_episodes.py`")
    ap("**JSON:** `results/10_sequential_trials_support_v2.2.json`")
    ap("**Inputs:** `cache/{db}_analysis_v2.2.parquet` (02c output)")
    ap("")
    ap("## 1. Purpose")
    ap("")
    ap("Script 09 (window-end recent-initiator CCW support) FAILed in all three databases. Per the prespecified promotion rule, sequential trials becomes the principal design; this script verifies its feasibility outcome-blind, using the same risk-set definition (no future information) and the same decision grid as script 09.")
    ap("")
    ap("## 2. Design checked")
    ap("")
    ap("- Trial t: eligible = {alive at t, still in the complete continuous ICU episode, not yet initiated}.")
    ap("- Exposure: initiate a principal-set beta-blocker within [t, t+dt) vs not initiate within [t, t+dt); dt = 6 h for MIMIC-IV/eICU (t = 0, 6, ..., 42), dt = 24 h for MIMIC-III (t = 0, 24).")
    ap("- Non-initiators in [t, t+dt) who start later within 48 h are re-evaluated in later trials; they are counted as `n_start_later_48h` (quantifies future censoring under the not-initiate arm).")
    ap("- Per-trial propensity P(start | X): L2 logistic (C=100, lbfgs, max_iter 3000), standardized, clipped to [0.005, 0.995].")
    ap("- IPTW weights: initiators 1/PS, non-initiators 1/(1-PS); ESS for the initiation arm; two-group SMD with the non-initiator SD in the denominator (unweighted and IPTW-weighted).")
    ap("")
    ap("Prespecified thresholds (effect-direction-independent): min at-risk 100, min started 10, min not-started 50, IPTW-weighted max SMD < 0.10, near-deterministic propensity < 1%, IPTW weight p99 <= 20, ESS fraction >= 0.30.")
    ap("")
    for db in payload["databases"]:
        x = payload["databases"][db]
        ap(f"## 3.{['mimic4', 'eicu', 'mimic3'].index(db) + 1}. {db} - trial risk sets and exposure counts")
        ap("")
        ap("| t (h) | At risk | Started in [t, t+dt) | Not started | Start later within 48 h | Start rate |")
        ap("|---|---:|---:|---:|---:|---:|")
        for tr in x["trials"]:
            ap(f"| {tr['t_h']:g} | {tr['n_at_risk']:,} | {tr['n_started']} | {tr['n_not_started']:,} | {tr['n_start_later_48h']} | {tr['start_rate']:.4f} |")
        ap("")
        ap(f"### 3.{['mimic4', 'eicu', 'mimic3'].index(db) + 1}.1 Per-trial propensity, weights and ESS (initiation arm)")
        ap("")
        ap("| t (h) | PS p01 / p05 / median / p95 / p99 | Near-det. | IPTW p99 | IPTW max | ESS | ESS frac. |")
        ap("|---|---:|---:|---:|---:|---:|---:|")
        for tr in x["trials"]:
            p = tr["propensity"]; w = tr["iptw"]
            if not p["fitted"]:
                ap(f"| {tr['t_h']:g} | not fitted ({p['reason']}) | - | - | - | - | - |")
            else:
                q = w["weight_quantiles"]
                ap(f"| {tr['t_h']:g} | {p['p01']} / {p['p05']} / {p['median']} / {p['p95']} / {p['p99']} | {p['near_deterministic']:.4f} | {q['0.99']} | {q['1']} | {w['ess']} | {w['ess_fraction']} |")
        ap("")
        ap(f"### 3.{['mimic4', 'eicu', 'mimic3'].index(db) + 1}.2 Balance: initiators vs non-initiators (max SMD across principal covariates)")
        ap("")
        ap("| t (h) | SMD unweighted | SMD IPTW-weighted | Covariates with weighted SMD >= 0.10 |")
        ap("|---|---:|---:|---|")
        for tr in x["trials"]:
            det = tr["detail_smd_ge_0.10"]
            det_str = "; ".join(f"{k}={v}" for k, v in det.items()) if det else "-"
            ap(f"| {tr['t_h']:g} | {tr['smd_unweighted']} | {tr['smd_iptw_weighted']} | {det_str} |")
        ap("")
        ap(f"### 3.{['mimic4', 'eicu', 'mimic3'].index(db) + 1}.3 PASS/FAIL")
        ap("")
        ap("| Check | " + " | ".join(f"t={tr['t_h']:g}" for tr in x["trials"]) + " |")
        ap("|---" * (1 + len(x["trials"])) + "|")
        checks = [
            ("at_risk_ge_100", "At risk >= 100"),
            ("started_ge_10", "Started >= 10"),
            ("not_started_ge_50", "Not started >= 50"),
            ("iptw_weighted_smd_lt_0.10", "IPTW-weighted SMD < 0.10"),
            ("near_deterministic_lt_1pct", "Near-deterministic PS < 1%"),
            ("iptw_weight_p99_le_20", "IPTW weight p99 <= 20"),
            ("ess_fraction_ge_0.30", "ESS fraction >= 0.30"),
        ]
        for key, label in checks:
            cells = [("PASS" if tr["pass_fail"][key] else "FAIL") for tr in x["trials"]]
            ap(f"| {label} | " + " | ".join(cells) + " |")
        ap("| **Trial overall** | " + " | ".join(tr["overall"] for tr in x["trials"]) + " |")
        ap("")
        ap(f"**Database overall: {x['overall']}**")
        ap("")
    ap("## 4. Decision rule")
    ap("")
    ap("Prespecified: sequential trials is feasible as the principal design only if every trial passes every check; a FAIL anywhere flags the affected trial(s) for restricted reporting (e.g., early trials as primary, later trials as supportive, or a shorter decision grid). This decision is fixed before any effect estimate and is not informed by any death outcome.")
    ap("")
    ap("## 5. Reproducibility")
    ap("")
    ap(f"- `10_sequential_trials_support.py` SHA-256: `{payload['scripts']['10']}`")
    ap(f"- `02c_build_continuous_icu_episodes.py` SHA-256: `{payload['scripts']['02c']}`")
    ap(f"- JSON: `results/10_sequential_trials_support_v2.2.json`")
    return "\n".join(L)


def main() -> None:
    payload = {"analysis_version": "ccw48_v2.2_sequential_trials_support_check_v1",
               "grace_h": GRACE_H, "thresholds": THRESHOLDS, "databases": {}}
    for db in ("mimic4", "eicu", "mimic3"):
        d = pd.read_parquet(CACHE / f"{db}_analysis_v2.2.parquet")
        payload["databases"][db] = analyze(db, d)
        x = payload["databases"][db]
        fails = sum(1 for tr in x["trials"] if tr["overall"] == "FAIL")
        print(f"DONE={db} n={x['analysis_n']} trials={len(x['trials'])} "
              f"fail_trials={fails} overall={x['overall']}")
    payload["scripts"] = {"10": _sha256(Path(__file__)),
                          "02c": _sha256(ROOT / "scripts" / "02c_build_continuous_icu_episodes.py")}
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "10_sequential_trials_support_v2.2.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    md = render_report(payload)
    with open(RESULTS / "CCW48_SEQUENTIAL_TRIALS_SUPPORT_v2.2.md", "w", encoding="utf-8") as f:
        f.write(md)
    print("SEQUENTIAL_TRIALS_SUPPORT_OK")


if __name__ == "__main__":
    main()
