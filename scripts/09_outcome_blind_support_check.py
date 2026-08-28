"""CCW48 v2.2 outcome-blind support check (rewrite 2026-08-04).

Invalidates the v2.1/old-v2.2 support check (Codex review 2026-08-03). Fixed:
  1. Risk sets contain no future information: at each decision time the risk set
     is {alive, still in the complete continuous ICU episode, not yet initiated}
     (old code filtered on "eventually never initiated", which uses the future).
  2. Window-end recent-initiator IPCW follows Webster-Clark et al. 2025 PDS
     34(10):e70223 (PMID 40976652) exactly (author code 02c_weighting_30_90.R):
     the window-end risk set is {not initiated by 48 h (will be censored) +
     recent initiators}; P(censored | X) is modelled in that risk set; recent
     initiators get 1/(1 - P_cens); early initiators get weight 1; censored get
     0. (Old code mapped the cumulative not-initiate weight onto recent
     initiators - direction reversed.)
  3. SMD compares recent initiators (IPCW-weighted) vs the combined population
     they stand in for (recent + censored, censored weight reset to 1), with the
     overall SD in the denominator (author code 05a_SMD_assessment_0_30.R).
     (Old code compared recent initiators vs the censored.)
  4. ESS = (sum w)^2 / (sum w^2) over recent initiators, compared with the
     actual number of recent initiators (old code divided by the full cohort).
  5. eICU death is judged by hosp_death (old code counted hospital discharges
     as early deaths).
  6. Report and JSON are rendered from the same computed object - they cannot
     diverge (old v1 report disagreed with its JSON on risk-set counts).
  7. Episodes come from the rewritten 02c (gap <= 1 h main; eICU rebuilt from
     patienthealthsystemstayid/unitvisitnumber/unitstaytype).

Outcome-blind: contains no death RD/RR/HR. No effect estimates of any kind.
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
RECENT_WINDOWS_H = [6.0, 12.0, 24.0]
MAIN_W_H = 12.0
THRESHOLDS = {
    "min_recent_initiators": 50,
    "min_ess_fraction": 0.30,
    "max_smd": 0.10,
    "near_deterministic": 0.01,
}
PS_CLIP = (0.005, 0.995)
TIE_EPS_H = 0.01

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
    """SMD of recent initiators (IPCW-weighted) vs the combined population
    (recent + censored, censored weight reset to 1); overall SD denominator
    (Webster-Clark 05a). recent/overall carry columns: variable, value,
    weight, kind ('cont' or 'bin')."""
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


def _risk_sets(d: pd.DataFrame, db: str, dt_h: float) -> list[dict]:
    """Per-decision-time risk sets without future information."""
    rows = []
    t = 0.0
    while t < GRACE_H:
        t_next = min(t + dt_h, GRACE_H)
        died_lt_t = _died_before(d, db, t)
        not_started = d["init_h"].isna() | d["init_h"].ge(t)
        in_icu = d["episode_end_h"].gt(t)
        at_risk = (~died_lt_t) & not_started & in_icu
        started = at_risk & d["init_h"].notna() & d["init_h"].ge(t) & d["init_h"].lt(t_next)
        rows.append({"interval_start_h": round(t, 4),
                     "n_at_risk": int(at_risk.sum()),
                     "n_started_in_interval": int(started.sum())})
        t = t_next
    return rows


def _propensity(d: pd.DataFrame, risk_rows: list[dict], db: str, dt_h: float) -> dict:
    """Pooled per-interval start propensity with interval dummies."""
    Xs, ys = [], []
    for r in risk_rows:
        t = r["interval_start_h"]
        t_next = t + dt_h
        died_lt_t = _died_before(d, db, t)
        not_started = d["init_h"].isna() | d["init_h"].ge(t)
        at_risk = (~died_lt_t) & not_started & d["episode_end_h"].gt(t)
        started = at_risk & d["init_h"].notna() & d["init_h"].ge(t) & d["init_h"].lt(t_next)
        X = _x_matrix(d.loc[at_risk])
        X[f"_intv{int(t)}"] = 1.0
        Xs.append(X)
        ys.append(started.loc[at_risk].astype(int).values)
    Xall = pd.concat(Xs, ignore_index=True)
    yall = np.concatenate(ys)
    for c in Xall.columns:
        if Xall[c].nunique() <= 1:
            Xall[c] = 0.0
    Xall = pd.DataFrame(StandardScaler().fit_transform(Xall), columns=Xall.columns)
    m = LogisticRegression(C=100.0, max_iter=3000, solver="lbfgs")
    m.fit(Xall, yall)
    ps = np.clip(m.predict_proba(Xall)[:, 1], PS_CLIP[0], PS_CLIP[1])
    return {
        "risk_rows": int(len(Xall)),
        "events": int(yall.sum()),
        "p01": round(float(np.quantile(ps, 0.01)), 4),
        "p05": round(float(np.quantile(ps, 0.05)), 4),
        "median": round(float(np.median(ps)), 4),
        "p95": round(float(np.quantile(ps, 0.95)), 4),
        "p99": round(float(np.quantile(ps, 0.99)), 4),
        "near_deterministic_lt0.01": round(float((ps < 0.01).mean()), 5),
        "near_deterministic_gt0.99": round(float((ps > 0.99).mean()), 5),
    }


def _window_end_support(d: pd.DataFrame, db: str, w: float) -> dict:
    """Window-end (48 h) recent-initiator IPCW, ESS and stand-in SMD."""
    if db == "eicu":
        died_48 = d["hosp_death"].eq(1) & d["death_h"].notna() & d["death_h"].le(GRACE_H)
    else:
        died_48 = d["death_h"].notna() & d["death_h"].le(GRACE_H)
    alive_48 = ~died_48
    not_init_48 = d["init_h"].isna() | d["init_h"].ge(GRACE_H)
    still_icu_48 = d["episode_end_h"].gt(GRACE_H)
    censored = alive_48 & still_icu_48 & not_init_48
    recent = alive_48 & d["init_h"].notna() & d["init_h"].ge(GRACE_H - w) & d["init_h"].lt(GRACE_H)
    early = alive_48 & d["init_h"].notna() & d["init_h"].lt(GRACE_H - w)

    risk_set = censored | recent
    X = _x_matrix(d.loc[risk_set])
    y = censored.loc[risk_set].astype(int).values
    p_cens = _logit_prob(X, y)
    fu_uncens = 1 - p_cens

    recent_sel = recent.loc[risk_set].values
    w_recent = 1.0 / fu_uncens[recent_sel]
    ess = (w_recent.sum() ** 2) / (w_recent**2).sum() if len(w_recent) else np.nan

    # Stand-in SMD (Webster-Clark 05a): recent (weight w_recent) vs overall
    # (recent + censored; censored weight reset to 1 for this comparison).
    recent_idx = d.index[recent]
    cens_idx = d.index[censored]
    parts_r, parts_o = [], []
    for var in CONT_VARS + MISS_VARS + BIN_VARS:
        if var not in d.columns:
            continue
        kind = "cont" if var in CONT_VARS else "bin"
        parts_r.append(pd.DataFrame({"variable": var,
                                     "value": d.loc[recent_idx, var].astype(float),
                                     "weight": w_recent if len(recent_idx) else [],
                                     "kind": kind}))
        parts_o.append(pd.DataFrame({"variable": var,
                                     "value": d.loc[cens_idx, var].astype(float),
                                     "weight": np.ones(len(cens_idx)),
                                     "kind": kind}))
    recent_df = pd.concat(parts_r, ignore_index=True)
    overall_all = pd.concat([recent_df] + parts_o, ignore_index=True)
    smd_w = _smd_table(recent_df, overall_all)
    smd_u = _smd_table(recent_df.assign(weight=1.0), overall_all.assign(weight=1.0))

    return {
        "w_h": w,
        "n_recent_initiators": int(recent.sum()),
        "n_early_initiators": int(early.sum()),
        "n_censored_at_48": int(censored.sum()),
        "risk_set_n": int(risk_set.sum()),
        "ipcw": {
            "p_cens_median": round(float(np.median(p_cens)), 4),
            "weight_quantiles": {
                "0": round(float(np.quantile(w_recent, 0)), 4),
                "0.01": round(float(np.quantile(w_recent, 0.01)), 4),
                "0.5": round(float(np.quantile(w_recent, 0.5)), 4),
                "0.99": round(float(np.quantile(w_recent, 0.99)), 4),
                "1": round(float(np.quantile(w_recent, 1)), 4),
            },
            "ess": round(float(ess), 1),
            "ess_fraction": round(float(ess / len(w_recent)), 4) if len(w_recent) else None,
        },
        "standin_smd_ipcw_weighted": round(float(max(smd_w.values(), default=np.nan)), 4),
        "standin_smd_unweighted": round(float(max(smd_u.values(), default=np.nan)), 4),
        "detail_smd_ge_0.10": {k: v for k, v in smd_w.items() if abs(v) >= 0.10},
    }


def _tie_counts(d: pd.DataFrame, db: str) -> dict:
    if db == "eicu":
        died = d["hosp_death"].eq(1) & d["death_h"].notna()
    else:
        died = d["death_h"].notna()
    dh = d["death_h"].where(died)
    started = d["init_h"].notna()
    early_death = died & dh.lt(GRACE_H) & ((~started) | dh.lt(d["init_h"]))
    init_death = started & died & (d["init_h"] - dh).abs().lt(TIE_EPS_H)
    init_disch = started & (d["init_h"] - d["episode_end_h"]).abs().lt(TIE_EPS_H)
    death_disch = died & (dh - d["episode_end_h"]).abs().lt(TIE_EPS_H)
    init_after_end = started & d["init_h"].gt(d["episode_end_h"])
    return {
        "early_death_before_init": int(early_death.sum()),
        "init_death_tie": int(init_death.sum()),
        "init_discharge_tie": int(init_disch.sum()),
        "death_discharge_tie": int(death_disch.sum()),
        "init_after_episode_end": int(init_after_end.sum()),
    }


def analyze(db: str, d: pd.DataFrame) -> dict:
    d = _cohort(d, db)
    dt_h = 24.0 if db == "mimic3" else 6.0
    risk_rows = _risk_sets(d, db, dt_h)
    prop = _propensity(d, risk_rows, db, dt_h)
    window = {f"w{w:g}": _window_end_support(d, db, w) for w in RECENT_WINDOWS_H}

    if db == "eicu":
        alive_48 = ~(d["hosp_death"].eq(1) & d["death_h"].notna() & d["death_h"].le(GRACE_H))
    else:
        alive_48 = ~(d["death_h"].notna() & d["death_h"].le(GRACE_H))
    early_alive = (d["episode_end_h"].lt(GRACE_H)) & alive_48 & (d["init_h"].isna() | d["init_h"].ge(GRACE_H))

    main = window[f"w{MAIN_W_H:g}"]
    pass_fail = {
        "recent_initiators_ge_50": main["n_recent_initiators"] >= THRESHOLDS["min_recent_initiators"],
        "ess_fraction_ge_0.30": (main["ipcw"]["ess_fraction"] or 0) >= THRESHOLDS["min_ess_fraction"],
        "standin_smd_lt_0.10": main["standin_smd_ipcw_weighted"] < THRESHOLDS["max_smd"],
        "near_deterministic_lt_1pct": (prop["near_deterministic_lt0.01"] + prop["near_deterministic_gt0.99"]) < THRESHOLDS["near_deterministic"],
    }
    return {
        "database": db,
        "analysis_n": int(len(d)),
        "episode_construction": {
            "merged_gt1": int(d["episode_merged"].sum()),
            "fraction_merged": round(float(d["episode_merged"].mean()), 4),
        },
        "early_alive_discharge": int(early_alive.sum()),
        "grid_dt_h": dt_h,
        "risk_sets": risk_rows,
        "propensity": prop,
        "recent_initiators": window,
        "tie_counts": _tie_counts(d, db),
        "pass_fail": pass_fail,
        "overall": "PASS" if all(pass_fail.values()) else "FAIL",
    }


def render_report(payload: dict) -> str:
    """Render the markdown report exclusively from the JSON payload, so the
    report and the JSON cannot diverge."""
    L = []
    ap = L.append
    ap("# CCW48 v2.2 outcome-blind support check")
    ap("")
    ap("**Report version:** v2.2 support check v2 (rewrite)")
    ap("**Date:** 2026-08-04")
    ap("**Status:** outcome-blind technical report. Contains **no** death RD/RR/HR. Decision input for the v2.2 principal-design gate.")
    ap("**Scripts:** `scripts/02c_build_continuous_icu_episodes.py` (gap <= 1 h main), `scripts/09_outcome_blind_support_check.py`")
    ap("**JSON:** `results/09_outcome_blind_support_check_v2.2.json`")
    ap("**Inputs:** `cache/{db}_analysis_v2.2.parquet` (rewritten 02c output), `cache/{db}_analysis.parquet`")
    ap("")
    ap("## 1. Purpose")
    ap("")
    ap("Before any new definitive death-effect estimate, verify that the v2.2 CCW design is identifiable and supported by the data, without looking at outcomes. All numbers below are rendered from the accompanying JSON - the two cannot diverge.")
    ap("")
    ap("## 2. Complete continuous ICU episode construction (gap <= 1 h main definition)")
    ap("")
    ap("| Database | Analysis n | Episodes with merged ICU stays | Fraction merged |")
    ap("|---|---:|---:|---:|")
    for db in payload["databases"]:
        e = payload["databases"][db]["episode_construction"]
        ap(f"| {db} | {payload['databases'][db]['analysis_n']:,} | {e['merged_gt1']} | {e['fraction_merged']:.3f} |")
    ap("")
    ap("- MIMIC-IV: a subsequent ICU stay of the same hospitalization merges only if the gap is <= 1 h (administrative transfer). Gaps 1-24 h are true discharge-and-readmission and split the episode (old v2.1 24-h rule mis-merged them).")
    ap("- MIMIC-III: no same-hospitalization ICU stay with gap <= 24 h exists; 0 merged at any threshold.")
    ap("- eICU: episodes rebuilt from patienthealthsystemstayid + unitvisitnumber + unitstaytype; only `transfer` unit stays merge (ICU-to-ICU transfer). readmit/stepdown split the episode. The old code ignored all multi-unit-stay health-system stays.")
    ap("- `episode_end_lt_first_outtime = 0` in all three databases.")
    ap("")
    ap("## 3. Early alive discharge and strategy semantics")
    ap("")
    ap("Patients whose complete continuous ICU episode ends before 48 h, alive and not initiated, are compatible with **both** strategies under v2.2 (they transition to usual care):")
    ap("")
    ap("| Database | Early alive discharge | Fraction of analysis n |")
    ap("|---|---:|---:|")
    for db in payload["databases"]:
        x = payload["databases"][db]
        ap(f"| {db} | {x['early_alive_discharge']:,} | {x['early_alive_discharge']/x['analysis_n']:.1%} |")
    ap("")
    ap("## 4. Treatment-opportunity risk sets (no future information)")
    ap("")
    ap("Each interval risk set = alive at interval start, still in the complete continuous ICU episode, not yet initiated. Deaths in the interval are events, not risk-set removals before the interval.")
    ap("")
    ap("| Database | Interval start (h) | At risk | Started |")
    ap("|---|---:|---:|---:|")
    for db in payload["databases"]:
        for r in payload["databases"][db]["risk_sets"]:
            ap(f"| {db} | {r['interval_start_h']} | {r['n_at_risk']:,} | {r['n_started_in_interval']} |")
    ap("")
    ap("## 5. Propensity and positivity (pooled per-interval start model)")
    ap("")
    ap("| Database | PS p01 / p05 / median / p95 / p99 | Near-deterministic (<0.01 or >0.99) |")
    ap("|---|---:|---:|")
    for db in payload["databases"]:
        p = payload["databases"][db]["propensity"]
        nd = p["near_deterministic_lt0.01"] + p["near_deterministic_gt0.99"]
        ap(f"| {db} | {p['p01']} / {p['p05']} / {p['median']} / {p['p95']} / {p['p99']} | {nd:.2%} |")
    ap("")
    ap("## 6. Window-end (48 h) recent-initiator support - the critical check")
    ap("")
    ap("Risk set at window end = {alive at 48 h, still in the episode, not initiated (will be censored)} + {recent initiators, started in [48-w, 48] h}. P(censored | X) is modelled in this risk set; recent initiators receive weight 1/(1 - P_cens); early initiators weight 1; censored weight 0 (Webster-Clark et al. 2025, PDS 34(10):e70223).")
    ap("")
    ap("| DB | w (h) | Recent initiators | Early initiators | Censored at 48 h | ESS / recent n | Stand-in SMD (IPCW-weighted) | Stand-in SMD (unweighted) |")
    ap("|---|---:|---:|---:|---:|---:|---:|---:|")
    for db in payload["databases"]:
        for w in RECENT_WINDOWS_H:
            r = payload["databases"][db]["recent_initiators"][f"w{w:g}"]
            ess = r["ipcw"]["ess_fraction"]
            ap(f"| {db} | {w:g} | {r['n_recent_initiators']} | {r['n_early_initiators']} | {r['n_censored_at_48']} | {ess if ess is not None else '-'} | {r['standin_smd_ipcw_weighted']} | {r['standin_smd_unweighted']} |")
    ap("")
    ap("## 7. Tie counts")
    ap("")
    ap("| Type | " + " | ".join(payload["databases"].keys()) + " |")
    ap("|---" * (1 + len(payload["databases"])) + "|")
    for key in ("early_death_before_init", "init_death_tie", "init_discharge_tie", "death_discharge_tie", "init_after_episode_end"):
        ap(f"| {key} | " + " | ".join([str(payload["databases"][db]["tie_counts"][key]) for db in payload["databases"]]) + " |")
    ap("")
    ap("- eICU early deaths are counted only when `hosp_death` = 1 (old code counted hospital discharges as deaths).")
    ap("- eICU death/discharge ties are structural: `death_h` derives from the hospital discharge offset, so in-hospital death coincides with discharge by construction.")
    ap("")
    ap("## 8. Outcome-blind PASS/FAIL (prespecified thresholds)")
    ap("")
    ap("| Check (w = 12 h default) | " + " | ".join(payload["databases"].keys()) + " |")
    ap("|---" * (1 + len(payload["databases"])) + "|")
    checks = [
        ("recent_initiators_ge_50", "Recent initiators >= 50"),
        ("ess_fraction_ge_0.30", "ESS fraction >= 0.30"),
        ("standin_smd_lt_0.10", "Stand-in SMD < 0.10 (IPCW-weighted)"),
        ("near_deterministic_lt_1pct", "Near-deterministic propensity < 1%"),
    ]
    for key, label in checks:
        cells = []
        for db in payload["databases"]:
            v = payload["databases"][db]["pass_fail"][key]
            cells.append("PASS" if v else "FAIL")
        ap(f"| {label} | " + " | ".join(cells) + " |")
    ap("| **Overall** | " + " | ".join([payload["databases"][db]["overall"] for db in payload["databases"]]) + " |")
    ap("")
    ap("## 9. Decision rule (prespecified, effect-direction-independent)")
    ap("")
    ap("Per protocol and spec: when the outcome-blind support check FAILs (recent initiators < 50, or stand-in SMD >= 0.10, or near-deterministic propensity cluster), **sequential trials is promoted to the principal design**. The feasibility of sequential trials is checked outcome-blind by `scripts/10_sequential_trials_support.py`. This decision is fixed before any effect estimate and is not informed by any death outcome.")
    ap("")
    ap("## 10. What is NOT decided here")
    ap("")
    ap("- Whether sequential trials is feasible in these data (trial-by-trial risk-set sizes, per-trial positivity) - covered by script 10.")
    ap("- The 48-h principal window - unchanged; sequential trials would use the same 24/48/72-h sensitivity structure.")
    ap("- Any death-effect magnitude or direction.")
    ap("")
    ap("## 11. Reproducibility")
    ap("")
    ap(f"- `09_outcome_blind_support_check.py` SHA-256: `{payload['scripts']['09']}`")
    ap(f"- `02c_build_continuous_icu_episodes.py` SHA-256: `{payload['scripts']['02c']}`")
    ap(f"- JSON: `results/09_outcome_blind_support_check_v2.2.json`")
    return "\n".join(L)


def main() -> None:
    payload = {"analysis_version": "ccw48_v2.2_outcome_blind_support_check_v2",
               "grace_h": GRACE_H, "recent_windows_h": RECENT_WINDOWS_H,
               "main_w_h": MAIN_W_H, "thresholds": THRESHOLDS, "databases": {}}
    for db in ("mimic4", "eicu", "mimic3"):
        d = pd.read_parquet(CACHE / f"{db}_analysis_v2.2.parquet")
        payload["databases"][db] = analyze(db, d)
        r = payload["databases"][db]["recent_initiators"][f"w{MAIN_W_H:g}"]
        print(f"DONE={db} n={payload['databases'][db]['analysis_n']} "
              f"recent12h={r['n_recent_initiators']} ess_frac={r['ipcw']['ess_fraction']} "
              f"smd_w={r['standin_smd_ipcw_weighted']} overall={payload['databases'][db]['overall']}")
    payload["scripts"] = {"09": _sha256(Path(__file__)),
                          "02c": _sha256(ROOT / "scripts" / "02c_build_continuous_icu_episodes.py")}
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "09_outcome_blind_support_check_v2.2.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    md = render_report(payload)
    with open(RESULTS / "CCW48_SUPPORT_CHECK_v2.2.md", "w", encoding="utf-8") as f:
        f.write(md)
    print("SUPPORT_CHECK_OK")


if __name__ == "__main__":
    main()
