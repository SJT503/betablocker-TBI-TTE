"""Supportive 24/48/72-hour landmark analyses (different estimand from CCW).

Among patients alive and still in the ICU at the landmark, compare observed
initiation by the landmark with no initiation by the landmark. Conventional
arm-specific overlap weights are used because patients are not cloned. Only
time-zero baseline covariates are adjusted; physiology measured after ICU entry
could already be affected by treatment and is not entered. Twenty imputations x
50 patient bootstrap samples provide 1,000 full propensity-refit replicates.
"""
from __future__ import annotations

import argparse, importlib.util, json, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa:F401
from sklearn.impute import IterativeImputer

ROOT = Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2")
CACHE = ROOT / "cache"; RESULTS = ROOT / "results"; SEED = 20260801

sp = importlib.util.spec_from_file_location("ccw", ROOT / "scripts/03_run_ccw.py")
ccw = importlib.util.module_from_spec(sp); sp.loader.exec_module(ccw)
sp2 = importlib.util.spec_from_file_location("mi", ROOT / "scripts/05_mi_ccw.py")
mi = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(mi)
sp3 = importlib.util.spec_from_file_location("boot", ROOT / "scripts/06_nested_mi_full_bootstrap.py")
boot = importlib.util.module_from_spec(sp3); sp3.loader.exec_module(boot)


def analysis_set(db: str, landmark: float, outcome: str):
    d = pd.read_parquet(CACHE / f"{db}_analysis_v2.2.parquet")
    d = d.loc[d.prevalent.eq(0)].copy().reset_index(drop=True)
    if db == "mimic3":
        d = d.loc[~d.same_day_anybb.fillna(False)].copy().reset_index(drop=True)
    d.id = d.id.astype(str)
    known_death = d.death_h.notna() & d.death_h.ge(0)
    if db == "eicu": known_death &= d.hosp_death.eq(1)
    at_risk = d.episode_end_h.gt(landmark) & ((~known_death) | d.death_h.gt(landmark))
    d = d.loc[at_risk].copy().reset_index(drop=True)
    treated = ccw.eligible_start(d, landmark).astype(int).to_numpy()
    event = ccw.outcome_definition(d, db, outcome)["event"].astype(int)
    return d, treated, event


def max_smd(x: pd.DataFrame, treated: np.ndarray, p: np.ndarray) -> float:
    w = np.where(treated == 1, 1 - p, p); a = treated == 1; vals = []
    for c in x.columns:
        z = x[c].to_numpy(float)
        m1 = np.average(z[a], weights=w[a]); m0 = np.average(z[~a], weights=w[~a])
        v1 = np.average((z[a]-m1)**2, weights=w[a]); v0 = np.average((z[~a]-m0)**2, weights=w[~a])
        den = np.sqrt((v1+v0)/2); vals.append(abs(m1-m0)/den if den > 0 else 0.0)
    return float(max(vals, default=0.0))


def run(db: str, outcome: str, landmark: int, m: int, bpi: int):
    started = time.time(); d0, treated, event = analysis_set(db, landmark, outcome); n = len(d0)
    if treated.min() == treated.max(): raise ValueError("Landmark exposure has only one level")
    base_frame, base_cols = mi.imputation_frame(d0, db, landmark, outcome)
    impute_cols = list(base_cols)
    frame = d0[impute_cols].apply(pd.to_numeric, errors="coerce").copy()
    frame["early_strategy_observed"] = treated; frame["outcome"] = event
    init = pd.to_numeric(d0.init_h, errors="coerce")
    frame["init_time_aux"] = np.log1p(init.where(init.ge(0) & init.le(landmark), landmark+1))
    rng = np.random.default_rng(SEED + landmark + {"mimic4":11,"eicu":22,"mimic3":33}[db])
    points=[]; reps=[]; failures=0; failure_types={}; balance=[]
    for j in range(m):
        imp = IterativeImputer(random_state=SEED+j, sample_posterior=True, max_iter=10,
                               initial_strategy="median", skip_complete=True)
        z = pd.DataFrame(imp.fit_transform(frame), columns=frame.columns, index=frame.index)
        d = d0.copy()
        original_missing=[c for c in impute_cols if d0[c].isna().any()]
        for c in original_missing: d[f"origmiss_{c}"]=d0[c].isna().astype(float)
        for c in impute_cols: d[c] = z[c]
        if "base_gcs" in d: d.base_gcs = d.base_gcs.clip(3,15)
        if "base_hr" in d: d.base_hr = d.base_hr.clip(20,250)
        if "base_map" in d: d.base_map = d.base_map.clip(20,200)
        x,_ = ccw.design_matrix(d, db, extra=[f"origmiss_{c}" for c in original_missing])
        def estimate(cnt):
            p = boot.fit_prob(x, treated, cnt)
            w = np.where(treated == 1, 1-p, p) * cnt
            a = treated == 1
            r1 = np.sum(w[a]*event[a])/np.sum(w[a]); r0 = np.sum(w[~a]*event[~a])/np.sum(w[~a])
            return float(r1-r0), float(r1/r0) if r0 > 0 else np.nan, float(r0), float(r1), p
        point = estimate(np.ones(n, dtype=int)); points.append((j+1,*point[:4])); balance.append(max_smd(x,treated,point[4]))
        for k in range(bpi):
            try:
                cnt=np.bincount(rng.integers(0,n,size=n),minlength=n); est=estimate(cnt)
                reps.append((j+1,k+1,*est[:4]))
            except Exception as exc:
                failures+=1; key=f"{type(exc).__name__}: {str(exc)[:160]}"; failure_types[key]=failure_types.get(key,0)+1
        print(f"MI={j+1}/{m} bootstrap_total={len(reps)} failures={failures}", flush=True)
    a=np.asarray(reps,float); p=np.asarray(points,float)[:,1:]
    if len(a)<2: raise RuntimeError("Fewer than two successful bootstrap replicates")
    z=a[:,2:]; prd=float(p[:,0].mean()); prr=float(np.exp(np.log(p[:,1]).mean())); pr0=float(p[:,2].mean()); pr1=float(p[:,3].mean())
    def summ(x,point): return {"point_estimate":point,"bootstrap_median":float(np.median(x)),"ci_low":float(np.percentile(x,2.5)),"ci_high":float(np.percentile(x,97.5)),"bootstrap_sd":float(np.std(x,ddof=1))}
    blo=(np.sum(z[:,0]<=0)+1)/(len(z)+1); bhi=(np.sum(z[:,0]>=0)+1)/(len(z)+1)
    result={"analysis_version":"ccw48_v2.3_landmark_nested_mi_bootstrap_original_missing_flags","definitive":bool(m==20 and bpi==50 and failures==0 and len(a)==1000),
            "role":"supportive_different_estimand_not_CCW","generated_utc":datetime.now(timezone.utc).isoformat(),"database":db,"outcome":outcome,
            "landmark_h":landmark,"risk_set_definition":"alive and still in ICU at landmark","n_risk_set":n,"observed_initiated_by_landmark":int(treated.sum()),
            "imputations":m,"bootstrap_per_imputation":bpi,"successful":len(a),"failures":failures,"failure_types":failure_types,
            "risk_difference":summ(z[:,0],prd),"risk_ratio":summ(z[:,1],prr),"risk_no_init":summ(z[:,2],pr0),"risk_init":summ(z[:,3],pr1),
            "two_sided_bootstrap_sign_p_rd_finite_sample":float(min(1,2*min(blo,bhi))),"max_abs_smd_across_mi":float(max(balance)),
            "covariate_timing":"time-zero baseline only; no post-entry or post-initiation physiology","input_analysis_sha256":ccw.sha256(CACHE/f"{db}_analysis_v2.2.parquet"),
            "script_sha256":ccw.sha256(Path(__file__)),"elapsed_seconds":float(time.time()-started)}
    suffix="" if (m==20 and bpi==50) else f"_smoke_m{m}_bpi{bpi}"
    out=RESULTS/f"07_landmark_{db}_{outcome}_h{landmark}{suffix}.json";out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(f"DONE={db} h={landmark} RD95=[{result['risk_difference']['ci_low']:.4f},{result['risk_difference']['ci_high']:.4f}] failures={failures}")


if __name__ == "__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--db",choices=["mimic4","eicu","mimic3"],required=True);ap.add_argument("--outcome",choices=["d28","hosp"],required=True)
    ap.add_argument("--landmark",type=int,choices=[24,48,72],required=True);ap.add_argument("--m",type=int,default=20);ap.add_argument("--bpi",type=int,default=50);a=ap.parse_args()
    run(a.db,a.outcome,a.landmark,a.m,a.bpi)
