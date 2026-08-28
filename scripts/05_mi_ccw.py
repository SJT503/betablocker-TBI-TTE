"""Twenty-draw chained-equation multiple-imputation CCW point analysis."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

ROOT = Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2")
CACHE = ROOT / "cache"; RESULTS = ROOT / "results"

spec = importlib.util.spec_from_file_location("ccw", ROOT / "scripts/03_run_ccw.py")
ccw = importlib.util.module_from_spec(spec); spec.loader.exec_module(ccw)


def imputation_frame(d: pd.DataFrame, db: str, grace: float, outcome: str) -> tuple[pd.DataFrame,list[str]]:
    s = ccw.db_spec(db)
    cols = [s["age"], "base_gcs", "base_hr", "comorbidity_count", "male",
            "htn","afib","ihd","chf","diabetes","renal","chronic_pulm","cancer","dementia"]
    if d.base_map.notna().mean() >= .50: cols.append("base_map")
    cols = list(dict.fromkeys(c for c in cols if c in d.columns))
    f = d[cols].apply(pd.to_numeric, errors="coerce").copy()
    f["early_strategy_observed"] = ccw.eligible_start(d, grace).astype(int)
    od = ccw.outcome_definition(d,db,outcome); f["outcome"] = od["event"]
    init = pd.to_numeric(d.init_h,errors="coerce")
    f["init_time_aux"] = np.log1p(init.where(init.ge(0) & init.le(grace), grace+1))
    return f, cols


def run(db: str, grace: float, outcome: str, m: int=20) -> Path:
    d0 = pd.read_parquet(CACHE/f"{db}_analysis_v2.2.parquet")
    d0 = d0.loc[d0.prevalent.eq(0)].copy().reset_index(drop=True); d0.id=d0.id.astype(str)
    if db == "mimic3" and "same_day_anybb" in d0.columns:
        d0 = d0.loc[~d0.same_day_anybb.fillna(False)].copy().reset_index(drop=True)
    ts = pd.read_parquet(CACHE/f"{db}_physiology.parquet"); ts.id=ts.id.astype(str)
    f, impute_cols = imputation_frame(d0,db,grace,outcome)
    missing_before = {c:float(f[c].isna().mean()) for c in impute_cols}
    draws=[]
    for j in range(m):
        imp=IterativeImputer(random_state=ccw.SEED+j,sample_posterior=True,max_iter=10,
                             initial_strategy="median",skip_complete=True)
        z=imp.fit_transform(f)
        completed=pd.DataFrame(z,columns=f.columns,index=f.index)
        d=d0.copy()
        original_missing = [c for c in impute_cols if d0[c].isna().any()]
        for c in original_missing:
            d[f"origmiss_{c}"] = d0[c].isna().astype(float)
        for c in impute_cols: d[c]=completed[c]
        if "base_gcs" in d: d.base_gcs=d.base_gcs.clip(3,15)
        if "base_hr" in d: d.base_hr=d.base_hr.clip(20,250)
        if "base_map" in d: d.base_map=d.base_map.clip(20,200)
        if "apache" in d: d.apache=d.apache.clip(lower=1)
        early=ccw.eligible_start(d,grace).astype(int)
        missing_flags = [f"origmiss_{c}" for c in original_missing]
        x,cols=ccw.design_matrix(d,db,extra=missing_flags); p,_=ccw.logistic_prob(x,early)
        paths,_=ccw.treatment_paths(d,ts,db,grace,cols)
        pp,_=ccw.make_person_period(d,paths,db,grace,outcome,p*(1-p))
        est=ccw.pooled_logistic(pp,"weight_trunc")
        draws.append({"imputation":j+1,**{k:est[k] for k in
                      ["risk_no_init","risk_init","risk_difference","risk_ratio","converged"]}})
        print(f"MI={j+1}/{m} RD={est['risk_difference']:.4f} RR={est['risk_ratio']:.3f}")
    tab=pd.DataFrame(draws)
    pooled={
      "risk_no_init":float(tab.risk_no_init.mean()),"risk_init":float(tab.risk_init.mean()),
      "risk_difference":float(tab.risk_difference.mean()),
      "risk_ratio_geometric":float(np.exp(np.log(tab.risk_ratio).mean())),
      "between_imputation_sd_rd":float(tab.risk_difference.std(ddof=1)),
      "between_imputation_sd_log_rr":float(np.log(tab.risk_ratio).std(ddof=1)),
      "all_converged":bool(tab.converged.all())}
    res={"analysis_version":"ccw48_v2.4_mi20_point_original_missing_flags_in_ps_and_ipcw","definitive":False,
         "limitation":"MI point estimate; patient-bootstrap uncertainty is reported separately.",
         "generated_utc":datetime.now(timezone.utc).isoformat(),"database":db,"grace_h":grace,
         "outcome":outcome,"outcome_label":"28-day all-cause mortality" if outcome=="d28" else "28-day in-hospital death cumulative incidence with live discharge competing",
         "followup_horizon_h":28.0*24,"estimand":"overlap","n":len(d0),"m":m,
         "method":"sklearn IterativeImputer chained equations, posterior draws, 10 cycles",
         "missing_before":missing_before,"pooled":pooled,"draws":draws}
    out=RESULTS/f"05_mi20_{db}_{outcome}_g{int(grace)}_overlap.json"
    out.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"DONE={db} MI={m} pooled_RD={pooled['risk_difference']:.4f} pooled_RR={pooled['risk_ratio_geometric']:.3f}")
    return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--db",choices=["mimic4","eicu","mimic3"],required=True)
    ap.add_argument("--grace",type=float,default=48);ap.add_argument("--outcome",choices=["d28","hosp"],required=True)
    ap.add_argument("--m",type=int,default=20);a=ap.parse_args();run(a.db,a.grace,a.outcome,a.m)

if __name__=="__main__":main()
