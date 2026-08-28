"""Aggregate beta-blocker timing, drug, and route summaries; no patient rows."""
from __future__ import annotations
import importlib.util, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2");CACHE=ROOT/"cache";RESULTS=ROOT/"results"
sp=importlib.util.spec_from_file_location("ccw",ROOT/"scripts/03_run_ccw.py");ccw=importlib.util.module_from_spec(sp);sp.loader.exec_module(ccw)

def norm_route(x):
    s=str(x).strip().lower()
    if s in ("nan","none","missing",""): return "missing"
    if "iv" in s or "intraven" in s: return "intravenous"
    if "ng" in s: return "enteral_ng_or_po_ng"
    if "po" in s or "oral" in s: return "oral"
    return "other_or_unmapped"

def summarize(db):
    d=pd.read_parquet(CACHE/f"{db}_analysis.parquet");d=d.loc[d.prevalent.eq(0)].copy().reset_index(drop=True)
    excluded_same_day=0
    if db=="mimic3":
        excluded_same_day=int(d.same_day_anybb.fillna(False).sum());d=d.loc[~d.same_day_anybb.fillna(False)].copy()
    valid=d.init_h.notna()&d.init_h.ge(0)&d.init_h.le(d.icu_los_h)
    known=d.death_h.notna()&d.death_h.ge(0)
    if db=="eicu":known&=d.hosp_death.eq(1)
    valid&=(~known)|d.init_h.lt(d.death_h)
    t=pd.to_numeric(d.loc[valid,"init_h"],errors="coerce");ever=int(valid.sum())
    windows={str(h):int((valid&d.init_h.le(h)).sum()) for h in (24,48,72)}
    incr={"0_to_24":windows["24"],"gt24_to_48":windows["48"]-windows["24"],"gt48_to_72":windows["72"]-windows["48"],"gt72":ever-windows["72"]}
    quant={str(q):float(t.quantile(q)) for q in (.1,.25,.5,.75,.9)} if ever else {}
    e48=d.loc[valid&d.init_h.le(48)].copy();drug=e48.first_drug.fillna("missing").astype(str).str.lower()
    classes=np.where(drug.str.contains("metoprolol",regex=False),"metoprolol",
             np.where(drug.str.contains("carvedilol",regex=False),"carvedilol",
             np.where(drug.str.contains("propranolol",regex=False),"propranolol",
             np.where(drug.str.contains("atenolol",regex=False),"atenolol",
             np.where(drug.str.contains("bisoprolol",regex=False),"bisoprolol","other_or_unmapped")))))
    dc=pd.Series(classes).value_counts();routes=e48.first_route.map(norm_route).value_counts()
    def cp(vc):return {str(k):{"n":int(v),"percent":float(100*v/len(e48)) if len(e48) else None} for k,v in vc.items()}
    return {"analysis_n":int(len(d)),"mimic3_admission_day_ambiguous_excluded":excluded_same_day,"ever_in_icu_initiators":ever,
            "initiators_by_window":windows,"incremental_timing_bands":incr,
            "capture_percent_of_ever_in_icu":{h:float(100*n/ever) if ever else None for h,n in windows.items()},
            "initiation_hour_quantiles_among_ever_in_icu":quant,"first_drug_class_within_48h":cp(dc),"first_route_within_48h":cp(routes)}

res={"analysis_version":"ccw48_v2.1_aggregate_timing","generated_utc":datetime.now(timezone.utc).isoformat(),
     "definition":"new users; initiation within ICU and strictly before recorded death; MIMIC-III main timing subset excludes admission-day ambiguity",
     "databases":{db:summarize(db) for db in ("mimic4","eicu","mimic3")},
     "input_hashes":{db:ccw.sha256(CACHE/f"{db}_analysis.parquet") for db in ("mimic4","eicu","mimic3")},"script_sha256":ccw.sha256(Path(__file__))}
out=RESULTS/"08_exposure_timing_summary.json";out.write_text(json.dumps(res,indent=2),encoding="utf-8");print(out)
