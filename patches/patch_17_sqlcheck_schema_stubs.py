"""Code-path check for the patch_17 DuckDB rewrite.

SCHEMA STUBS ONLY -- DO NOT CITE.  This builds five tiny CSVs whose *column
names* follow the published MIMIC-IV / eICU-CRD schemas and confirms that

  1. every SQL builder resolves its file and executes on an EMPTY in-memory
     duckdb connection (the old bare-table SQL could not),
  2. extract_trach() links timestamps and returns hours-from-intime,
  3. a missing source file raises ExtractionSourceMissing before any query,
  4. a broken schema is converted into an actionable --trach-csv message.

It says NOTHING about whether the ICD codes / label strings are the right ones
in the real build; that remains !!! VERIFY BEFORE RUN !!!.
"""
import gzip
import importlib.util
import sys
from pathlib import Path

import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "p17", HERE / "patch_17_positive_control_ladder.py")
p17 = importlib.util.module_from_spec(spec)
sys.modules["p17"] = p17
spec.loader.exec_module(p17)

ROOT = Path("/workspace/sqlcheck")
M = ROOT / "mimic4"
E = ROOT / "eicu"
(M / "hosp").mkdir(parents=True, exist_ok=True)
(M / "icu").mkdir(parents=True, exist_ok=True)
E.mkdir(parents=True, exist_ok=True)


def wgz(path, text):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(text)


wgz(M / "hosp/procedures_icd.csv.gz", """subject_id,hadm_id,seq_num,chartdate,icd_code,icd_version
1,101,1,2150-01-05,311,9
2,102,1,2150-02-09,0B110F4,10
3,103,1,2150-03-01,3121,9
4,104,1,2150-04-01,3893,9
""")
wgz(M / "icu/procedureevents.csv.gz", """subject_id,hadm_id,stay_id,starttime,endtime,itemid,value,valueuom
1,101,9001,2150-01-04 08:30:00,2150-01-04 09:00:00,225448,1,None
5,105,9005,2150-05-02 22:15:00,2150-05-02 22:45:00,225792,1,None
6,106,9006,2150-06-02 10:00:00,2150-06-02 10:30:00,999999,1,None
""")
wgz(M / "icu/d_items.csv.gz", """itemid,label,abbreviation,linksto,category,unitname,param_type
225448,Percutaneous Tracheostomy,PercTrach,procedureevents,Procedures,,Process
225792,Invasive Ventilation,InvVent,procedureevents,Procedures,,Process
999999,Arterial Line,AL,procedureevents,Access Lines,,Process
""")
wgz(E / "treatment.csv.gz", """treatmentid,patientunitstayid,treatmentoffset,treatmentstring,activeupondischarge
1,2001,5760,pulmonary|ventilation and oxygenation|tracheostomy,True
2,2002,7200,surgery|tracheostomy placement,True
3,2003,60,cardiovascular|vasodilator|nitroglycerin,False
""")
wgz(E / "respiratoryCare.csv.gz", """respcareid,patientunitstayid,respcarestatusoffset,airwaytype,airwaysize
1,2001,5400,Tracheostomy,8.0
2,2004,10080,tracheostomy tube,7.5
3,2005,120,Oral ETT,7.0
""")

fails = []


def ck(label, ok, extra=""):
    print(f"[SQLCHECK] {'PASS' if ok else 'FAIL'}  {label}{extra}", flush=True)
    if not ok:
        fails.append(label)


con = duckdb.connect()  # EMPTY in-memory: no catalogue, no bare table names

icd = con.execute(p17.sql_trach_mimic4_icd(M)).df()
ck("mimic4 procedures_icd SQL executes on empty in-memory duckdb",
   set(icd.hadm_id) == {101, 102, 103},
   f" (hadm_id={sorted(icd.hadm_id)}, codes={sorted(icd.icd_code)})")

ev = con.execute(p17.sql_trach_mimic4_events(M)).df()
ck("mimic4 procedureevents x d_items join SQL executes",
   set(ev.hadm_id) == {101}, f" (hadm_id={sorted(ev.hadm_id)})")

tr = con.execute(p17.sql_trach_eicu_treatment(E)).df()
ck("eicu treatment SQL executes",
   set(tr.patientunitstayid) == {2001, 2002},
   f" (ids={sorted(tr.patientunitstayid)})")

rc = con.execute(p17.sql_trach_eicu_resp(E)).df()
ck("eicu respiratoryCare SQL executes (camel-cased file resolved)",
   set(rc.patientunitstayid) == {2001, 2004},
   f" (ids={sorted(rc.patientunitstayid)})")

d0m = pd.DataFrame({"hadm_id": [101, 102, 103, 104, 105, 106],
                    "intime": pd.to_datetime(
                        ["2150-01-04 00:00:00", "2150-02-08 00:00:00",
                         "2150-02-28 00:00:00", "2150-04-01 00:00:00",
                         "2150-05-01 00:00:00", "2150-06-01 00:00:00"])})
hm, am = p17.extract_trach(con, d0m, "mimic4", data_root=M, verbose=True)
# 101: procedureevents 2150-01-04 08:30 -> 8.5 h (earlier than chartdate+12h=36 h)
# 102: chartdate 2150-02-09 +12 h - 2150-02-08 00:00 -> 36 h
# 103: chartdate 2150-03-01 +12 h - 2150-02-28 00:00 -> 36 h (2150 is not a leap year)
ck("mimic4 extract_trach picks the earlier of the two sources",
   [round(float(x), 4) if pd.notna(x) else None for x in hm] ==
   [8.5, 36.0, 36.0, None, None, None],
   f" (trach_h={[None if pd.isna(x) else round(float(x), 2) for x in hm]})")

d0e = pd.DataFrame({"patientunitstayid": [2001, 2002, 2003, 2004, 2005]})
he, ae = p17.extract_trach(con, d0e, "eicu", data_root=E, verbose=True)
ck("eicu extract_trach takes the earliest matching offset",
   [round(float(x), 4) if pd.notna(x) else None for x in he] ==
   [90.0, 120.0, None, 168.0, None],
   f" (trach_h={[None if pd.isna(x) else round(float(x), 2) for x in he]})")

try:
    p17._duck_source("mimic4", "procedures_icd", "/workspace/does_not_exist")
    ck("missing source file raises ExtractionSourceMissing", False)
except p17.ExtractionSourceMissing as e:
    ck("missing source file raises ExtractionSourceMissing before any query",
       "--trach-csv" in str(e))

bad = ROOT / "bad"
(bad / "hosp").mkdir(parents=True, exist_ok=True)
(bad / "icu").mkdir(parents=True, exist_ok=True)
wgz(bad / "hosp/procedures_icd.csv.gz", "subject_id,hadm_id\n1,101\n")
try:
    con.execute(p17.sql_trach_mimic4_icd(bad)).df()
    ck("schema mismatch surfaces", False)
except Exception:
    try:
        p17.extract_trach(con, d0m, "mimic4", data_root=bad, verbose=False)
        ck("schema mismatch converted into actionable SystemExit", False)
    except SystemExit as e:
        ck("schema mismatch converted into actionable SystemExit",
           "--trach-csv" in str(e) and "hadm_id,trach_h" in str(e))

con.close()
print("")
print(f"[SQLCHECK] {'ALL CHECKS PASS' if not fails else 'FAILED: ' + str(fails)}"
      "  -- SCHEMA STUBS ONLY, DO NOT CITE")
sys.exit(0 if not fails else 1)
