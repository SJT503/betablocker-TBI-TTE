"""Build outcome-blind CCW48 base cohorts from the three source databases.

This script intentionally emits only aggregate QC to stdout. Patient-level caches stay
under ccw48_v2/cache and are never copied into reports or chat.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2")
DATA = Path(r"E:\TBI subtype\data")
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 20260801
MAIN_DRUGS = ("metoprolol", "atenolol", "bisoprolol", "propranolol", "carvedilol")
ANY_BB = MAIN_DRUGS + (
    "labetalol", "esmolol", "sotalol", "nadolol", "nebivolol",
    "betaxolol", "acebutolol", "pindolol", "timolol",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def contains_sql(column: str, values: tuple[str, ...]) -> str:
    return "(" + " OR ".join(f"lower(coalesce({column},'')) LIKE '%{v}%'" for v in values) + ")"


def write_parquet(df: pd.DataFrame, name: str) -> Path:
    path = CACHE / name
    df.to_parquet(path, index=False)
    return path


def build_mimic4(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, dict]:
    base = (DATA / "mimic-iv-3.1").as_posix()
    con.execute(f"""
    CREATE OR REPLACE TEMP VIEW m4_tbi_hadm AS
    SELECT DISTINCT hadm_id
    FROM read_csv_auto('{base}/hosp/diagnoses_icd.csv.gz', types={{'icd_code':'VARCHAR'}})
    WHERE (icd_version=9 AND substr(icd_code,1,3) BETWEEN '850' AND '854')
       OR (icd_version=10 AND substr(icd_code,1,3)='S06')
    """)
    cohort = con.execute(f"""
    WITH b AS (
      SELECT i.subject_id,i.hadm_id,i.stay_id,cast(i.intime AS TIMESTAMP) intime,
             cast(i.outtime AS TIMESTAMP) outtime,i.first_careunit,i.los AS icu_los_d,
             cast(a.admittime AS TIMESTAMP) admittime,cast(a.dischtime AS TIMESTAMP) dischtime,
             cast(a.deathtime AS TIMESTAMP) deathtime,a.hospital_expire_flag,
             cast(p.dod AS TIMESTAMP) dod,p.gender,
             p.anchor_age + (year(a.admittime)-p.anchor_year) AS age,
             row_number() OVER(PARTITION BY i.subject_id ORDER BY i.intime,i.stay_id) AS rn
      FROM read_csv_auto('{base}/icu/icustays.csv.gz') i
      JOIN m4_tbi_hadm t ON i.hadm_id=t.hadm_id
      JOIN read_csv_auto('{base}/hosp/admissions.csv.gz') a ON i.hadm_id=a.hadm_id
      JOIN read_csv_auto('{base}/hosp/patients.csv.gz') p ON i.subject_id=p.subject_id
    )
    SELECT * EXCLUDE(rn) FROM b WHERE rn=1 AND age>=18
    """).df()
    cohort["male"] = (cohort["gender"] == "M").astype(int)
    cohort["icu_los_h"] = (cohort["outtime"] - cohort["intime"]).dt.total_seconds() / 3600
    invalid_icu_time = int((cohort["icu_los_h"].isna() | cohort["icu_los_h"].le(0)).sum())
    cohort = cohort.loc[cohort["icu_los_h"].notna() & cohort["icu_los_h"].gt(0)].copy()
    # Hospital deathtime has clock time; DOD is date-only and is fallback for
    # post-discharge deaths not represented by admissions.deathtime.
    cohort["death_time_best"] = cohort["deathtime"].combine_first(cohort["dod"])
    cohort["death_h"] = (cohort["death_time_best"] - cohort["intime"]).dt.total_seconds() / 3600
    cohort["d28"] = ((cohort["death_h"] >= 0) & (cohort["death_h"] <= 28 * 24)).astype(int)
    cohort["hosp_death"] = cohort["hospital_expire_flag"].fillna(0).astype(int)
    cohort_path = write_parquet(cohort[["subject_id", "hadm_id", "stay_id", "intime", "outtime", "admittime"]], "_m4_ids.parquet")

    main = contains_sql("p.drug", MAIN_DRUGS)
    anybb = contains_sql("p.drug", ANY_BB)
    rx = con.execute(f"""
    SELECT p.hadm_id,cast(p.starttime AS TIMESTAMP) starttime,p.drug,p.route,
           CASE WHEN {main} THEN 1 ELSE 0 END AS main_set,
           CASE WHEN {anybb} THEN 1 ELSE 0 END AS any_bb
    FROM read_csv_auto('{base}/hosp/prescriptions.csv.gz', types={{'starttime':'TIMESTAMP'}}) p
    JOIN read_parquet('{cohort_path.as_posix()}') c ON p.hadm_id=c.hadm_id
    WHERE p.starttime IS NOT NULL AND {anybb}
    """).df()
    rx = rx.merge(cohort[["hadm_id", "intime", "outtime"]], on="hadm_id", how="left")
    rx["start_h"] = (rx["starttime"] - rx["intime"]).dt.total_seconds() / 3600
    rx["pre_icu"] = rx["starttime"] < rx["intime"]
    rx["in_icu"] = (rx["starttime"] >= rx["intime"]) & (rx["starttime"] <= rx["outtime"])
    prev = rx.groupby("hadm_id", as_index=False)["pre_icu"].max().rename(columns={"pre_icu": "prevalent"})
    init = rx[(rx["main_set"] == 1) & rx["in_icu"]].sort_values(["hadm_id", "starttime"])
    init = init.drop_duplicates("hadm_id", keep="first")[["hadm_id", "start_h", "drug", "route"]]
    init = init.rename(columns={"start_h": "init_h", "drug": "first_drug", "route": "first_route"})

    dx = con.execute(f"""
    WITH d AS (
      SELECT d.hadm_id,d.icd_version,d.icd_code
      FROM read_csv_auto('{base}/hosp/diagnoses_icd.csv.gz', types={{'icd_code':'VARCHAR'}}) d
      JOIN read_parquet('{cohort_path.as_posix()}') c ON d.hadm_id=c.hadm_id
    )
    SELECT hadm_id,
      max(CASE WHEN (icd_version=9 AND substr(icd_code,1,3) BETWEEN '401' AND '405') OR (icd_version=10 AND substr(icd_code,1,3) BETWEEN 'I10' AND 'I16') THEN 1 ELSE 0 END) htn,
      max(CASE WHEN (icd_version=9 AND icd_code LIKE '4273%') OR (icd_version=10 AND substr(icd_code,1,3)='I48') THEN 1 ELSE 0 END) afib,
      max(CASE WHEN (icd_version=9 AND substr(icd_code,1,3) BETWEEN '410' AND '414') OR (icd_version=10 AND substr(icd_code,1,3) BETWEEN 'I20' AND 'I25') THEN 1 ELSE 0 END) ihd,
      max(CASE WHEN (icd_version=9 AND substr(icd_code,1,3)='428') OR (icd_version=10 AND substr(icd_code,1,3)='I50') THEN 1 ELSE 0 END) chf,
      max(CASE WHEN (icd_version=9 AND substr(icd_code,1,3)='250') OR (icd_version=10 AND substr(icd_code,1,3) IN ('E08','E09','E10','E11','E12','E13')) THEN 1 ELSE 0 END) diabetes,
      max(CASE WHEN (icd_version=9 AND substr(icd_code,1,3) IN ('582','585','586')) OR (icd_version=10 AND substr(icd_code,1,3) IN ('N18','N19')) THEN 1 ELSE 0 END) renal,
      max(CASE WHEN (icd_version=9 AND substr(icd_code,1,3) BETWEEN '490' AND '505') OR (icd_version=10 AND substr(icd_code,1,3) BETWEEN 'J40' AND 'J47') THEN 1 ELSE 0 END) chronic_pulm,
      max(CASE WHEN (icd_version=9 AND (substr(icd_code,1,3) BETWEEN '140' AND '208')) OR (icd_version=10 AND substr(icd_code,1,1)='C') THEN 1 ELSE 0 END) cancer,
      max(CASE WHEN (icd_version=9 AND substr(icd_code,1,3)='290') OR (icd_version=10 AND (substr(icd_code,1,3) BETWEEN 'F00' AND 'F03' OR substr(icd_code,1,3)='G30')) THEN 1 ELSE 0 END) dementia
      ,max(CASE WHEN (icd_version=9 AND substr(icd_code,1,3) BETWEEN '851' AND '853') OR (icd_version=10 AND substr(icd_code,1,4) IN ('S063','S064','S065','S066')) THEN 1 ELSE 0 END) tbi_hemorrhage
      ,max(CASE WHEN (icd_version=9 AND substr(icd_code,1,3)='850') OR (icd_version=10 AND substr(icd_code,1,4)='S060') THEN 1 ELSE 0 END) tbi_concussion
      ,max(CASE WHEN (icd_version=9 AND substr(icd_code,1,3)='854') OR (icd_version=10 AND substr(icd_code,1,4) IN ('S061','S062','S068','S069')) THEN 1 ELSE 0 END) tbi_other_code
    FROM d GROUP BY hadm_id
    """).df()
    dxcols = [c for c in dx.columns if c != "hadm_id"]
    dx["comorbidity_count"] = dx[dxcols].sum(axis=1)

    proc = con.execute(f"""
    WITH p AS (
      SELECT p.hadm_id,p.icd_version,p.icd_code
      FROM read_csv_auto('{base}/hosp/procedures_icd.csv.gz', types={{'icd_code':'VARCHAR'}}) p
      JOIN read_parquet('{cohort_path.as_posix()}') c ON p.hadm_id=c.hadm_id
    )
    SELECT hadm_id,
      max(CASE WHEN (icd_version=9 AND substr(icd_code,1,3) IN ('011','012','013','022')) OR (icd_version=10 AND substr(icd_code,1,3) IN ('005','00N','009')) THEN 1 ELSE 0 END) craniotomy,
      max(CASE WHEN (icd_version=9 AND icd_code IN ('0110','0118','0207')) OR (icd_version=10 AND substr(icd_code,1,3)='00H') THEN 1 ELSE 0 END) icp_monitor
    FROM p GROUP BY hadm_id
    """).df()

    out = cohort.merge(prev, on="hadm_id", how="left").merge(init, on="hadm_id", how="left")
    out = out.merge(dx, on="hadm_id", how="left").merge(proc, on="hadm_id", how="left")
    out["prevalent"] = out["prevalent"].fillna(False).astype(int)
    for c in dxcols + ["comorbidity_count", "craniotomy", "icp_monitor"]:
        out[c] = out[c].fillna(0).astype(int)
    out["database"] = "MIMIC-IV"
    out["id"] = out["stay_id"].astype(str)
    flow = {
        "adult_first_icu": int(len(out)),
        "invalid_nonpositive_or_missing_icu_time_excluded": invalid_icu_time,
        "icu_los_lt24h": int((out["icu_los_h"] < 24).sum()),
        "death_0_24h": int(((out["death_h"] >= 0) & (out["death_h"] < 24)).sum()),
        "death_0_48h": int(((out["death_h"] >= 0) & (out["death_h"] < 48)).sum()),
        "prevalent_excluded": int(out["prevalent"].sum()),
        "new_user": int((out["prevalent"] == 0).sum()),
    }
    return out, flow


def build_eicu(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, dict]:
    base = (DATA / "eicu-crd-2.0").as_posix()
    con.execute(f"""
    CREATE OR REPLACE TEMP VIEW e_tbi AS
    SELECT DISTINCT patientunitstayid
    FROM read_csv_auto('{base}/diagnosis.csv.gz')
    WHERE regexp_matches(coalesce(icd9code,''),'(^|[, ]+)(85[0-4]|S06)')
       OR lower(coalesce(diagnosisstring,'')) LIKE '%trauma - cns|intracranial injury%'
       OR lower(coalesce(diagnosisstring,'')) LIKE '%subdural hematoma|secondary to trauma%'
       OR lower(coalesce(diagnosisstring,'')) LIKE '%trauma - cns|cerebral contusion%'
    """)
    cohort = con.execute(f"""
    SELECT p.patientunitstayid,p.patienthealthsystemstayid,p.uniquepid,p.hospitalid,
           p.gender,p.age,p.ethnicity,p.unitvisitnumber,p.unitstaytype,p.unittype,
           p.hospitaladmitoffset,p.unitdischargeoffset,p.hospitaldischargeoffset,
           p.unitdischargestatus,p.hospitaldischargestatus
    FROM read_csv_auto('{base}/patient.csv.gz') p JOIN e_tbi t USING(patientunitstayid)
    WHERE p.unitvisitnumber=1
    """).df()
    cohort["age_num"] = pd.to_numeric(cohort["age"].replace({"> 89": "90"}), errors="coerce")
    cohort = cohort[cohort["age_num"] >= 18].copy()
    cohort["male"] = (cohort["gender"] == "Male").astype(int)
    cohort["icu_los_h"] = cohort["unitdischargeoffset"] / 60
    invalid_icu_time = int((cohort["icu_los_h"].isna() | cohort["icu_los_h"].le(0)).sum())
    cohort = cohort.loc[cohort["icu_los_h"].notna() & cohort["icu_los_h"].gt(0)].copy()
    missing_hospital_disposition = int(cohort["hospitaldischargestatus"].isna().sum())
    invalid_hospital_discharge_time = int((cohort["hospitaldischargeoffset"].isna() | cohort["hospitaldischargeoffset"].le(0)).sum())
    cohort = cohort.loc[cohort["hospitaldischargestatus"].notna() &
                        cohort["hospitaldischargeoffset"].notna() &
                        cohort["hospitaldischargeoffset"].gt(0)].copy()
    # eICU has no cross-admission calendar time. Retain one outcome-blind,
    # deterministic eligible stay per unique patient to preserve independence.
    cohort = cohort.sort_values(["uniquepid","patienthealthsystemstayid","patientunitstayid"])
    duplicate_patient_stays_excluded = int(cohort.duplicated("uniquepid").sum())
    cohort = cohort.drop_duplicates("uniquepid", keep="first").copy()
    cohort["death_h"] = cohort["hospitaldischargeoffset"] / 60
    cohort["hosp_death"] = (cohort["hospitaldischargestatus"] == "Expired").astype(int)
    cohort["d28"] = pd.NA
    cohort_path = write_parquet(cohort[["patientunitstayid"]], "_eicu_ids.parquet")

    main = contains_sql("m.drugname", MAIN_DRUGS)
    anybb = contains_sql("m.drugname", ANY_BB)
    med = con.execute(f"""
    SELECT m.patientunitstayid,m.drugstartoffset,m.drugname,m.routeadmin
    FROM read_csv_auto('{base}/medication.csv.gz') m
    JOIN read_parquet('{cohort_path.as_posix()}') c USING(patientunitstayid)
    WHERE m.drugstartoffset IS NOT NULL AND coalesce(m.drugordercancelled,false)=false AND {anybb}
    """).df()
    adm = con.execute(f"""
    SELECT a.patientunitstayid,max(CASE WHEN {contains_sql('a.drugname', ANY_BB)} THEN 1 ELSE 0 END) AS admission_bb
    FROM read_csv_auto('{base}/admissionDrug.csv.gz') a
    JOIN read_parquet('{cohort_path.as_posix()}') c USING(patientunitstayid)
    GROUP BY a.patientunitstayid
    """).df()
    med["main_set"] = med["drugname"].str.lower().fillna("").apply(lambda x: int(any(v in x for v in MAIN_DRUGS)))
    med = med.merge(cohort[["patientunitstayid", "unitdischargeoffset"]], on="patientunitstayid", how="left")
    prev = med.assign(pre=lambda x: x.drugstartoffset <= 0).groupby("patientunitstayid", as_index=False)["pre"].max()
    prev = prev.rename(columns={"pre": "med_pre"})
    init = med[(med["main_set"] == 1) & (med["drugstartoffset"] > 0) &
               (med["drugstartoffset"] <= med["unitdischargeoffset"])].sort_values(["patientunitstayid", "drugstartoffset"])
    init = init.drop_duplicates("patientunitstayid", keep="first")
    init = init[["patientunitstayid", "drugstartoffset", "drugname", "routeadmin"]].rename(
        columns={"drugstartoffset": "init_offset_min", "drugname": "first_drug", "routeadmin": "first_route"})
    out = cohort.merge(adm, on="patientunitstayid", how="left").merge(prev, on="patientunitstayid", how="left").merge(init, on="patientunitstayid", how="left")
    out["prevalent"] = ((out["admission_bb"].fillna(0) == 1) | out["med_pre"].fillna(False)).astype(int)
    out["init_h"] = out["init_offset_min"] / 60

    dx = con.execute(f"""
    SELECT d.patientunitstayid,
      max(CASE WHEN (lower(diagnosisstring) LIKE '%hypertension%' AND lower(diagnosisstring) NOT LIKE '%pulmonary%') OR regexp_matches(coalesce(icd9code,''),'(^|[, ]+)40[1-5]') THEN 1 ELSE 0 END) htn,
      max(CASE WHEN lower(diagnosisstring) LIKE '%atrial fibrillation%' OR coalesce(icd9code,'') LIKE '%427.31%' THEN 1 ELSE 0 END) afib,
      max(CASE WHEN lower(diagnosisstring) LIKE '%coronary%' OR lower(diagnosisstring) LIKE '%myocardial%' OR regexp_matches(coalesce(icd9code,''),'(^|[, ]+)41[0-4]') THEN 1 ELSE 0 END) ihd,
      max(CASE WHEN lower(diagnosisstring) LIKE '%heart failure%' OR coalesce(icd9code,'') LIKE '%428%' THEN 1 ELSE 0 END) chf,
      max(CASE WHEN lower(diagnosisstring) LIKE '%diabetes%' THEN 1 ELSE 0 END) diabetes,
      max(CASE WHEN lower(diagnosisstring) LIKE '%renal failure%' OR lower(diagnosisstring) LIKE '%chronic kidney%' THEN 1 ELSE 0 END) renal,
      max(CASE WHEN lower(diagnosisstring) LIKE '%copd%' OR lower(diagnosisstring) LIKE '%chronic obstructive%' THEN 1 ELSE 0 END) chronic_pulm,
      max(CASE WHEN lower(diagnosisstring) LIKE '%cancer%' OR lower(diagnosisstring) LIKE '%malignan%' THEN 1 ELSE 0 END) cancer,
      max(CASE WHEN lower(diagnosisstring) LIKE '%dementia%' THEN 1 ELSE 0 END) dementia
      ,max(CASE WHEN lower(diagnosisstring) LIKE '%hematoma%' OR lower(diagnosisstring) LIKE '%hemorrhage%' OR lower(diagnosisstring) LIKE '%haemorrhage%' OR lower(diagnosisstring) LIKE '%contusion%' THEN 1 ELSE 0 END) tbi_hemorrhage
      ,max(CASE WHEN lower(diagnosisstring) LIKE '%concussion%' THEN 1 ELSE 0 END) tbi_concussion
      ,max(CASE WHEN lower(diagnosisstring) LIKE '%diffuse axonal%' OR lower(diagnosisstring) LIKE '%intracranial injury%' THEN 1 ELSE 0 END) tbi_other_code
    FROM read_csv_auto('{base}/diagnosis.csv.gz') d
    JOIN read_parquet('{cohort_path.as_posix()}') c USING(patientunitstayid)
    GROUP BY d.patientunitstayid
    """).df()
    dxcols = [c for c in dx.columns if c != "patientunitstayid"]
    dx["comorbidity_count"] = dx[dxcols].sum(axis=1)
    apache = con.execute(f"""
    SELECT a.patientunitstayid,max(a.apachescore) AS apache
    FROM read_csv_auto('{base}/apachePatientResult.csv.gz') a
    JOIN read_parquet('{cohort_path.as_posix()}') c USING(patientunitstayid)
    WHERE a.apachescore>0 GROUP BY a.patientunitstayid
    """).df()
    icp = con.execute(f"""
    SELECT n.patientunitstayid, max(1) AS icp_monitor
    FROM read_csv_auto('{base}/nurseCharting.csv.gz', strict_mode=false, ignore_errors=true) n
    JOIN read_parquet('{cohort_path.as_posix()}') c USING(patientunitstayid)
    WHERE lower(n.nursingchartcelltypevallabel)='icp'
      AND n.nursingchartoffset >= 0
    GROUP BY n.patientunitstayid
    """).df()
    # eICU has no procedure ICD codes; craniotomy/burr-hole/ventriculostomy are
    # recovered from the free-text treatment table, aligned to the MIMIC
    # PROCEDURES_ICD definition (ICD-9 01.1x/01.2x/01.31/02.2x). Records before
    # ICU admission (treatmentoffset<0, e.g. transfer documentation) are excluded
    # to match MIMIC's in-hospital procedure coding. Fixed 2026-08-05: previously
    # hard-coded 0 with a claim that eICU had no surgical procedure codes.
    proc = con.execute(f"""
    SELECT t.patientunitstayid,
      max(CASE WHEN lower(t.treatmentstring) LIKE '%craniotomy%'
                OR lower(t.treatmentstring) LIKE '%burr hole%'
                OR lower(t.treatmentstring) LIKE '%ventriculostomy%' THEN 1 ELSE 0 END) craniotomy
    FROM read_csv_auto('{base}/treatment.csv.gz') t
    JOIN read_parquet('{cohort_path.as_posix()}') c USING(patientunitstayid)
    WHERE t.treatmentoffset >= 0
    GROUP BY t.patientunitstayid
    """).df()
    out = out.merge(dx, on="patientunitstayid", how="left").merge(apache, on="patientunitstayid", how="left").merge(icp, on="patientunitstayid", how="left").merge(proc, on="patientunitstayid", how="left")
    for c in dxcols + ["comorbidity_count"]:
        out[c] = out[c].fillna(0).astype(int)
    out["craniotomy"] = out["craniotomy"].fillna(0).astype(int)
    out["icp_monitor"] = out["icp_monitor"].fillna(0).astype(int)
    out["database"] = "eICU"
    out["id"] = out["patientunitstayid"].astype(str)
    flow = {
        "adult_first_icu": int(len(out)),
        "invalid_nonpositive_or_missing_icu_time_excluded": invalid_icu_time,
        "duplicate_patient_stays_excluded": duplicate_patient_stays_excluded,
        "missing_hospital_disposition_excluded": missing_hospital_disposition,
        "invalid_hospital_discharge_time_excluded": invalid_hospital_discharge_time,
        "icu_los_lt24h": int((out["icu_los_h"] < 24).sum()),
        "hospital_death_0_24h": int(((out["hosp_death"] == 1) & (out["death_h"] < 24)).sum()),
        "hospital_death_0_48h": int(((out["hosp_death"] == 1) & (out["death_h"] < 48)).sum()),
        "prevalent_excluded": int(out["prevalent"].sum()),
        "new_user": int((out["prevalent"] == 0).sum()),
    }
    return out, flow


def build_mimic3(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, dict]:
    base = (DATA / "mimic-iii-1.4").as_posix()
    con.execute(f"""
    CREATE OR REPLACE TEMP VIEW m3_tbi_hadm AS
    SELECT DISTINCT HADM_ID
    FROM read_csv_auto('{base}/DIAGNOSES_ICD.csv.gz',types={{'ICD9_CODE':'VARCHAR'}})
    WHERE substr(ICD9_CODE,1,3) BETWEEN '850' AND '854'
    """)
    cohort = con.execute(f"""
    WITH b AS (
      SELECT i.ICUSTAY_ID,i.SUBJECT_ID,i.HADM_ID,cast(i.INTIME AS TIMESTAMP) INTIME,
             cast(i.OUTTIME AS TIMESTAMP) OUTTIME,i.FIRST_CAREUNIT AS first_careunit,
             cast(a.ADMITTIME AS TIMESTAMP) ADMITTIME,
             cast(a.DISCHTIME AS TIMESTAMP) DISCHTIME,cast(a.DEATHTIME AS TIMESTAMP) DEATHTIME,a.HOSPITAL_EXPIRE_FLAG,
             cast(p.DOD AS TIMESTAMP) DOD,cast(p.DOB AS TIMESTAMP) DOB,p.GENDER,
             row_number() OVER(PARTITION BY i.SUBJECT_ID ORDER BY i.INTIME,i.ICUSTAY_ID) rn
      FROM read_csv_auto('{base}/ICUSTAYS.csv.gz') i JOIN m3_tbi_hadm t ON i.HADM_ID=t.HADM_ID
      JOIN read_csv_auto('{base}/ADMISSIONS.csv.gz') a ON i.HADM_ID=a.HADM_ID
      JOIN read_csv_auto('{base}/PATIENTS.csv.gz') p ON i.SUBJECT_ID=p.SUBJECT_ID
    ) SELECT * EXCLUDE(rn) FROM b WHERE rn=1
    """).df()
    cohort["age_num"] = ((cohort["INTIME"] - cohort["DOB"]).dt.total_seconds() / (365.25 * 86400)).clip(upper=91)
    cohort = cohort[cohort["age_num"] >= 18].copy()
    cohort["male"] = (cohort["GENDER"] == "M").astype(int)
    cohort["icu_los_h"] = (cohort["OUTTIME"] - cohort["INTIME"]).dt.total_seconds() / 3600
    invalid_icu_time = int((cohort["icu_los_h"].isna() | cohort["icu_los_h"].le(0)).sum())
    cohort = cohort.loc[cohort["icu_los_h"].notna() & cohort["icu_los_h"].gt(0)].copy()
    cohort["death_time_best"] = cohort["DEATHTIME"].combine_first(cohort["DOD"])
    cohort["death_h"] = (cohort["death_time_best"] - cohort["INTIME"]).dt.total_seconds() / 3600
    cohort["d28"] = ((cohort["death_h"] >= 0) & (cohort["death_h"] <= 28 * 24)).astype(int)
    cohort["hosp_death"] = cohort["HOSPITAL_EXPIRE_FLAG"].fillna(0).astype(int)
    cohort_path = write_parquet(cohort[["ICUSTAY_ID", "HADM_ID", "INTIME", "OUTTIME"]], "_m3_ids.parquet")

    main = contains_sql("p.DRUG", MAIN_DRUGS)
    anybb = contains_sql("p.DRUG", ANY_BB)
    rx = con.execute(f"""
    SELECT p.HADM_ID,cast(p.STARTDATE AS TIMESTAMP) starttime,p.DRUG,p.ROUTE,
           CASE WHEN {main} THEN 1 ELSE 0 END main_set
    FROM read_csv_auto('{base}/PRESCRIPTIONS.csv.gz',types={{'STARTDATE':'TIMESTAMP'}}) p
    JOIN read_parquet('{cohort_path.as_posix()}') c ON p.HADM_ID=c.HADM_ID
    WHERE p.STARTDATE IS NOT NULL AND {anybb}
    """).df()
    rx = rx.merge(cohort[["HADM_ID", "INTIME", "OUTTIME"]], on="HADM_ID", how="left")
    # STARTDATE is day-level. Intersect its calendar-day interval with the ICU
    # stay; midpoint is used after admission-day ambiguous records are excluded.
    lower = pd.concat([rx["starttime"], rx["INTIME"]], axis=1).max(axis=1)
    upper = pd.concat([rx["starttime"] + pd.Timedelta(days=1), rx["OUTTIME"]], axis=1).min(axis=1)
    rx["start_h_earliest"] = (lower-rx["INTIME"]).dt.total_seconds()/3600
    rx["start_h_latest"] = (upper-rx["INTIME"]).dt.total_seconds()/3600
    rx["start_h"] = (rx["start_h_earliest"]+rx["start_h_latest"])/2
    rx["pre_icu"] = rx["starttime"] < rx["INTIME"].dt.floor("D")
    rx["same_day_ambiguous"] = rx["starttime"].dt.floor("D") == rx["INTIME"].dt.floor("D")
    rx["in_icu_compatible"] = rx["start_h_latest"].ge(rx["start_h_earliest"]) & rx["start_h_latest"].ge(0)
    prev = rx.groupby("HADM_ID", as_index=False).agg(
        prevalent=("pre_icu", "max"), same_day_anybb=("same_day_ambiguous", "max"))
    init = rx[(rx["main_set"] == 1) & rx["in_icu_compatible"]].sort_values(["HADM_ID", "starttime"])
    init = init.drop_duplicates("HADM_ID", keep="first")[["HADM_ID", "start_h", "start_h_earliest", "start_h_latest", "DRUG", "ROUTE", "same_day_ambiguous"]]
    init = init.rename(columns={"start_h": "init_h", "start_h_earliest":"init_h_earliest",
                                "start_h_latest":"init_h_latest", "DRUG": "first_drug", "ROUTE": "first_route"})

    dx = con.execute(f"""
    SELECT d.HADM_ID,
      max(CASE WHEN substr(d.ICD9_CODE,1,3) BETWEEN '401' AND '405' THEN 1 ELSE 0 END) htn,
      max(CASE WHEN d.ICD9_CODE LIKE '4273%' THEN 1 ELSE 0 END) afib,
      max(CASE WHEN substr(d.ICD9_CODE,1,3) BETWEEN '410' AND '414' THEN 1 ELSE 0 END) ihd,
      max(CASE WHEN substr(d.ICD9_CODE,1,3)='428' THEN 1 ELSE 0 END) chf,
      max(CASE WHEN substr(d.ICD9_CODE,1,3)='250' THEN 1 ELSE 0 END) diabetes,
      max(CASE WHEN substr(d.ICD9_CODE,1,3) IN ('582','585','586') THEN 1 ELSE 0 END) renal,
      max(CASE WHEN substr(d.ICD9_CODE,1,3) BETWEEN '490' AND '505' THEN 1 ELSE 0 END) chronic_pulm,
      max(CASE WHEN substr(d.ICD9_CODE,1,3) BETWEEN '140' AND '208' THEN 1 ELSE 0 END) cancer,
      max(CASE WHEN substr(d.ICD9_CODE,1,3)='290' THEN 1 ELSE 0 END) dementia
      ,max(CASE WHEN substr(d.ICD9_CODE,1,3) BETWEEN '851' AND '853' THEN 1 ELSE 0 END) tbi_hemorrhage
      ,max(CASE WHEN substr(d.ICD9_CODE,1,3)='850' THEN 1 ELSE 0 END) tbi_concussion
      ,max(CASE WHEN substr(d.ICD9_CODE,1,3)='854' THEN 1 ELSE 0 END) tbi_other_code
    FROM read_csv_auto('{base}/DIAGNOSES_ICD.csv.gz',types={{'ICD9_CODE':'VARCHAR'}}) d
    JOIN read_parquet('{cohort_path.as_posix()}') c ON d.HADM_ID=c.HADM_ID
    GROUP BY d.HADM_ID
    """).df()
    dxcols = [c for c in dx.columns if c != "HADM_ID"]
    dx["comorbidity_count"] = dx[dxcols].sum(axis=1)

    proc = con.execute(f"""
    SELECT d.HADM_ID,
      max(CASE WHEN substr(d.ICD9_CODE,1,3) IN ('011','012','013','022') THEN 1 ELSE 0 END) craniotomy,
      max(CASE WHEN d.ICD9_CODE IN ('0110','0118','0207') THEN 1 ELSE 0 END) icp_monitor
    FROM read_csv_auto('{base}/PROCEDURES_ICD.csv.gz',types={{'ICD9_CODE':'VARCHAR'}}) d
    JOIN read_parquet('{cohort_path.as_posix()}') c ON d.HADM_ID=c.HADM_ID
    GROUP BY d.HADM_ID
    """).df()

    out = cohort.merge(prev, on="HADM_ID", how="left").merge(init, on="HADM_ID", how="left").merge(dx, on="HADM_ID", how="left").merge(proc, on="HADM_ID", how="left")
    out["prevalent"] = out["prevalent"].fillna(False).astype(int)
    for c in dxcols + ["comorbidity_count", "craniotomy", "icp_monitor"]:
        out[c] = out[c].fillna(0).astype(int)
    out["database"] = "MIMIC-III"
    out["id"] = out["ICUSTAY_ID"].astype(str)
    flow = {
        "adult_first_icu": int(len(out)),
        "invalid_nonpositive_or_missing_icu_time_excluded": invalid_icu_time,
        "icu_los_lt24h": int((out["icu_los_h"] < 24).sum()),
        "death_0_24h": int(((out["death_h"] >= 0) & (out["death_h"] < 24)).sum()),
        "death_0_48h": int(((out["death_h"] >= 0) & (out["death_h"] < 48)).sum()),
        "prevalent_excluded": int(out["prevalent"].sum()),
        "new_user": int((out["prevalent"] == 0).sum()),
        "same_day_start_ambiguous": int(out["same_day_ambiguous"].fillna(False).sum()),
        "same_day_any_beta_blocker_ambiguous": int(out["same_day_anybb"].fillna(False).sum()),
    }
    return out, flow


def main() -> None:
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    outputs: dict[str, dict] = {}
    files: dict[str, str] = {}
    for label, builder, fname in (
        ("mimic4", build_mimic4, "mimic4_base.parquet"),
        ("eicu", build_eicu, "eicu_base.parquet"),
        ("mimic3", build_mimic3, "mimic3_base.parquet"),
    ):
        path = CACHE / fname
        if path.exists() and "--force" not in sys.argv:
            print(f"CACHE_REUSE={label}", flush=True)
            frame = pd.read_parquet(path)
            if label == "mimic4":
                flow = {
                    "adult_first_icu": int(len(frame)),
                    "icu_los_lt24h": int((frame["icu_los_h"] < 24).sum()),
                    "death_0_24h": int(((frame["death_h"] >= 0) & (frame["death_h"] < 24)).sum()),
                    "death_0_48h": int(((frame["death_h"] >= 0) & (frame["death_h"] < 48)).sum()),
                    "prevalent_excluded": int(frame["prevalent"].sum()),
                    "new_user": int((frame["prevalent"] == 0).sum()),
                }
            elif label == "eicu":
                flow = {
                    "adult_first_icu": int(len(frame)),
                    "icu_los_lt24h": int((frame["icu_los_h"] < 24).sum()),
                    "hospital_death_0_24h": int(((frame["hosp_death"] == 1) & (frame["death_h"] < 24)).sum()),
                    "hospital_death_0_48h": int(((frame["hosp_death"] == 1) & (frame["death_h"] < 48)).sum()),
                    "prevalent_excluded": int(frame["prevalent"].sum()),
                    "new_user": int((frame["prevalent"] == 0).sum()),
                }
            else:
                flow = {
                    "adult_first_icu": int(len(frame)),
                    "icu_los_lt24h": int((frame["icu_los_h"] < 24).sum()),
                    "death_0_24h": int(((frame["death_h"] >= 0) & (frame["death_h"] < 24)).sum()),
                    "death_0_48h": int(((frame["death_h"] >= 0) & (frame["death_h"] < 48)).sum()),
                    "prevalent_excluded": int(frame["prevalent"].sum()),
                    "new_user": int((frame["prevalent"] == 0).sum()),
                    "same_day_start_ambiguous": int(frame["same_day_ambiguous"].fillna(False).sum()),
                }
        else:
            print(f"BUILD_START={label}", flush=True)
            frame, flow = builder(con)
            path = write_parquet(frame, fname)
        outputs[label] = flow
        files[label] = str(path)
        print(f"BUILD_DONE={label} n={len(frame)} new_user={flow['new_user']}", flush=True)

    script_path = Path(__file__)
    manifest = {
        "version": "ccw48_v2_base_20260801",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "python": sys.version,
        "platform": platform.platform(),
        "duckdb": duckdb.__version__,
        "pandas": pd.__version__,
        "script": str(script_path),
        "script_sha256": sha256(script_path),
        "drug_set": list(MAIN_DRUGS),
        "flows": outputs,
        "cache_files": {k: {"path": v, "sha256": sha256(Path(v))} for k, v in files.items()},
    }
    out = RESULTS / "01_base_cohort_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"MANIFEST={out}")


if __name__ == "__main__":
    main()
