"""Extract admission severity and laggable 0-48 h physiology for CCW.

Each database is scanned once and cached.  Only aggregate coverage is printed.
Patient-level files remain inside ccw48_v2/cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2")
DATA = Path(r"E:\TBI subtype\data")
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(df: pd.DataFrame, name: str) -> Path:
    p = CACHE / name
    df.to_parquet(p, index=False)
    return p


def cache_fresh(cache_path: Path, *deps: Path) -> bool:
    """Cache is reusable only if it is newer than every dependency.

    Prevents stale-cache reuse after 01 rebuilt the base cohort (eICU 4085 vs
    3950 id mismatch was caused by this).
    """
    if not cache_path.exists():
        return False
    ct = cache_path.stat().st_mtime
    return all(ct >= d.stat().st_mtime for d in deps)


def baseline_from_ts(base: pd.DataFrame, ts: pd.DataFrame) -> pd.DataFrame:
    """Admission value = earliest measurement within 0-48 h after ICU admission
    (clinical standard); timing stays explicit for downstream QC."""
    rows = []
    for ident, g in ts.groupby("id", sort=False):
        out = {"id": ident}
        for v in ("gcs", "hr", "map"):
            z = g.loc[g[v].notna() & g["offset_h"].ge(0) & g["offset_h"].le(48),
                      ["offset_h", v]].copy()
            if len(z):
                z = z.sort_values(["offset_h", v])
                out[f"base_{v}"] = float(z.iloc[0][v])
                out[f"base_{v}_offset_h"] = float(z.iloc[0]["offset_h"])
            else:
                out[f"base_{v}"] = np.nan
                out[f"base_{v}_offset_h"] = np.nan
        rows.append(out)
    b = pd.DataFrame(rows)
    merged = base.merge(b, on="id", how="left")
    for v in ("gcs", "hr", "map"):
        merged[f"base_{v}_post0"] = (merged[f"base_{v}_offset_h"] > 0).fillna(False).astype(int)
        valid_init = merged.init_h.notna() & merged.init_h.ge(0)
        merged[f"base_{v}_postinit"] = (
            valid_init & merged[f"base_{v}_offset_h"].notna() &
            merged[f"base_{v}_offset_h"].ge(merged.init_h)
        ).astype(int)
    return merged


def build_mimic4(con: duckdb.DuckDBPyConnection) -> dict:
    basep = (CACHE / "mimic4_base.parquet").as_posix()
    cep = (DATA / "mimic-iv-3.1/icu/chartevents.csv.gz").as_posix()
    outp = CACHE / "mimic4_physiology.parquet"
    if not cache_fresh(outp, CACHE / "mimic4_base.parquet"):
        q = f"""
        WITH x AS (
          SELECT b.id,b.intime,c.charttime,c.itemid,c.valuenum,c.value,
                 date_diff('minute',b.intime,c.charttime)/60.0 AS offset_h
          FROM read_csv_auto('{cep}', types={{'value':'VARCHAR','valuenum':'DOUBLE'}},
                             strict_mode=false,ignore_errors=true) c
          JOIN read_parquet('{basep}') b ON c.stay_id=b.stay_id
          WHERE c.itemid IN (220045,220052,220181,225312,220739,223900,223901)
            AND c.charttime BETWEEN b.intime-INTERVAL 6 HOUR AND b.intime+INTERVAL 48 HOUR
            AND c.valuenum IS NOT NULL
        ), at_time AS (
          SELECT id,charttime,offset_h,
            max(CASE WHEN itemid=220045 AND valuenum BETWEEN 20 AND 250 THEN valuenum END) hr,
            max(CASE WHEN itemid IN (220052,220181,225312) AND valuenum BETWEEN 20 AND 200 THEN valuenum END) meanbp,
            max(CASE WHEN itemid=220739 AND valuenum BETWEEN 1 AND 4 THEN valuenum END) eye,
            max(CASE WHEN itemid=223901 AND valuenum BETWEEN 1 AND 6 THEN valuenum END) motor,
            max(CASE WHEN itemid=223900 AND valuenum BETWEEN 1 AND 5 THEN valuenum END) verbal
          FROM x GROUP BY id,charttime,offset_h
        )
        SELECT id,offset_h,hr,meanbp AS "map",
          CASE WHEN eye IS NOT NULL AND motor IS NOT NULL AND verbal IS NOT NULL
               THEN eye+motor+verbal END gcs
        FROM at_time
        WHERE hr IS NOT NULL OR meanbp IS NOT NULL OR
              (eye IS NOT NULL AND motor IS NOT NULL AND verbal IS NOT NULL)
        """
        ts = con.execute(q).df()
        save(ts, "mimic4_physiology.parquet")
    else:
        ts = pd.read_parquet(outp)
    base = pd.read_parquet(CACHE / "mimic4_base.parquet")
    ana = baseline_from_ts(base, ts)
    ap = save(ana, "mimic4_analysis.parquet")
    return coverage("mimic4", ana, ts, ap, outp)


def build_eicu(con: duckdb.DuckDBPyConnection) -> dict:
    basep = (CACHE / "eicu_base.parquet").as_posix()
    vp = (DATA / "eicu-crd-2.0/vitalPeriodic.csv.gz").as_posix()
    apth = (DATA / "eicu-crd-2.0/vitalAperiodic.csv.gz").as_posix()
    npth = (DATA / "eicu-crd-2.0/nurseCharting.csv.gz").as_posix()
    vitalp = CACHE / "eicu_vitals.parquet"
    gcsp = CACHE / "eicu_gcs.parquet"
    if not cache_fresh(vitalp, CACHE / "eicu_base.parquet"):
        # MAP = invasive arterial (vitalPeriodic.systemicmean) OR non-invasive
        # NIBP (vitalAperiodic.noninvasivemean). Invasive-only coverage was 21.5%;
        # NIBP covers 97.5% and was previously missed (2026-08-04 fix).
        v = con.execute(f"""
          WITH vp AS (
            SELECT b.id, v.observationoffset/60.0 offset_h,
                   CASE WHEN v.heartrate BETWEEN 20 AND 250 THEN v.heartrate END hr,
                   CASE WHEN v.systemicmean BETWEEN 20 AND 200 THEN v.systemicmean END meanbp
            FROM read_csv_auto('{vp}') v JOIN read_parquet('{basep}') b
              ON v.patientunitstayid=b.patientunitstayid
            WHERE v.observationoffset BETWEEN -360 AND 2880
              AND (v.heartrate IS NOT NULL OR v.systemicmean IS NOT NULL)
          ), va AS (
            SELECT b.id, v.observationoffset/60.0 offset_h,
                   NULL AS hr,
                   CASE WHEN v.noninvasivemean BETWEEN 20 AND 200 THEN v.noninvasivemean END meanbp
            FROM read_csv_auto('{apth}') v JOIN read_parquet('{basep}') b
              ON v.patientunitstayid=b.patientunitstayid
            WHERE v.observationoffset BETWEEN -360 AND 2880
              AND v.noninvasivemean IS NOT NULL
          )
          SELECT id, offset_h, max(hr) hr, max(meanbp) "map"
          FROM (SELECT * FROM vp UNION ALL SELECT * FROM va)
          GROUP BY id, offset_h
          HAVING hr IS NOT NULL OR "map" IS NOT NULL
        """).df()
        v = v.rename(columns={"meanbp":"map"})
        save(v, "eicu_vitals.parquet")
    else:
        v = pd.read_parquet(vitalp)
    if not cache_fresh(gcsp, CACHE / "eicu_base.parquet"):
        g = con.execute(f"""
        WITH raw AS (
          SELECT b.id, n.nursingchartoffset/60.0 offset_h,
                 n.nursingchartcelltypevallabel AS lbl,
                 n.nursingchartcelltypevalname AS nm,
                 TRY_CAST(n.nursingchartvalue AS DOUBLE) val
          FROM read_csv_auto('{npth}') n JOIN read_parquet('{basep}') b
            ON n.patientunitstayid=b.patientunitstayid
          WHERE n.nursingchartoffset BETWEEN 0 AND 2880
            AND ( (n.nursingchartcelltypevallabel='Glasgow coma score'
                   AND n.nursingchartcelltypevalname IN ('GCS Total','Eyes','Motor','Verbal'))
                  OR (n.nursingchartcelltypevallabel='Score (Glasgow Coma Scale)'
                      AND n.nursingchartcelltypevalname='Value') )
        ), scored AS (
          SELECT id, offset_h,
            max(CASE WHEN lbl='Glasgow coma score' AND nm='GCS Total'
                     AND val BETWEEN 3 AND 15 THEN val END) gcs_total,
            max(CASE WHEN lbl='Glasgow coma score' AND nm='Eyes'
                     AND val BETWEEN 1 AND 4 THEN val END) eye,
            max(CASE WHEN lbl='Glasgow coma score' AND nm='Motor'
                     AND val BETWEEN 1 AND 6 THEN val END) motor,
            max(CASE WHEN lbl='Glasgow coma score' AND nm='Verbal'
                     AND val BETWEEN 1 AND 5 THEN val END) verbal,
            max(CASE WHEN lbl='Score (Glasgow Coma Scale)' AND nm='Value'
                     AND val BETWEEN 3 AND 15 THEN val END) gcs_alt
          FROM raw GROUP BY id, offset_h
        )
        SELECT id, offset_h,
          coalesce(gcs_total,
                   CASE WHEN eye IS NOT NULL AND motor IS NOT NULL AND verbal IS NOT NULL
                        THEN eye+motor+verbal END,
                   gcs_alt) gcs
        FROM scored
        WHERE gcs_total IS NOT NULL OR
              (eye IS NOT NULL AND motor IS NOT NULL AND verbal IS NOT NULL) OR
              gcs_alt IS NOT NULL
        """).df()
        save(g, "eicu_gcs.parquet")
    else:
        g = pd.read_parquet(gcsp)
    ts = pd.concat([
        v.assign(gcs=np.nan)[["id","offset_h","hr","map","gcs"]],
        g.assign(hr=np.nan,map=np.nan)[["id","offset_h","hr","map","gcs"]]
    ], ignore_index=True)
    tsp = save(ts, "eicu_physiology.parquet")
    base = pd.read_parquet(CACHE / "eicu_base.parquet")
    ana = baseline_from_ts(base, ts)
    ap = save(ana, "eicu_analysis.parquet")
    return coverage("eicu", ana, ts, ap, tsp)


def build_mimic3(con: duckdb.DuckDBPyConnection) -> dict:
    basep = (CACHE / "mimic3_base.parquet").as_posix()
    cep = (DATA / "mimic-iii-1.4/CHARTEVENTS.csv.gz").as_posix()
    outp = CACHE / "mimic3_physiology.parquet"
    if not cache_fresh(outp, CACHE / "mimic3_base.parquet"):
        q = f"""
        WITH x AS (
          SELECT b.id,b.INTIME,c.CHARTTIME,c.ITEMID,c.VALUENUM,
                 date_diff('minute',b.INTIME,c.CHARTTIME)/60.0 offset_h
          FROM read_csv_auto('{cep}',types={{'VALUE':'VARCHAR','VALUENUM':'DOUBLE'}},
                             strict_mode=false,ignore_errors=true) c
          JOIN read_parquet('{basep}') b ON c.ICUSTAY_ID=b.ICUSTAY_ID
          WHERE c.ITEMID IN (198,211,220045,52,456,220052,220181,225312,220739,223900,223901)
            AND c.CHARTTIME BETWEEN b.INTIME-INTERVAL 6 HOUR AND b.INTIME+INTERVAL 48 HOUR
            AND c.VALUENUM IS NOT NULL
        ), at_time AS (
          SELECT id,CHARTTIME,offset_h,
            max(CASE WHEN ITEMID IN (211,220045) AND VALUENUM BETWEEN 20 AND 250 THEN VALUENUM END) hr,
            max(CASE WHEN ITEMID IN (52,456,220052,220181,225312) AND VALUENUM BETWEEN 20 AND 200 THEN VALUENUM END) meanbp,
            max(CASE WHEN ITEMID=198 AND VALUENUM BETWEEN 3 AND 15 THEN VALUENUM END) gcs_total,
            max(CASE WHEN ITEMID=220739 AND VALUENUM BETWEEN 1 AND 4 THEN VALUENUM END) eye,
            max(CASE WHEN ITEMID=223901 AND VALUENUM BETWEEN 1 AND 6 THEN VALUENUM END) motor,
            max(CASE WHEN ITEMID=223900 AND VALUENUM BETWEEN 1 AND 5 THEN VALUENUM END) verbal
          FROM x GROUP BY id,CHARTTIME,offset_h
        )
        SELECT id,offset_h,hr,meanbp AS "map",
          coalesce(gcs_total,CASE WHEN eye IS NOT NULL AND motor IS NOT NULL AND verbal IS NOT NULL
                                  THEN eye+motor+verbal END) gcs
        FROM at_time WHERE hr IS NOT NULL OR meanbp IS NOT NULL OR gcs_total IS NOT NULL OR
                           (eye IS NOT NULL AND motor IS NOT NULL AND verbal IS NOT NULL)
        """
        ts = con.execute(q).df()
        save(ts, "mimic3_physiology.parquet")
    else:
        ts = pd.read_parquet(outp)
    base = pd.read_parquet(CACHE / "mimic3_base.parquet")
    ana = baseline_from_ts(base, ts)
    ap = save(ana, "mimic3_analysis.parquet")
    return coverage("mimic3", ana, ts, ap, outp)


def coverage(db: str, ana: pd.DataFrame, ts: pd.DataFrame, ap: Path, tsp: Path) -> dict:
    eligible = ana.loc[ana.prevalent.eq(0)]
    info = {
        "n_new_user": int(len(eligible)),
        "physiology_rows": int(len(ts)),
        "gcs_coverage": float(eligible.base_gcs.notna().mean()),
        "hr_coverage": float(eligible.base_hr.notna().mean()),
        "map_coverage": float(eligible.base_map.notna().mean()),
        "gcs_after_time0_fraction_among_observed": float(
            eligible.loc[eligible.base_gcs.notna(), "base_gcs_post0"].mean()
        ),
        "postinit_baseline_measurements": {
            v: int(eligible[f"base_{v}_postinit"].sum()) for v in ("gcs","hr","map")
        },
        "analysis_path": str(ap), "analysis_sha256": sha256(ap),
        "physiology_path": str(tsp), "physiology_sha256": sha256(tsp),
        "base_path": str(CACHE/f"{db}_base.parquet"),
        "base_sha256": sha256(CACHE/f"{db}_base.parquet"),
    }
    print(f"DONE={db} n={info['n_new_user']} GCS={info['gcs_coverage']:.3f} "
          f"HR={info['hr_coverage']:.3f} MAP={info['map_coverage']:.3f}")
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", choices=["mimic4","eicu","mimic3","all"], default="all")
    args = parser.parse_args()
    con = duckdb.connect()
    builders = {"mimic4": build_mimic4, "eicu": build_eicu, "mimic3": build_mimic3}
    wanted = builders if args.db == "all" else {args.db: builders[args.db]}
    manifest = {}
    for name, fn in wanted.items():
        print(f"START={name}")
        manifest[name] = fn(con)
    mp = RESULTS / f"02_severity_manifest_{args.db}.json"
    mp.write_text(json.dumps({
        "version":"ccw48_v2_severity_20260801",
        "generated_utc":datetime.now(timezone.utc).isoformat(),
        "script_sha256":sha256(Path(__file__)),
        "databases":manifest,
    },ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"MANIFEST={mp}")


if __name__ == "__main__":
    main()
