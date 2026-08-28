"""Construct complete continuous ICU episodes for CCW48 v2.2 (outcome-blind).

v2.2 rewrite (2026-08-04). Changes vs the v2.1/old-v2.2 version (invalidated by
Codex review 2026-08-03):
  1. Main gap threshold 1 h (previously 24 h). A subsequent ICU stay of the same
     hospitalization with gap <= 1 h is an administrative transfer; larger gaps
     are true discharges and re-admissions and split the episode. 6 h / 24 h are
     run as sensitivity definitions.
  2. MIMIC-IV/MIMIC-III: the index ICU stay is located by its exact stay id
     (stay_id / ICUSTAY_ID), not by assuming it is the first stay of the
     hospitalization. Forward merging starts from that row.
  3. eICU: episodes are rebuilt from patienthealthsystemstayid + unitvisitnumber
     + unitstaytype. A subsequent unit stay within the same health-system stay
     is merged only if unitstaytype == 'transfer' (an ICU-to-ICU transfer);
     readmit / stepdown / other / admit split the episode. Because eICU
     admission/discharge offsets are offsets relative to hospital admission and
     their absolute baseline is unreliable (negative gaps are common), the
     episode end is computed as icu_los_h(index) + sum of durations of the
     merged transfer stays; the gap concept is replaced by the transfer
     semantics itself. The old code treated every eligible patient as a single
     unit stay and ignored all 629 multi-unit-stay health-system stays.

Outcome-blind: reads no outcome variable and writes no effect.

Outputs (cache/):
  {db}_analysis_v2.2.parquet           main definition (gap <= 1 h; eICU transfer rule)
  {db}_analysis_v2.2_gap6h.parquet     sensitivity (MIMIC-IV/III only)
  {db}_analysis_v2.2_gap24h.parquet    sensitivity (MIMIC-IV/III only)
Diagnostics: results/02c_episode_build_v2.2.json
"""
from __future__ import annotations
import sys
import hashlib
import json
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2")
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
DATA = Path(r"E:\TBI subtype\data")
MAIN_GAP_H = 1.0
SENS_GAPS_H = [6.0, 24.0]

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ICU_SUFFIX = ("ICU",)  # eICU unittype values are e.g. 'Med-Surg ICU', 'Neuro ICU', 'CTICU'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _forward_merge(seq: pd.DataFrame, idx_pos: int, gap_h: float) -> tuple[pd.Timestamp, int]:
    """Merge forward from row idx_pos of `seq` (columns: intime, outtime, hadm key).
    Returns (episode_end, n_stays_in_episode). Stops at the first gap > gap_h or
    at the hospitalization boundary (same-subject same-hadm stays only).
    The episode start is the index stay's intime (time zero)."""
    subj = seq.loc[idx_pos, "subject_id"]
    hadm = seq.loc[idx_pos, "hadm_id"]
    end = seq.loc[idx_pos, "outtime"]
    n = 1
    for i in range(idx_pos + 1, len(seq)):
        if seq.loc[i, "subject_id"] != subj or seq.loc[i, "hadm_id"] != hadm:
            break
        gap = (seq.loc[i, "intime"] - seq.loc[idx_pos, "outtime"]).total_seconds() / 3600
        if gap <= gap_h:
            end = seq.loc[i, "outtime"]
            n += 1
            idx_pos = i  # subsequent gaps measured from the merged stay's outtime
        else:
            break
    return end, n


def episode_mimic4(con: duckdb.DuckDBPyConnection, d: pd.DataFrame, gap_h: float) -> tuple[pd.DataFrame, dict]:
    base = (DATA / "mimic-iv-3.1").as_posix()
    stays = con.execute(f"""
        SELECT stay_id, subject_id, hadm_id, intime, outtime
        FROM read_csv_auto('{base}/icu/icustays.csv.gz')
    """).df()
    stays["intime"] = pd.to_datetime(stays["intime"])
    stays["outtime"] = pd.to_datetime(stays["outtime"])
    keys = d[["subject_id", "hadm_id"]].drop_duplicates()
    stays = stays.merge(keys, on=["subject_id", "hadm_id"])
    stays = stays.sort_values(["subject_id", "hadm_id", "intime"]).reset_index(drop=True)
    cohort = d[["id", "subject_id", "hadm_id", "stay_id", "intime"]]
    idx_map = stays.set_index("stay_id")
    ep_map, index_not_first = {}, 0
    for _, row in cohort.iterrows():
        sid = row["stay_id"]
        if sid not in idx_map.index:
            continue
        pos = stays.index[stays["stay_id"] == sid][0]
        if pos != stays.index[stays["subject_id"].eq(row["subject_id"]) & stays["hadm_id"].eq(row["hadm_id"])][0]:
            index_not_first += 1
        end, n = _forward_merge(stays, pos, gap_h)
        ep_map[sid] = (end, n)
    eps = pd.DataFrame([{"stay_id": s, "episode_end": en, "episode_stays": n}
                        for s, (en, n) in ep_map.items()])
    out = d.merge(eps, on="stay_id", how="left")
    out["episode_end_h"] = (out["episode_end"] - out["intime"]).dt.total_seconds() / 3600
    out["episode_stays"] = out["episode_stays"].fillna(1).astype(int)
    out["episode_merged"] = out["episode_stays"] > 1
    diag = {
        "cohort_n": int(len(out)),
        "episode_merged_gt1": int(out["episode_merged"].sum()),
        "gap_split_single": int((out["episode_stays"] == 1).sum()),
        "episode_end_lt_first_outtime": int((out["episode_end_h"] < out["icu_los_h"] - 1e-9).sum()),
        "index_not_first_stay": index_not_first,
        "gap_threshold_h": gap_h,
    }
    return out, diag


def episode_mimic3(con: duckdb.DuckDBPyConnection, d: pd.DataFrame, gap_h: float) -> tuple[pd.DataFrame, dict]:
    base = (DATA / "mimic-iii-1.4").as_posix()
    stays = con.execute(f"""
        SELECT ICUSTAY_ID, SUBJECT_ID, HADM_ID, INTIME, OUTTIME
        FROM read_csv_auto('{base}/ICUSTAYS.csv.gz')
    """).df()
    stays["INTIME"] = pd.to_datetime(stays["INTIME"])
    stays["OUTTIME"] = pd.to_datetime(stays["OUTTIME"])
    keys = d[["SUBJECT_ID", "HADM_ID"]].drop_duplicates()
    stays = stays.merge(keys, on=["SUBJECT_ID", "HADM_ID"])
    stays = stays.sort_values(["SUBJECT_ID", "HADM_ID", "INTIME"]).reset_index(drop=True)
    stays = stays.rename(columns={"SUBJECT_ID": "subject_id", "HADM_ID": "hadm_id",
                                  "INTIME": "intime", "OUTTIME": "outtime"})
    cohort = d[["id", "SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "INTIME"]]
    idx_map = stays.set_index("ICUSTAY_ID")
    ep_map, index_not_first = {}, 0
    for _, row in cohort.iterrows():
        sid = row["ICUSTAY_ID"]
        if sid not in idx_map.index:
            continue
        pos = stays.index[stays["ICUSTAY_ID"] == sid][0]
        first_pos = stays.index[stays["subject_id"].eq(row["SUBJECT_ID"]) & stays["hadm_id"].eq(row["HADM_ID"])][0]
        if pos != first_pos:
            index_not_first += 1
        end, n = _forward_merge(stays, pos, gap_h)
        ep_map[sid] = (end, n)
    eps = pd.DataFrame([{"ICUSTAY_ID": s, "episode_end": en, "episode_stays": n}
                        for s, (en, n) in ep_map.items()])
    out = d.merge(eps, on="ICUSTAY_ID", how="left")
    out["episode_end_h"] = (out["episode_end"] - out["INTIME"]).dt.total_seconds() / 3600
    out["episode_stays"] = out["episode_stays"].fillna(1).astype(int)
    out["episode_merged"] = out["episode_stays"] > 1
    diag = {
        "cohort_n": int(len(out)),
        "episode_merged_gt1": int(out["episode_merged"].sum()),
        "gap_split_single": int((out["episode_stays"] == 1).sum()),
        "episode_end_lt_first_outtime": int((out["episode_end_h"] < out["icu_los_h"] - 1e-9).sum()),
        "index_not_first_stay": index_not_first,
        "gap_threshold_h": gap_h,
    }
    return out, diag


def episode_eicu(con: duckdb.DuckDBPyConnection, d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Rebuild eICU episodes from health-system stays. Merge subsequent unit
    stays within the same patienthealthsystemstayid when unitstaytype is
    'transfer' (ICU-to-ICU transfer). readmit / stepdown / other / admit split
    the episode. episode_end_h = icu_los_h(index) + sum of durations of merged
    transfer stays (offsets' absolute baseline is unreliable; durations are
    self-consistent)."""
    base = (DATA / "eicu-crd-2.0").as_posix()
    pat = con.execute(f"""
        SELECT patientunitstayid, patienthealthsystemstayid, unitvisitnumber,
               unitstaytype, unittype, hospitaladmitoffset, unitdischargeoffset
        FROM read_csv_auto('{base}/patient.csv.gz')
    """).df()
    pat = pat.drop_duplicates("patientunitstayid")
    phs_ids = set(d["patienthealthsystemstayid"])
    sub = pat[pat["patienthealthsystemstayid"].isin(phs_ids)].copy()
    sub = sub.sort_values(["patienthealthsystemstayid", "unitvisitnumber"]).reset_index(drop=True)
    # eICU offsets are minutes relative to *each* unit admission, so a unit
    # stay's own duration is unitdischargeoffset (not minus hospitaladmitoffset,
    # which is the hospital-admission lead-in; bug fixed 2026-08-04).
    sub["dur_h"] = sub["unitdischargeoffset"] / 60.0

    cohort = d[["id", "patientunitstayid", "patienthealthsystemstayid", "icu_los_h"]].copy()
    index_visit = pat.set_index("patientunitstayid")["unitvisitnumber"]
    cohort["index_visit"] = cohort["patientunitstayid"].map(index_visit)

    phs_groups = sub.groupby("patienthealthsystemstayid", sort=False)
    eps, multi_unit_hs, n_transfers_merged = {}, 0, 0
    for _, row in cohort.iterrows():
        phs = row["patienthealthsystemstayid"]
        g = phs_groups.get_group(phs).reset_index(drop=True)
        pos = int(g["patientunitstayid"].eq(row["patientunitstayid"]).values.argmax())
        if len(g) > 1:
            multi_unit_hs += 1
        end_h = row["icu_los_h"]
        n = 1
        for i in range(pos + 1, len(g)):
            r2 = g.iloc[i]
            if r2["unitstaytype"] == "transfer" and r2["unittype"].endswith(ICU_SUFFIX):
                end_h += r2["dur_h"]
                n += 1
                n_transfers_merged += 1
            else:
                break
        eps[row["patientunitstayid"]] = (end_h, n)
    eps_df = pd.DataFrame([{"patientunitstayid": s, "episode_end_h": en, "episode_stays": n}
                           for s, (en, n) in eps.items()])
    out = d.merge(eps_df, on="patientunitstayid", how="left")
    out["episode_end_h"] = out["episode_end_h"].fillna(out["icu_los_h"])
    out["episode_stays"] = out["episode_stays"].fillna(1).astype(int)
    out["episode_merged"] = out["episode_stays"] > 1
    diag = {
        "cohort_n": int(len(out)),
        "cohort_health_system_stays": int(out["patienthealthsystemstayid"].nunique()),
        "health_system_stays_gt1_unit": multi_unit_hs,
        "episode_merged_gt1": int(out["episode_merged"].sum()),
        "gap_split_single": int((out["episode_stays"] == 1).sum()),
        "transfers_merged_total": n_transfers_merged,
        "episode_end_lt_first_outtime": int((out["episode_end_h"] < out["icu_los_h"] - 1e-9).sum()),
        "gap_threshold_h": None,  # gap semantics replaced by transfer rule (see docstring)
    }
    return out, diag


def main() -> None:
    con = duckdb.connect()
    diags = {}

    # MIMIC-IV / MIMIC-III: main (1 h) + sensitivity (6 h, 24 h)
    for db, fn in (("mimic4", episode_mimic4), ("mimic3", episode_mimic3)):
        d = pd.read_parquet(CACHE / f"{db}_analysis.parquet")
        main_out, main_diag = fn(con, d, MAIN_GAP_H)
        main_out.to_parquet(CACHE / f"{db}_analysis_v2.2.parquet", index=False)
        diags[db] = {"main_gap1h": main_diag}
        for g in SENS_GAPS_H:
            out, diag = fn(con, d, g)
            out.to_parquet(CACHE / f"{db}_analysis_v2.2_gap{g:g}h.parquet", index=False)
            diags[db][f"sens_gap{g:g}h"] = diag
        print(f"DONE={db} main_merged={main_diag['episode_merged_gt1']} "
              f"sens6h={diags[db]['sens_gap6h']['episode_merged_gt1']} "
              f"sens24h={diags[db]['sens_gap24h']['episode_merged_gt1']} "
              f"end_lt_first={main_diag['episode_end_lt_first_outtime']}")

    # eICU: single definition (transfer rule)
    de = pd.read_parquet(CACHE / "eicu_analysis.parquet")
    eout, ediag = episode_eicu(con, de)
    eout.to_parquet(CACHE / "eicu_analysis_v2.2.parquet", index=False)
    diags["eicu"] = {"main_transfer_rule": ediag}
    print(f"DONE=eicu merged={ediag['episode_merged_gt1']} "
          f"phs_gt1={ediag['health_system_stays_gt1_unit']} "
          f"transfers={ediag['transfers_merged_total']} "
          f"end_lt_first={ediag['episode_end_lt_first_outtime']}")

    out_json = {
        "script_sha256": _sha256(Path(__file__)),
        "main_gap_h": MAIN_GAP_H,
        "sensitivity_gaps_h": SENS_GAPS_H,
        "databases": diags,
    }
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "02c_episode_build_v2.2.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, default=str)
    print("EPISODE_BUILD_OK")


if __name__ == "__main__":
    main()
