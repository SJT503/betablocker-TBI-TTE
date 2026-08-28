#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
================================================================================
patch_17_positive_control_ladder.py
--------------------------------------------------------------------------------
POSITIVE CONTROL: a three-rung tracheostomy ladder that manufactures, then
removes, a KNOWN immortal-time bias inside our own locked pipeline.

WHY THIS SCRIPT EXISTS
--------------------------------------------------------------------------------
The manuscript's whole argument is negative: it shows that a large apparent
benefit of early beta-blockade in TBI is manufactured by survivor bias plus a
systematically anti-conservative analysis pipeline.  A reviewer can always
answer the mirror-image objection:

    "Your pipeline finds nothing.  Maybe your pipeline simply cannot find
     anything.  A null result from an insensitive instrument is not evidence."

Negative controls cannot answer that.  By construction they are supposed to be
null, so a panel of nulls is equally consistent with (a) a well-calibrated
pipeline and (b) a pipeline with no resolving power at all.  Only a POSITIVE
control - an exposure-outcome pair where the direction and rough size of the
bias are known in advance - can separate those two worlds.

The DEVIATION LOG records that the tracheostomy positive-control ladder was
REMOVED from the v3.1 execution plan by PI ruling R6 on 2026-08-26, and that
its absence is a real limitation of the submitted analysis (see DEV-5, section
D5.4).  This script is the deliverable that lets the ladder be re-instated
without touching a single frozen number in the main analysis.

WHY TRACHEOSTOMY
--------------------------------------------------------------------------------
Tracheostomy in mechanically ventilated ICU patients is the textbook generator
of immortal-time bias:

  * it is performed late (typically ICU day 5-14), so a patient must SURVIVE
    long enough to receive it;
  * it is never performed on patients who die early;
  * an "ever-tracheostomy" analysis that assigns exposure at ICU admission
    therefore credits the exposed arm with a long stretch of guaranteed
    event-free person-time it did not earn.

The resulting hazard ratio is spuriously protective, often by a factor of
several.  Correctly handling the exposure as time-varying, or restricting to
patients alive at a landmark, removes most of that bias and moves the estimate
back toward the null.  The direction of travel is not in doubt; only the exact
magnitude is study-specific.

THE LADDER
--------------------------------------------------------------------------------
  Rung 1  naive_everuser
          Exposure = ever received a tracheostomy during the index episode,
          assigned at t = 0 (ICU admission).  Locked ATO weights, locked
          covariate set, locked Poisson person-time model.  This is the
          maximally biased analysis.  EXPECTED: strongly "protective" HR.

  Rung 2  time_varying
          Exposure = tracheostomy at its real timestamp, entered as a
          time-varying covariate through the same person-period split used by
          the main A-line estimator: person-time before the procedure is
          allocated to the UNEXPOSED arm.  Immortal time is returned to where
          it belongs.  Requires a wide eligibility window (--grace-tv, default
          336 h = 14 days) because tracheostomies happen late.
          EXPECTED: HR moves substantially toward the null.

  Rung 3  landmark_weighted
          Among patients alive and still in the index ICU episode at the
          landmark (--landmark, default 168 h = day 7), compare tracheostomy
          before the landmark vs not, following person-time only AFTER the
          landmark.  Locked ATO weights re-estimated for this exposure
          definition.  EXPECTED: HR closest to the null of the three.

All three rungs use the SAME estimator FAMILY - overlap-weighted Poisson
regression on 6-hourly person-time cells, a smooth function of cell start time,
a log person-time offset, and the SAME locked baseline covariate set for the
propensity model - and differ only in DESIGN.

One honest caveat, stated up front rather than buried.  Rung 2 is the locked
A-line estimator applied verbatim (`eng.build_lineA`), whose time axis is the
TREATMENT-INITIATION time, because that is what the clone-censor-weight design
needs.  Rungs 1 and 3 cannot use it unchanged: assigning exposure at a single
instant (t = 0, or the landmark) collapses the initiation-time axis onto one
point, the initiation-time spline becomes undefined, and the model is not
identified.  For those two rungs the person-period frame is therefore built in
this file with the identical 6-hourly cell structure, identical weights and
identical model form, but the smooth term runs over FOLLOW-UP time.  That is a
consequence of the designs, not a discretionary choice: an ever-user design has
no initiation-time variation to adjust for.  Adjusting for follow-up period
does not repair immortal time - a patient who dies at hour 30 is still counted
as unexposed simply because dying early precluded exposure - so rung 1 remains
maximally biased, which is the point.

WHAT THIS SCRIPT DOES *NOT* DO
--------------------------------------------------------------------------------
It does not estimate a causal effect of tracheostomy.  Tracheostomy is not
randomised and rung 3 is still confounded by indication.  The quantity of
interest here is the DIFFERENCE BETWEEN RUNGS, not any single rung.

--------------------------------------------------------------------------------
PRE-COMMITTED INTERPRETATION RULES (P1-P7)
--------------------------------------------------------------------------------
These rules are frozen in this file BEFORE the script is run on real data.
Editing them after seeing a result is scientific misconduct and would have to
be logged as a new deviation.

P1  DIRECTION (primary, binding).  The naive ever-user analysis must be the
    most apparently protective of the three:

        HR(rung 1) < HR(rung 2)   AND   HR(rung 1) < HR(rung 3)

    This, and only this, is the direction that is known a priori: assigning a
    late procedure at time zero gives the exposed arm immortal person-time,
    and both corrections take it away.  Violating P1 is a FAIL.

P1b MONOTONICITY (secondary, non-binding).  Full ordering

        HR(rung 1) < HR(rung 2) < HR(rung 3)

    is reported but is deliberately NOT required.  Rungs 2 and 3 remove
    immortal time by different routes - time-varying allocation versus
    conditioning on survival to the landmark - and there is no a priori reason
    why one must always sit closer to the null than the other.  Pre-committing
    to a strict three-way ordering would be pre-committing to something the
    biology does not guarantee.  Failure of P1b alone downgrades to PARTIAL.

P2  MAGNITUDE.  Correcting immortal time must at least double the hazard
    ratio:

        max( HR(rung 2), HR(rung 3) ) / HR(rung 1)  >=  2.0

    Failure of P2 alone downgrades to PARTIAL.

    VERDICT LATTICE
        FAIL     : P1 violated.
        PARTIAL  : P1 holds, but P1b or P2 fails.
        PASS     : P1 and P1b and P2 all hold.

P3  NO CALIBRATION TO THE PRIOR.  Published tracheostomy ladders in other ICU
    cohorts have reported roughly 0.03 -> 0.08 -> 0.14 across an analogous
    sequence.  Those numbers come from a DIFFERENT set of databases and a
    different case mix.  They are printed by this script as non-binding
    historical context ONLY.  The pass/fail decision is defined purely by the
    internal contrast P1/P2.  Absolute agreement with 0.03/0.08/0.14 is NOT
    required, NOT tested, and MUST NOT be used to tune the landmark, the grace
    window, the covariate set, the tracheostomy definition, or anything else.

P4  EXTRACTION GATE.  `--verify-extraction` must be run first and must pass.
    It refuses to proceed if
        - fewer than 30 exposed patients are found for any rung, or
        - the median time from ICU admission to tracheostomy is below 24 h
          (implausible; suggests the timestamp is not the procedure time), or
        - the median time to tracheostomy exceeds 21 days (suggests episode
          linkage failure).
    A failed gate means the code matched the wrong records; it does NOT mean
    the positive control failed.

P5  STANDARD ERRORS.  All intervals come from a patient-level cluster
    bootstrap (--B, default 200) that resamples patients and rebuilds the
    weighted person-time cells, reusing the validated implementation in
    patch_16.  The model-based GLM standard error is reported as a diagnostic
    ratio only and is never used for inference.

P6  REPORTING OBLIGATION.  All three rungs are reported whatever happens,
    including on FAIL.  A FAIL is not a null finding to be dropped: it would
    mean the pipeline cannot recover a bias signal whose direction is known a
    priori, which is itself material information about the sensitivity of
    every other estimate in the paper, and must be written into Limitations.
    Specifically:
        PASS    -> Results: the pipeline demonstrably detects and removes a
                   known immortal-time bias, so the null beta-blocker result
                   is not attributable to an insensitive pipeline.
        PARTIAL -> Results, with the magnitude shortfall stated explicitly.
        FAIL    -> Limitations: the sensitivity of the pipeline to
                   design-induced bias could not be demonstrated.

P7  DRY-RUN STAMP.  `--dryrun` runs on synthetic data, prints every line with
    a [DRYRUN] prefix and a DRYRUN_DO_NOT_CITE stamp, and writes nothing.  No
    dry-run number may appear in the manuscript.

--------------------------------------------------------------------------------
!!! VERIFY BEFORE RUN !!!  TRACHEOSTOMY EXTRACTION IS UNVERIFIED
--------------------------------------------------------------------------------
The SQL below was written from the published MIMIC-IV and eICU-CRD schema
documentation.  It has NOT been executed against the real tables, because this
machine holds no patient-level data.  Codes and column names MUST be checked
against the local build before any result is used.

HOW THE TABLES ARE ADDRESSED.  duckdb.connect() opens an EMPTY in-memory
database with no catalogue, so a bare `FROM procedures_icd` would fail with
"Table with name procedures_icd does not exist".  Every source table is
therefore addressed through a read_csv_auto()/read_parquet() table function
over the file on disk, exactly as scripts/13_calibration_v31.py does for
hosp/prescriptions.csv.gz and medication.csv.gz.  Roots come from DATA[db] and
can be overridden with --data-root; candidate file names (.csv.gz / .csv /
.parquet, plus the camel-cased eICU respiratoryCare) are probed in order and a
missing file raises before any query runs.  Column and code definitions remain
unverified:

  MIMIC-IV
    hosp.procedures_icd    ICD-9  31.1, 31.21, 31.29
                           ICD-10-PCS  0B110*, 0B113*, 0B114*  (tracheostomy)
      -> WARNING: procedures_icd carries `chartdate` only (DATE precision, no
         time of day).  Using it alone quantises time-to-tracheostomy to whole
         days and can put the procedure fractionally before ICU admission.
    icu.procedureevents    itemid for "Tracheostomy" (check d_items;
                           commonly 225448 / 225792-family in v2.x builds)
      -> has a true starttime.  PREFERRED when available.
    This script takes the EARLIER of the two when both exist, and records which
    source supplied each timestamp.

  eICU-CRD
    treatment.treatmentstring  LIKE '%tracheostomy%'  (offset in minutes)
    respiratorycare.airwaytype LIKE '%Tracheostomy%'  (offset in minutes)
    -> both are documentation events rather than a procedure log; the earliest
       matching offset is used and the match strings are printed for review.

If the local build differs, do not patch the SQL blind: use --trach-csv to
supply an externally validated table with columns
    id_col , trach_h  (hours from ICU admission; NaN = never)
and the rest of the script is unchanged.  --trach-csv is the recommended path.

--------------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------------
    # 0. always first
    python patch_17_positive_control_ladder.py --dryrun

    # 1. check the extraction before trusting anything
    #    (add --data-root if the PhysioNet files are not under DATA[db])
    python patch_17_positive_control_ladder.py --db mimic4 --verify-extraction
    python patch_17_positive_control_ladder.py --db eicu   --verify-extraction \
           --data-root "E:\TBI subtype\data\eicu-crd-2.0"

    # 2. run the ladder
    python patch_17_positive_control_ladder.py --db mimic4 --B 200
    python patch_17_positive_control_ladder.py --db eicu   --B 200

    # or with an externally validated exposure table
    python patch_17_positive_control_ladder.py --db mimic4 \
           --trach-csv path/to/mimic4_trach.csv --B 200

Outputs (real mode):
    results/v31_patch17_positive_control_{db}.json
    results/v31_patch17_trach_extraction_{db}.csv

Runtime, fixed-nuisance mode, B=200: roughly 20-40 min per database.
--nuisance refit multiplies that by about 4.
================================================================================
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import norm  # noqa: F401  (kept for explicit Z provenance)

Z = 1.959963984540054                     # scipy.stats.norm.ppf(0.975)
SEED = 20260828
HORIZON = 28.0 * 24                       # 672 h, identical to the main analysis
DT = 6.0                                  # person-period width, identical
GRACE_MAIN = 48.0                         # main-analysis grace window
GRACE_TV_DEFAULT = 336.0                  # 14 d, rung 2 eligibility window
LANDMARK_DEFAULT = 168.0                  # 7 d, rung 3 landmark
MIN_EXPOSED = 30                          # P4
TRACH_MEDIAN_MIN_H = 24.0                 # P4
TRACH_MEDIAN_MAX_H = 21.0 * 24            # P4
MAGNITUDE_FLOOR = 2.0                     # P2
HISTORICAL_PRIOR = (0.03, 0.08, 0.14)     # P3: context only, never a target

RUNGS = ("rung1_naive_everuser", "rung2_time_varying", "rung3_landmark_weighted")

DB_OFFSET = {"mimic4": 1, "eicu": 2}
OUTCOME = {"mimic4": "d28", "eicu": "hosp"}
IDCOL = {"mimic4": "hadm_id", "eicu": "patientunitstayid"}


# =========================================================================== #
# !!! VERIFY BEFORE RUN !!!  extraction SQL
# =========================================================================== #
# Raw-source roots, mirroring scripts/13_calibration_v31.py.  Override with
# --data-root when the local build lives elsewhere.
DATA = {"mimic4": r"E:\TBI subtype\data\mimic-iv-3.1",
        "eicu":   r"E:\TBI subtype\data\eicu-crd-2.0"}

# The DuckDB connection opened here is an EMPTY in-memory database: it has no
# attached catalogue and therefore NO bare table names.  Every source table is
# addressed through a read_csv_auto()/read_parquet() table function over the
# file on disk, exactly as scripts/13_calibration_v31.py does for
# prescriptions/medication.  Candidate file names are tried in order because
# PhysioNet ships eICU with camel-cased names and local builds are often
# converted to parquet.
RAW_TABLE_FILES = {
    ("mimic4", "procedures_icd"): ("hosp/procedures_icd.csv.gz",
                                   "hosp/procedures_icd.csv",
                                   "hosp/procedures_icd.parquet"),
    ("mimic4", "procedureevents"): ("icu/procedureevents.csv.gz",
                                    "icu/procedureevents.csv",
                                    "icu/procedureevents.parquet"),
    ("mimic4", "d_items"): ("icu/d_items.csv.gz",
                            "icu/d_items.csv",
                            "icu/d_items.parquet"),
    ("eicu", "treatment"): ("treatment.csv.gz",
                            "treatment.csv",
                            "treatment.parquet"),
    ("eicu", "respiratorycare"): ("respiratoryCare.csv.gz",
                                  "respiratorycare.csv.gz",
                                  "respiratoryCare.csv",
                                  "respiratorycare.csv",
                                  "respiratoryCare.parquet",
                                  "respiratorycare.parquet"),
}


class ExtractionSourceMissing(RuntimeError):
    """Raised when a raw source file cannot be located on disk."""


def _duck_source(db: str, table: str, data_root) -> str:
    """Return a DuckDB table-function expression for one raw source table.

    Never returns a bare table name: an in-memory duckdb.connect() has no
    catalogue, so `FROM procedures_icd` would raise "Table with name
    procedures_icd does not exist".
    """
    base = Path(data_root)
    cands = RAW_TABLE_FILES[(db, table)]
    for rel in cands:
        p = base / rel
        if p.exists():
            lit = str(p).replace("\\", "/").replace("'", "''")
            fn = "read_parquet" if p.suffix.lower() == ".parquet" else "read_csv_auto"
            return f"{fn}('{lit}')"
    tried = "\n    ".join(str(base / rel) for rel in cands)
    raise ExtractionSourceMissing(
        f"cannot locate the {db} source table '{table}'. Tried:\n    {tried}\n"
        f"Fix --data-root, or bypass the SQL entirely with --trach-csv.")


def sql_trach_mimic4_icd(data_root: str) -> str:
    src = _duck_source("mimic4", "procedures_icd", data_root)
    # ICD-coded tracheostomy, DATE precision only (chartdate).
    # ICD-9-CM 31.1 / 31.21 / 31.29 are stored undotted as 311 / 3121 / 3129.
    # ICD-10-PCS 0B11* = Bypass Trachea (tracheostomy).
    return f"""
SELECT p.hadm_id,
       trim(p.icd_code)  AS icd_code,
       p.icd_version,
       p.chartdate
FROM   {src} p
WHERE  (CAST(p.icd_version AS INTEGER) = 9
        AND (trim(p.icd_code) LIKE '311%' OR trim(p.icd_code) LIKE '312%'))
   OR  (CAST(p.icd_version AS INTEGER) = 10
        AND upper(trim(p.icd_code)) LIKE '0B11%')
"""


def sql_trach_mimic4_events(data_root: str) -> str:
    src_pe = _duck_source("mimic4", "procedureevents", data_root)
    src_di = _duck_source("mimic4", "d_items", data_root)
    # charted tracheostomy procedure with a real starttime
    return f"""
SELECT pe.hadm_id,
       pe.itemid,
       di.label,
       pe.starttime
FROM   {src_pe} pe
JOIN   {src_di} di ON di.itemid = pe.itemid
WHERE  lower(di.label) LIKE '%tracheostomy%'
    OR lower(di.label) LIKE '%trach%tube%'
"""


def sql_trach_eicu_treatment(data_root: str) -> str:
    src = _duck_source("eicu", "treatment", data_root)
    return f"""
SELECT t.patientunitstayid,
       t.treatmentstring,
       t.treatmentoffset
FROM   {src} t
WHERE  lower(t.treatmentstring) LIKE '%tracheostomy%'
"""


def sql_trach_eicu_resp(data_root: str) -> str:
    src = _duck_source("eicu", "respiratorycare", data_root)
    return f"""
SELECT r.patientunitstayid,
       r.airwaytype,
       r.respcarestatusoffset AS offset_min
FROM   {src} r
WHERE  lower(r.airwaytype) LIKE '%tracheostom%'
"""


# =========================================================================== #
# 1.  exposure extraction
# =========================================================================== #
def extract_trach(con, d0, db: str, data_root=None, verbose: bool = True):
    """Return (trach_h Series aligned to d0, audit DataFrame).

    !!! VERIFY BEFORE RUN !!!  See the module docstring.  Every branch prints
    the row counts and the distinct matched strings so the operator can confirm
    that the right records were captured before any estimate is produced.

    `con` is expected to be an empty in-memory DuckDB connection; all source
    tables are addressed as read_csv_auto()/read_parquet() table functions over
    files under `data_root` (default DATA[db]).  If the local build differs,
    use --trach-csv rather than patching this SQL blind.
    """
    import pandas as pd

    if data_root is None:
        data_root = DATA[db]

    key = IDCOL[db]
    n = len(d0)
    src = pd.Series([""] * n, index=d0.index, dtype=object)
    hours = pd.Series(np.full(n, np.nan), index=d0.index, dtype=float)
    audit_rows = []

    def _report(tag, df, strcol=None):
        msg = f"  [{db}] {tag}: {len(df)} rows, {df[key].nunique()} distinct stays"
        print(msg, flush=True)
        if strcol is not None and len(df):
            vals = sorted(df[strcol].astype(str).str.strip().unique())[:25]
            for v in vals:
                print(f"      matched: {v}", flush=True)
        audit_rows.append(dict(source=tag, rows=int(len(df)),
                               distinct_stays=int(df[key].nunique())))

    def _run(tag: str, sql_builder):
        """Execute one source query, converting every failure into an
        actionable message that points at --trach-csv."""
        try:
            sql = sql_builder(data_root)
        except ExtractionSourceMissing as e:
            raise SystemExit(
                f"[{db}] tracheostomy extraction aborted while resolving "
                f"'{tag}':\n  {e}") from e
        try:
            return con.execute(sql).df()
        except Exception as e:                       # duckdb.Error and friends
            raise SystemExit(
                f"[{db}] tracheostomy extraction SQL failed on '{tag}'.\n"
                f"  DuckDB said: {type(e).__name__}: {e}\n"
                f"  SQL was:\n{sql}\n"
                "  This SQL is UNVERIFIED (see the module docstring). Do not "
                "patch it blind against a differing local schema: validate the "
                "exposure externally and re-run with\n"
                f"      --trach-csv <file with columns {IDCOL[db]},trach_h>"
            ) from e

    if db == "mimic4":
        icd = _run("procedures_icd", sql_trach_mimic4_icd)
        _report("procedures_icd", icd, "icd_code")
        ev = _run("procedureevents x d_items", sql_trach_mimic4_events)
        _report("procedureevents", ev, "label")

        base = d0[[key, "intime"]].copy()
        base["intime"] = pd.to_datetime(base["intime"])

        cand = []
        if len(icd):
            a = icd.merge(base, on=key, how="inner")
            # chartdate is a DATE: take 12:00 as the within-day anchor so the
            # quantisation error is symmetric rather than systematically early.
            a["t"] = (pd.to_datetime(a.chartdate) + pd.Timedelta(hours=12) - a.intime
                      ).dt.total_seconds() / 3600.0
            a["src"] = "procedures_icd"
            cand.append(a[[key, "t", "src"]])
        if len(ev):
            b = ev.merge(base, on=key, how="inner")
            b["t"] = (pd.to_datetime(b.starttime) - b.intime).dt.total_seconds() / 3600.0
            b["src"] = "procedureevents"
            cand.append(b[[key, "t", "src"]])
    else:
        tr = _run("treatment", sql_trach_eicu_treatment)
        _report("treatment", tr, "treatmentstring")
        rc = _run("respiratoryCare", sql_trach_eicu_resp)
        _report("respiratorycare", rc, "airwaytype")

        cand = []
        if len(tr):
            a = tr.rename(columns={"treatmentoffset": "off"})
            a["t"] = pd.to_numeric(a["off"], errors="coerce") / 60.0
            a["src"] = "treatment"
            cand.append(a[[key, "t", "src"]])
        if len(rc):
            b = rc.rename(columns={"offset_min": "off"})
            b["t"] = pd.to_numeric(b["off"], errors="coerce") / 60.0
            b["src"] = "respiratorycare"
            cand.append(b[[key, "t", "src"]])

    if not cand:
        print(f"  [{db}] NO tracheostomy records matched - extraction FAILED",
              flush=True)
        return hours, pd.DataFrame(audit_rows)

    allc = pd.concat(cand, ignore_index=True)
    allc = allc[np.isfinite(pd.to_numeric(allc["t"], errors="coerce"))]
    allc = allc[allc["t"] >= 0]
    if not len(allc):
        print(f"  [{db}] all matched records had non-positive/missing offsets",
              flush=True)
        return hours, pd.DataFrame(audit_rows)

    first = allc.sort_values("t").groupby(key, as_index=False).first()
    m = d0[[key]].merge(first, on=key, how="left")
    hours = pd.to_numeric(m["t"], errors="coerce")
    hours.index = d0.index
    src = m["src"].fillna("").to_numpy()

    if verbose:
        got = np.isfinite(hours.to_numpy())
        print(f"  [{db}] linked tracheostomy timestamp for {int(got.sum())} of "
              f"{n} analysis patients", flush=True)
        for s in sorted(set(src[got])):
            print(f"      timestamp source {s}: {int((src[got] == s).sum())}",
                  flush=True)
    audit = pd.DataFrame(audit_rows)
    return hours, audit


def extraction_gate(trach_h, d0, grace_tv: float, landmark: float,
                    db: str) -> dict:
    """Rule P4.  Returns a dict with `ok` plus every number behind the verdict."""
    import pandas as pd

    t = pd.to_numeric(trach_h, errors="coerce").to_numpy(float)
    got = np.isfinite(t)
    n_ever = int(got.sum())
    med = float(np.median(t[got])) if n_ever else float("nan")
    q = (np.percentile(t[got], [10, 25, 50, 75, 90]).tolist()
         if n_ever else [float("nan")] * 5)

    # per-rung exposed counts under each design
    end = pd.to_numeric(d0.episode_end_h, errors="coerce").to_numpy(float)
    death = pd.to_numeric(d0.death_h, errors="coerce").to_numpy(float)
    known_death = np.isfinite(death) & (death >= 0)
    if db == "eicu":
        known_death &= (pd.to_numeric(d0.hosp_death, errors="coerce")
                        .fillna(0).to_numpy() == 1)

    n1 = n_ever
    n2 = int(np.sum(got & (t <= np.minimum(grace_tv, np.clip(end, 0, None)))
                    & ((~known_death) | (t < death))))
    at_risk = (end > landmark) & ((~known_death) | (death > landmark))
    n3 = int(np.sum(at_risk & got & (t <= landmark)))

    reasons = []
    if min(n1, n2, n3) < MIN_EXPOSED:
        reasons.append(f"exposed count below {MIN_EXPOSED} in at least one rung "
                       f"(rung1={n1}, rung2={n2}, rung3={n3})")
    if not np.isfinite(med):
        reasons.append("no tracheostomy timestamps at all")
    else:
        if med < TRACH_MEDIAN_MIN_H:
            reasons.append(f"median time-to-tracheostomy {med:.1f} h < "
                           f"{TRACH_MEDIAN_MIN_H:.0f} h (timestamp implausible)")
        if med > TRACH_MEDIAN_MAX_H:
            reasons.append(f"median time-to-tracheostomy {med:.1f} h > "
                           f"{TRACH_MEDIAN_MAX_H:.0f} h (linkage implausible)")
    return dict(ok=not reasons, reasons=reasons, n_ever=n1,
                n_exposed_rung1=n1, n_exposed_rung2=n2, n_exposed_rung3=n3,
                n_at_risk_landmark=int(at_risk.sum()),
                median_trach_h=med,
                trach_h_percentiles={"p10": q[0], "p25": q[1], "p50": q[2],
                                     "p75": q[3], "p90": q[4]},
                n_analysis=int(len(d0)))


# =========================================================================== #
# 2.  rung 3 person-period construction (landmark)
# =========================================================================== #
def compact_periods(pp, P: int):
    """Make the period index contiguous and rebuild `cell`.

    `eng.build_lineA` sets P = period.max() + 1.  In the main analysis the
    eligibility window is 48 h, so all nine 6-hourly initiation periods are
    populated and the index is already contiguous.  Rung 2 widens the window to
    two weeks, so many initiation periods are empty; `spline_xcell` then builds
    its grid over the OBSERVED periods only, len(gb) < P, and the boolean cell
    mask no longer lines up with the design matrix.  Compacting the index
    changes nothing about the design - `spline_xcell` reads the grid's tstart
    values, not the period numbers - it only restores the length invariant
    len(gb) == P that the cell algebra assumes.
    """
    obs = sorted(pp.period.unique())
    if len(obs) == P and obs[0] == 0 and obs[-1] == P - 1:
        return pp, P
    remap = {v: i for i, v in enumerate(obs)}
    pp = pp.copy()
    pp["period"] = pp.period.map(remap).astype(int)
    P = len(obs)
    pp["cell"] = pp.tx.to_numpy(int) * P + pp.period.to_numpy(int)
    return pp, P


def build_fixed_arm_pp(d, db: str, outcome: str, arm: np.ndarray, t0: float,
                       ccw):
    """Person-period frame for a design whose arm is FIXED at a single instant.

    Used by rung 1 (t0 = 0, arm = ever-tracheostomy) and rung 3 (t0 = the
    landmark, arm = tracheostomy before the landmark).  Follow-up runs from t0
    to the patient's natural end, split into DT-wide periods counted from t0,
    so the cell structure, the event allocation and the offset are identical in
    form to `eng.build_lineA`; only the meaning of the time axis differs
    (follow-up time rather than initiation time - see the module docstring).

    Returns (pp, P).
    """
    import pandas as pd

    od = ccw.outcome_definition(d, db, outcome)
    ev, evt = od["event"], od["event_time"]
    comp, compt, nend = od["competing"], od["competing_time"], od["natural_end"]
    ftime = np.minimum(np.asarray(nend, float), HORIZON)
    arm = np.asarray(arm, int)

    rows = []
    for i in range(len(d)):
        fin = float(ftime[i])
        if not np.isfinite(fin) or fin <= t0 + 1e-9:
            continue
        a_i = int(arm[i])
        k, cur = 0, float(t0)
        while cur < fin - 1e-9:
            nxt = min(fin, t0 + (k + 1) * DT)
            last = nxt >= fin - 1e-9
            rows.append((i, a_i, cur, nxt,
                         int(last and ev[i] == 1 and t0 < evt[i] <= fin + 1e-9),
                         int(last and comp[i] == 1 and t0 < compt[i] <= fin + 1e-9),
                         k))
            cur, k = nxt, k + 1
    pp = pd.DataFrame(rows, columns=["pid", "tx", "tstart", "tstop",
                                     "event", "competing", "period"])
    if not len(pp):
        raise RuntimeError("fixed-arm person-period frame is empty")
    P = int(pp.period.max()) + 1
    pp["cell"] = pp.tx.to_numpy(int) * P + pp.period.to_numpy(int)
    return compact_periods(pp, P)


# =========================================================================== #
# 3.  the ladder
# =========================================================================== #
def run_rung(rung: str, eng, sm, ccw, d0, trach_h, db: str, outcome: str,
             grace_tv: float, landmark: float, B: int, nuisance: str,
             bootstrap_control) -> dict:
    """Build the design for one rung and run the locked weighted Poisson fit."""
    import pandas as pd

    d = d0.copy().reset_index(drop=True)
    t = pd.to_numeric(trach_h, errors="coerce").reset_index(drop=True)

    if rung == "rung1_naive_everuser":
        # exposure assigned at time zero for anyone who is EVER tracheostomised
        early = np.isfinite(t.to_numpy(float)).astype(int)
        d["init_h"] = np.where(early == 1, 0.0, np.nan)
        grace = GRACE_MAIN
        ppA, P = build_fixed_arm_pp(d, db, outcome, early, 0.0, ccw)
        design_note = ("ever-tracheostomy assigned at ICU admission; immortal "
                       "time deliberately mis-allocated to the exposed arm; "
                       "cell time axis = follow-up time")

    elif rung == "rung2_time_varying":
        d["init_h"] = t.to_numpy(float)
        grace = grace_tv
        early = ccw.eligible_start(d, grace).to_numpy(int)
        ppA, P = eng.build_lineA(d, db, grace, outcome, ccw)
        ppA, P = compact_periods(ppA, P)
        design_note = (f"tracheostomy at its real timestamp, time-varying, "
                       f"eligibility window {grace:.0f} h; pre-procedure "
                       f"person-time allocated to the unexposed arm; locked "
                       f"eng.build_lineA verbatim, cell time axis = "
                       f"initiation time")

    elif rung == "rung3_landmark_weighted":
        end = pd.to_numeric(d.episode_end_h, errors="coerce").to_numpy(float)
        death = pd.to_numeric(d.death_h, errors="coerce").to_numpy(float)
        known_death = np.isfinite(death) & (death >= 0)
        if db == "eicu":
            known_death &= (pd.to_numeric(d.hosp_death, errors="coerce")
                            .fillna(0).to_numpy() == 1)
        at_risk = (end > landmark) & ((~known_death) | (death > landmark))
        d = d.loc[at_risk].copy().reset_index(drop=True)
        t = t.loc[at_risk].reset_index(drop=True)
        d["init_h"] = t.to_numpy(float)
        grace = landmark
        early = ccw.eligible_start(d, landmark).to_numpy(int)
        ppA, P = build_fixed_arm_pp(d, db, outcome, early, landmark, ccw)
        design_note = (f"landmark at {landmark:.0f} h; restricted to patients "
                       f"alive and still in the index episode at the landmark; "
                       f"arm fixed at the landmark; follow-up starts there; "
                       f"cell time axis = follow-up time")
    else:
        raise ValueError(rung)

    n_exposed = int(np.sum(early))
    if n_exposed < MIN_EXPOSED:
        return dict(rung=rung, ok=False, n=len(d), n_exposed=n_exposed,
                    reason=f"exposed<{MIN_EXPOSED}", design_note=design_note)

    xcellA, gbA = eng.spline_xcell(ppA, P)
    rng = np.random.default_rng([SEED, DB_OFFSET[db], RUNGS.index(rung) + 1])
    t0 = time.time()
    br = bootstrap_control(eng, sm, d, early, ppA, P, gbA, B, rng,
                           nuisance=nuisance)

    lo = br["log_hr"] - Z * br["se_boot"]
    hi = br["log_hr"] + Z * br["se_boot"]
    return dict(
        rung=rung, ok=True, design_note=design_note,
        n=int(len(d)), n_exposed=n_exposed, n_periods=int(P),
        grace_or_landmark_h=float(grace),
        log_hr=float(br["log_hr"]), hr=float(math.exp(br["log_hr"])),
        se_boot=float(br["se_boot"]), se_model=float(br["se_model"]),
        se_boot_over_se_model=(float(br["se_boot"] / br["se_model"])
                               if br["se_model"] > 0 else float("nan")),
        ci=[float(math.exp(lo)), float(math.exp(hi))],
        bootstrap_B=int(br["n_reps"]), bootstrap_ok=int(br["n_ok"]),
        conv_rate=float(br["conv_rate"]), nuisance=nuisance,
        elapsed_seconds=float(time.time() - t0),
    )


def apply_rules(rungs: dict) -> dict:
    """Rules P1, P1b and P2, evaluated exactly as pre-committed."""
    ok = [r for r in RUNGS if rungs.get(r, {}).get("ok")]
    if len(ok) < 3:
        return dict(verdict="INCONCLUSIVE", P1_direction=None,
                    P1b_monotonic=None, P2_magnitude=None,
                    reason=f"only {len(ok)} of 3 rungs estimable: {ok}")
    h1, h2, h3 = (rungs[r]["hr"] for r in RUNGS)
    p1 = bool(h1 < h2 and h1 < h3)                       # binding
    p1b = bool(h1 < h2 < h3)                             # non-binding
    ratio = max(h2, h3) / h1 if h1 > 0 else float("nan")
    p2 = bool(np.isfinite(ratio) and ratio >= MAGNITUDE_FLOOR)
    if not p1:
        verdict = "FAIL"
    elif p1b and p2:
        verdict = "PASS"
    else:
        verdict = "PARTIAL"
    return dict(verdict=verdict, P1_direction=p1, P1b_monotonic=p1b,
                P2_magnitude=p2, hr_ladder=[h1, h2, h3],
                hr_ratio_best_correction_over_rung1=float(ratio),
                magnitude_floor=MAGNITUDE_FLOOR,
                historical_prior_context_only=list(HISTORICAL_PRIOR))


def verdict_text(res: dict) -> str:
    db = res.get("database", "?")
    lines = []
    for r in RUNGS:
        x = res["rungs"].get(r, {})
        if not x.get("ok"):
            lines.append(f"[{db}] {r:26s} NOT ESTIMABLE ({x.get('reason','?')})")
            continue
        lines.append(
            f"[{db}] {r:26s} n={x['n']:5d} exposed={x['n_exposed']:5d}  "
            f"HR={x['hr']:.4f} [{x['ci'][0]:.4f}, {x['ci'][1]:.4f}]  "
            f"se_boot={x['se_boot']:.4f}  se_boot/se_model={x['se_boot_over_se_model']:.2f}")
    v = res["rules"]
    lines.append(f"[{db}] P1  direction  (HR1 < HR2 and HR1 < HR3): "
                 f"{v.get('P1_direction')}   [binding]")
    lines.append(f"[{db}] P1b monotonic  (HR1 < HR2 < HR3): "
                 f"{v.get('P1b_monotonic')}   [non-binding]")
    if "hr_ratio_best_correction_over_rung1" in v:
        lines.append(f"[{db}] P2  magnitude (max(HR2,HR3)/HR1 >= "
                     f"{MAGNITUDE_FLOOR}): {v.get('P2_magnitude')}  (ratio "
                     f"{v['hr_ratio_best_correction_over_rung1']:.2f})")
    lines.append(f"[{db}] LADDER VERDICT = {v['verdict']}")
    lines.append(f"[{db}] P3 reminder: historical context {HISTORICAL_PRIOR} comes "
                 "from other cohorts and was NOT used in this decision.")
    if v["verdict"] == "PASS":
        lines.append(f"[{db}] P6 -> Results: the pipeline detects and removes a "
                     "known immortal-time bias.")
    elif v["verdict"] == "PARTIAL":
        short = []
        if v.get("P1b_monotonic") is False:
            short.append("the two corrections do not order monotonically")
        if v.get("P2_magnitude") is False:
            short.append(f"the correction does not reach the pre-committed "
                         f"{MAGNITUDE_FLOOR}-fold floor")
        lines.append(f"[{db}] P6 -> Results, stating explicitly that " +
                     " and ".join(short) + ".")
    else:
        lines.append(f"[{db}] P6 -> Limitations: pipeline sensitivity to "
                     "design-induced bias NOT demonstrated. Report anyway.")
    return "\n".join(lines)


# =========================================================================== #
# 4.  real run
# =========================================================================== #
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _get_bootstrap_control():
    """Reuse the validated cluster bootstrap from patch_16 (rule P5)."""
    here = Path(__file__).resolve().parent
    p16 = here / "patch_16_negctrl_se_bootstrap.py"
    if not p16.exists():
        raise SystemExit(
            "patch_16_negctrl_se_bootstrap.py must sit next to this file: rule "
            "P5 requires the same validated cluster-bootstrap implementation.")
    return _load("p16", p16).bootstrap_control


def run_real(db: str, root: Path, B: int, nuisance: str, grace_tv: float,
             landmark: float, trach_csv: Path | None,
             verify_only: bool, data_root: str | None = None) -> dict:
    import duckdb
    import pandas as pd
    import statsmodels.api as sm

    scripts = root / "scripts"
    ccw = _load("ccw", scripts / "03_run_ccw.py")
    eng = _load("eng", scripts / "06c_outer_boot_mp_v31.py")

    cache, results = root / "cache", root / "results"
    outcome = OUTCOME[db]
    key = IDCOL[db]

    d0 = pd.read_parquet(cache / f"{db}_analysis_v2.2.parquet")
    d0 = d0[d0.prevalent.eq(0)].copy().reset_index(drop=True)
    print(f"[{db}] analysis cohort n={len(d0)} (new users, prevalent excluded)",
          flush=True)

    if trach_csv is not None:
        ext = pd.read_csv(trach_csv)
        if key not in ext.columns or "trach_h" not in ext.columns:
            raise SystemExit(f"--trach-csv must contain columns '{key}' and 'trach_h'")
        trach_h = d0[[key]].merge(ext[[key, "trach_h"]], on=key, how="left")["trach_h"]
        trach_h.index = d0.index
        audit = pd.DataFrame([dict(source=str(trach_csv), rows=len(ext),
                                   distinct_stays=int(ext[key].nunique()))])
        print(f"[{db}] exposure supplied externally from {trach_csv}", flush=True)
    else:
        droot = data_root or DATA[db]
        con = duckdb.connect()          # empty in-memory DB: no bare table names
        print(f"[{db}] !!! VERIFY BEFORE RUN !!! running unverified extraction SQL",
              flush=True)
        print(f"[{db}] raw-source root = {droot}", flush=True)
        try:
            trach_h, audit = extract_trach(con, d0, db, data_root=droot)
        finally:
            con.close()

    gate = extraction_gate(trach_h, d0, grace_tv, landmark, db)
    print(f"[{db}] P4 extraction gate: {'PASS' if gate['ok'] else 'FAIL'}", flush=True)
    for k2 in ("n_analysis", "n_ever", "n_exposed_rung1", "n_exposed_rung2",
               "n_exposed_rung3", "n_at_risk_landmark", "median_trach_h"):
        print(f"        {k2} = {gate[k2]}", flush=True)
    print(f"        time-to-tracheostomy percentiles (h) = "
          f"{gate['trach_h_percentiles']}", flush=True)
    for r in gate["reasons"]:
        print(f"        REASON: {r}", flush=True)

    results.mkdir(exist_ok=True)
    ext_out = results / f"v31_patch17_trach_extraction_{db}.csv"
    pd.DataFrame({key: d0[key].to_numpy(),
                  "trach_h": pd.to_numeric(trach_h, errors="coerce").to_numpy()
                  }).to_csv(ext_out, index=False)
    print(f"[{db}] extraction written -> {ext_out}", flush=True)

    if verify_only:
        print(f"[{db}] --verify-extraction only; no ladder run.", flush=True)
        return dict(database=db, gate=gate, audit=audit.to_dict("records"),
                    verify_only=True)
    if not gate["ok"]:
        raise SystemExit(f"[{db}] P4 gate failed; refusing to run the ladder. "
                         "Fix the extraction, do not relax the gate.")

    bootstrap_control = _get_bootstrap_control()
    rungs = {}
    for r in RUNGS:
        print(f"[{db}] --- {r} ---", flush=True)
        rungs[r] = run_rung(r, eng, sm, ccw, d0, trach_h, db, outcome,
                            grace_tv, landmark, B, nuisance, bootstrap_control)
        x = rungs[r]
        if x["ok"]:
            print(f"      HR={x['hr']:.4f} [{x['ci'][0]:.4f}, {x['ci'][1]:.4f}] "
                  f"({x['elapsed_seconds']:.0f}s)", flush=True)
        else:
            print(f"      not estimable: {x['reason']}", flush=True)

    res = dict(database=db, analysis_version="ccw48_v3.1_patch17_positive_control_ladder",
               dryrun=False, outcome=outcome, grace_tv_h=grace_tv,
               landmark_h=landmark, bootstrap_B=B, nuisance=nuisance, seed=SEED,
               gate=gate, audit=audit.to_dict("records"), rungs=rungs,
               rules=apply_rules(rungs),
               generated_utc=datetime.now(timezone.utc).isoformat())
    out = results / f"v31_patch17_positive_control_{db}.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(verdict_text(res), flush=True)
    print(f"[{db}] -> {out}", flush=True)
    return res


# =========================================================================== #
# 5.  dry run -- SYNTHETIC ONLY
# =========================================================================== #
class _FakeCCW:
    """Minimal ccw stand-in: same contracts as 03_run_ccw.py."""

    @staticmethod
    def db_spec(db):
        return {"dt": DT}

    @staticmethod
    def eligible_start(d, grace):
        import pandas as pd
        deadline = np.minimum(grace, d["episode_end_h"].clip(lower=0))
        elig = d.init_h.notna() & d.init_h.ge(0) & d.init_h.le(deadline)
        known_death = d.death_h.notna() & d.death_h.ge(0)
        elig &= (~known_death) | d.init_h.lt(d.death_h)
        return pd.Series(elig.to_numpy(bool), index=d.index)

    @staticmethod
    def outcome_definition(d, db, outcome):
        ev = d.d28.fillna(0).astype(int).to_numpy()
        import pandas as pd
        et = np.where(ev == 1, pd.to_numeric(d.death_h, errors="coerce"), np.inf)
        et = np.where(np.isfinite(et), np.clip(et, 1e-6, HORIZON), np.inf)
        return dict(event=ev, event_time=et,
                    competing=np.zeros(len(d), int),
                    competing_time=np.repeat(np.inf, len(d)),
                    natural_end=np.minimum(HORIZON,
                                           d.episode_end_h.to_numpy(float)))


class _FakeEng:
    """Minimal engine stand-in reproducing build_lineA / spline_xcell / PS."""

    @staticmethod
    def locked_ps_matrix(d):
        return d[["x1", "x2"]]

    @staticmethod
    def fit_prob(x, y):
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=100.0, solver="lbfgs", max_iter=2000,
                               random_state=SEED)
        m.fit(x, y)
        return np.clip(m.predict_proba(x)[:, 1], 0.005, 0.995)

    @staticmethod
    def build_lineA(d0, db, grace, outcome, ccw):
        import pandas as pd
        od = ccw.outcome_definition(d0, db, outcome)
        ev, evt = od["event"], od["event_time"]
        nend = od["natural_end"]
        early = ccw.eligible_start(d0, grace).to_numpy(bool)
        init = pd.to_numeric(d0.init_h, errors="coerce").to_numpy(float)
        ftime = np.minimum(nend, HORIZON)
        rows = []
        for i in range(len(d0)):
            fin = ftime[i]
            if not np.isfinite(fin) or fin <= 0:
                continue
            start_tx = early[i] and np.isfinite(init[i]) and init[i] < fin - 1e-9
            cut_u = init[i] if start_tx else fin
            rows.append((i, 0, 0.0, cut_u,
                         int(ev[i] == 1 and 0 < evt[i] <= cut_u + 1e-9), 0))
            if start_tx:
                rows.append((i, 1, init[i], fin,
                             int(ev[i] == 1 and evt[i] <= fin + 1e-9), 0))
        pp = pd.DataFrame(rows, columns=["pid", "tx", "tstart", "tstop",
                                         "event", "competing"])
        pp["period"] = (pp.tstart / DT).astype(int)
        P = int(pp.period.max()) + 1
        pp["cell"] = pp.tx.to_numpy(int) * P + pp.period.to_numpy(int)
        return pp, P

    @staticmethod
    def spline_xcell(pp, P):
        import pandas as pd
        import statsmodels.api as sm
        grid = pp.groupby("period", as_index=False).agg(tstart=("tstart", "min"))
        gb = pd.DataFrame({"s0": grid.tstart.to_numpy() / 24.0})
        gb["s1"] = gb.s0 ** 2
        cells = []
        for arm in (0, 1):
            x = pd.DataFrame({"arm": np.repeat(float(arm), len(grid))})
            for c in gb.columns:
                x[c] = gb[c].to_numpy()
            cells.append(sm.add_constant(x, has_constant="add"))
        return pd.concat(cells, ignore_index=True), gb


def _synth_cohort(n: int, rng):
    """Synthetic ICU cohort with a REAL immortal-time mechanism built in.

    Tracheostomy can only be received by patients who are still alive at the
    procedure time, so an ever-user analysis MUST look protective.  Nothing in
    the data-generating process makes tracheostomy causally beneficial: the
    survival hazard does not depend on tracheostomy at all.
    """
    import pandas as pd

    x1 = rng.normal(0, 1, n)
    x2 = rng.binomial(1, 0.4, n)
    base_rate = np.exp(-5.4 + 0.35 * x1 + 0.25 * x2)      # per hour
    tdeath = rng.exponential(1.0 / base_rate)
    tdisch = rng.exponential(320.0, n)
    episode_end = np.minimum(np.minimum(tdeath, tdisch), HORIZON)

    # tracheostomy proposal time; only realised if the patient is still alive
    prop = rng.lognormal(mean=np.log(150.0), sigma=0.55, size=n)
    wants = rng.random(n) < (0.30 + 0.10 * x2)
    got = wants & (prop < np.minimum(tdeath, tdisch))
    trach_h = np.where(got, prop, np.nan)

    d28 = (tdeath <= HORIZON).astype(int)
    return pd.DataFrame(dict(
        hadm_id=np.arange(n), x1=x1, x2=x2,
        death_h=np.where(d28 == 1, tdeath, np.nan),
        d28=d28, episode_end_h=episode_end,
        hosp_death=d28, prevalent=0)), pd.Series(trach_h)


def run_dryrun(n: int = 1500, B: int = 40) -> dict:
    """Exercise every code path on synthetic data.  DRYRUN_DO_NOT_CITE."""
    import pandas as pd
    import statsmodels.api as sm

    print("[DRYRUN] synthetic cohort with a built-in immortal-time mechanism "
          "-- DRYRUN_DO_NOT_CITE", flush=True)
    rng = np.random.default_rng(SEED)
    d0, trach_h = _synth_cohort(n, rng)
    ccw, eng = _FakeCCW(), _FakeEng()
    bootstrap_control = _get_bootstrap_control()

    checks = []

    gate = extraction_gate(trach_h, d0, GRACE_TV_DEFAULT, LANDMARK_DEFAULT, "mimic4")
    checks.append((f"P4 gate runs and reports counts "
                   f"(ever={gate['n_ever']}, r2={gate['n_exposed_rung2']}, "
                   f"r3={gate['n_exposed_rung3']}, median={gate['median_trach_h']:.0f} h)",
                   gate["n_ever"] > MIN_EXPOSED))

    bad = pd.Series(np.where(np.isfinite(trach_h.to_numpy()), 1.0, np.nan))
    gate_bad = extraction_gate(bad, d0, GRACE_TV_DEFAULT, LANDMARK_DEFAULT, "mimic4")
    checks.append(("P4 gate rejects an implausible 1-hour median timestamp",
                   (not gate_bad["ok"]) and any("median" in r for r in gate_bad["reasons"])))

    dlm = d0.assign(init_h=trach_h.to_numpy())
    arm3 = ccw.eligible_start(dlm, LANDMARK_DEFAULT).to_numpy(int)
    pp3, P3 = build_fixed_arm_pp(dlm, "mimic4", "d28", arm3, LANDMARK_DEFAULT, ccw)
    ok_lm = (pp3.tstart.min() >= LANDMARK_DEFAULT - 1e-9 and
             pp3.period.min() == 0 and
             pp3.period.nunique() == P3 and
             pp3.groupby("pid").tx.nunique().max() == 1 and
             pp3.groupby("pid").event.sum().max() <= 1)
    checks.append((f"landmark person-period well formed "
                   f"(P={P3}, rows={len(pp3)}, arms fixed per patient, "
                   f"<=1 event per patient)", bool(ok_lm)))

    arm1 = np.isfinite(trach_h.to_numpy(float)).astype(int)
    pp1, P1_ = build_fixed_arm_pp(dlm, "mimic4", "d28", arm1, 0.0, ccw)
    od1 = ccw.outcome_definition(dlm, "mimic4", "d28")
    fin1 = np.minimum(np.asarray(od1["natural_end"], float), HORIZON)
    expect_ev = int(np.sum((od1["event"] == 1) & (od1["event_time"] > 0) &
                           (od1["event_time"] <= fin1 + 1e-9) & (fin1 > 1e-9)))
    # person-time must also be conserved: sum of cell widths == sum of fin
    expect_pt = float(np.sum(fin1[fin1 > 1e-9]))
    got_pt = float((pp1.tstop - pp1.tstart).sum())
    ok_ev = (int(pp1.event.sum()) == expect_ev and
             int(pp1.groupby("pid").event.sum().max()) <= 1 and
             abs(got_pt - expect_pt) < 1e-6 and
             pp1.period.min() == 0 and pp1.period.nunique() == P1_)
    checks.append((f"rung-1 person-period conserves events and person-time "
                   f"(events {int(pp1.event.sum())}/{expect_ev}, "
                   f"person-time {got_pt:.1f}/{expect_pt:.1f} h, P={P1_})",
                   bool(ok_ev)))

    rungs = {}
    for r in RUNGS:
        rungs[r] = run_rung(r, eng, sm, ccw, d0, trach_h, "mimic4", "d28",
                            GRACE_TV_DEFAULT, LANDMARK_DEFAULT, B, "fixed",
                            bootstrap_control)
        x = rungs[r]
        print(f"[DRYRUN] {r:26s} " +
              (f"n={x['n']} exposed={x['n_exposed']} HR={x['hr']:.4f} "
               f"[{x['ci'][0]:.4f}, {x['ci'][1]:.4f}]" if x["ok"]
               else f"NOT ESTIMABLE ({x['reason']})"), flush=True)
    checks.append(("all three rungs estimable on synthetic data",
                   all(rungs[r]["ok"] for r in RUNGS)))

    rules = apply_rules(rungs)
    # On this DGP tracheostomy has NO causal effect, so the only thing that can
    # move the estimate across rungs is the immortal time the design does or
    # does not give away.  Rung 1 must therefore be the most "protective".
    if all(rungs[r]["ok"] for r in RUNGS):
        h1, h2, h3 = (rungs[r]["hr"] for r in RUNGS)
        checks.append((f"synthetic rung1 HR ({h1:.3f}) is the most protective "
                       f"(rung2 {h2:.3f}, rung3 {h3:.3f})",
                       bool(h1 < h2 and h1 < h3)))
        checks.append((f"apply_rules returns a legal verdict "
                       f"({rules['verdict']})",
                       rules["verdict"] in ("PASS", "PARTIAL", "FAIL")))

    res = dict(database="DRYRUN", rungs=rungs, rules=rules)
    print("", flush=True)
    for label, ok in checks:
        print(f"[DRYRUN] {'PASS' if ok else 'FAIL'}  {label}", flush=True)
    print("", flush=True)
    for line in verdict_text(res).splitlines():
        print(line, flush=True)          # db == "DRYRUN", already stamped
    all_ok = all(o for _, o in checks)
    print("", flush=True)
    print(f"[DRYRUN] {'ALL CHECKS PASS' if all_ok else 'SOME CHECKS FAILED'} "
          "-- DRYRUN_DO_NOT_CITE: none of the numbers above are study results.",
          flush=True)
    return dict(dryrun=True, all_checks_pass=bool(all_ok),
                checks=[(l, bool(o)) for l, o in checks],
                synthetic_result=res, stamp="DRYRUN_DO_NOT_CITE")


# =========================================================================== #
# 6.  CLI
# =========================================================================== #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("USAGE")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", choices=sorted(OUTCOME), help="database (real run)")
    ap.add_argument("--root", default=r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2",
                    help="project ROOT containing scripts/, cache/, results/")
    ap.add_argument("--B", type=int, default=200,
                    help="cluster-bootstrap replicates per rung (rule P5)")
    ap.add_argument("--nuisance", choices=["fixed", "refit"], default="fixed")
    ap.add_argument("--grace-tv", type=float, default=GRACE_TV_DEFAULT,
                    help="rung 2 eligibility window, hours")
    ap.add_argument("--landmark", type=float, default=LANDMARK_DEFAULT,
                    help="rung 3 landmark, hours")
    ap.add_argument("--data-root", default=None,
                    help="raw PhysioNet source root for the extraction SQL "
                         f"(defaults: mimic4={DATA['mimic4']!r}, "
                         f"eicu={DATA['eicu']!r}); ignored with --trach-csv")
    ap.add_argument("--trach-csv", default=None,
                    help="externally validated exposure table "
                         "(columns: <id>, trach_h); RECOMMENDED")
    ap.add_argument("--verify-extraction", action="store_true",
                    help="run only the P4 extraction gate and exit")
    ap.add_argument("--dryrun", action="store_true",
                    help="synthetic code-path validation; writes nothing")
    a = ap.parse_args(argv)

    if a.dryrun:
        out = run_dryrun()
        return 0 if out["all_checks_pass"] else 1
    if not a.db:
        ap.error("--db is required unless --dryrun is used")
    run_real(a.db, Path(a.root), a.B, a.nuisance, a.grace_tv, a.landmark,
             Path(a.trach_csv) if a.trach_csv else None, a.verify_extraction,
             data_root=a.data_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
