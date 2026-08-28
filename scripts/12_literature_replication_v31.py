"""CCW48 v3.1 Step 1-2: literature replication (Zhang 2025 shape) on the v3.1 cohort.

Faithful elements (Zhang 2025, Front Pharmacol, doi 10.3389/fphar.2025.1465657):
  - Exposure: ANY beta-blocker within 72 h of ICU admission, THEIR exact drug list
    (metoprolol/atenolol/propranolol/esmolol/nadolol/bisoprolol/betaxolol/acebutolol;
    NO carvedilol), regardless of route.
  - Analysis ladder: crude Cox -> multivariable Cox -> 1:1 nearest-neighbour PSM
    (caliper 0.05 x SD of logit PS) -> post-PSM Cox (+IPW-Cox), SMD reported.
Documented deviations (DEVIATION LOG 2026-08-26 audit):
  - Cohort = v3.1 fresh cohort (no 24 h stay threshold; TBI not restricted to
    first-3 diagnoses) — we replicate the ANALYSIS SHAPE, not their cohort.
  - Covariates mapped to available fields; first-24 h labs extracted fresh;
    MIMIC-IV SOFA/APSIII not replicated (cost > value); eICU uses in-database
    apache score. Missing values: median + indicator (Zhang unspecified).
  - eICU outcome = in-hospital death within 28 d (discharge alive censored);
    MIMIC-IV = 28 d all-cause.
Output: results/v31_step12_literep_{db}.json
"""
from __future__ import annotations
import argparse, importlib.util, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2")
CACHE = ROOT/'cache'; RESULTS = ROOT/'results'
sp = importlib.util.spec_from_file_location('ccw', ROOT/'scripts/03_run_ccw.py')
ccw = importlib.util.module_from_spec(sp); sp.loader.exec_module(ccw)
ZHANG_DRUGS = ("metoprolol", "atenolol", "propranolol", "esmolol", "nadolol",
               "bisoprolol", "betaxolol", "acebutolol")
DATA = {"mimic4": r"E:\TBI subtype\data\mimic-iv-3.1", "eicu": r"E:\TBI subtype\data\eicu-crd-2.0"}
H = 672.0

def contains(f, values):
    return " OR ".join(f"lower({f}) LIKE '%{v}%'" for v in values)

def extract_zhang_exposure_mimic4(con, d):
    base = DATA['mimic4']
    ids = d[['hadm_id', 'stay_id', 'subject_id', 'intime']].copy()
    ids['intime'] = pd.to_datetime(ids.intime)
    ids.to_parquet(ROOT/'cache/_tmp_litrep_ids.parquet', index=False)
    q = f"""
    WITH coh AS (SELECT hadm_id, intime FROM read_parquet('{ROOT}/cache/_tmp_litrep_ids.parquet'))
    SELECT p.hadm_id,
           MIN(CASE WHEN p.starttime >= coh.intime AND p.starttime < coh.intime + INTERVAL 72 HOUR
                    THEN p.starttime END) AS z_bb_t
    FROM read_csv_auto('{base}/hosp/prescriptions.csv.gz', types={{'starttime':'TIMESTAMP'}}) p
    JOIN coh USING (hadm_id)
    WHERE ({contains('p.drug', ZHANG_DRUGS)})
    GROUP BY p.hadm_id
    """
    z = con.execute(q).fetchdf()
    return z

def extract_zhang_exposure_eicu(con, d):
    base = DATA['eicu']
    d[['patientunitstayid']].to_parquet(ROOT/'cache/_tmp_litrep_ids.parquet', index=False)
    q = f"""
    WITH coh AS (SELECT patientunitstayid FROM read_parquet('{ROOT}/cache/_tmp_litrep_ids.parquet'))
    SELECT m.patientunitstayid,
           MIN(CASE WHEN m.drugstartoffset > 0 AND m.drugstartoffset <= 4320
                    THEN m.drugstartoffset END) AS z_bb_min
    FROM read_csv_auto('{base}/medication.csv.gz') m
    JOIN coh USING (patientunitstayid)
    WHERE coalesce(m.drugordercancelled, false) = false AND ({contains('m.drugname', ZHANG_DRUGS)})
    GROUP BY m.patientunitstayid
    """
    return con.execute(q).fetchdf()

LABS_M4 = {  # itemid: name  (WBC, BUN, Cr, Na, K, Platelets-coag proxy)
    "wbc": "(50930, 51301, 51300)", "bun": "(51006, 51491)", "creat": "(50912, 50913)",
    "sodium": "(50983, 50824, 52458)", "potassium": "(50971, 50822, 52452)",
    "platelets": "(51265, 50855)",
}
LABS_EICU = {"wbc": "%wbc x 1000%", "bun": "%urea nitrogen%", "creat": "%creatinine%",
             "sodium": "%sodium%", "potassium": "%potassium%", "platelets": "%platelet x 1000%"}

def extract_labs_mimic4(con, d):
    base = DATA['mimic4']
    ids = d[['hadm_id', 'intime']].copy(); ids['intime'] = pd.to_datetime(ids.intime)
    ids.to_parquet(ROOT/'cache/_tmp_litrep_ids.parquet', index=False)
    sel = ",\n".join(
        f"avg(CASE WHEN le.itemid IN {ids_} THEN le.valuenum END) AS {nm}"
        for nm, ids_ in LABS_M4.items())
    q = f"""
    WITH coh AS (SELECT hadm_id, intime FROM read_parquet('{ROOT}/cache/_tmp_litrep_ids.parquet'))
    SELECT le.hadm_id, {sel}
    FROM read_csv_auto('{base}/hosp/labevents.csv.gz') le JOIN coh USING (hadm_id)
    WHERE le.charttime >= coh.intime AND le.charttime < coh.intime + INTERVAL 24 HOUR
      AND le.valuenum IS NOT NULL
    GROUP BY le.hadm_id
    """
    return con.execute(q).fetchdf()

def extract_labs_eicu(con, d):
    base = DATA['eicu']
    d[['patientunitstayid']].to_parquet(ROOT/'cache/_tmp_litrep_ids.parquet', index=False)
    sel = ",\n".join(
        f"avg(CASE WHEN lower(l.labname) LIKE '{pat}' THEN try_cast(l.labresult AS DOUBLE) END) AS {nm}"
        for nm, pat in LABS_EICU.items())
    q = f"""
    WITH coh AS (SELECT patientunitstayid FROM read_parquet('{ROOT}/cache/_tmp_litrep_ids.parquet'))
    SELECT l.patientunitstayid, {sel}
    FROM read_csv_auto('{base}/lab.csv.gz') l JOIN coh USING (patientunitstayid)
    WHERE l.labresultoffset > 0 AND l.labresultoffset <= 1440
    GROUP BY l.patientunitstayid
    """
    return con.execute(q).fetchdf()

def extract_race_mimic4(con, d):
    q = f"""
    SELECT a.hadm_id,
           CASE WHEN lower(a.race) LIKE '%white%' THEN 1 ELSE 0 END AS white
    FROM read_csv_auto('{DATA["mimic4"]}/hosp/admissions.csv.gz') a
    WHERE a.hadm_id IN (SELECT hadm_id FROM read_parquet('{ROOT}/cache/_tmp_litrep_ids.parquet'))
    """
    return con.execute(q).fetchdf()

def build_frame(db):
    d = pd.read_parquet(CACHE/f'{db}_analysis_v2.2.parquet')
    d = d[d.prevalent.eq(0)].copy().reset_index(drop=True)
    con = duckdb.connect()
    if db == 'mimic4':
        z = extract_zhang_exposure_mimic4(con, d)
        d = d.merge(z, on='hadm_id', how='left')
        d['z_bb72'] = d.z_bb_t.notna().astype(int)
        d['z_init_h'] = (pd.to_datetime(d.z_bb_t) - pd.to_datetime(d.intime)).dt.total_seconds()/3600
        labs = extract_labs_mimic4(con, d); d = d.merge(labs, on='hadm_id', how='left')
        race = extract_race_mimic4(con, d); d = d.merge(race, on='hadm_id', how='left')
    else:
        z = extract_zhang_exposure_eicu(con, d)
        d = d.merge(z, on='patientunitstayid', how='left')
        d['z_bb72'] = d.z_bb_min.notna().astype(int)
        d['z_init_h'] = d.z_bb_min/60.0
        labs = extract_labs_eicu(con, d); d = d.merge(labs, on='patientunitstayid', how='left')
        d['white'] = (d.ethnicity.astype(str).str.lower() == 'caucasian').astype(int)
    con.close()
    return d

def covars(d, db):
    X = pd.DataFrame(index=d.index)
    X['age'] = pd.to_numeric(d.age, errors='coerce')
    X['male'] = d.male.astype(float)
    X['white'] = d.white.astype(float) if 'white' in d else 0.0
    for v, cols in {'hr': ['base_hr_post0', 'base_hr'], 'map': ['base_map_post0', 'base_map'],
                    'gcs': ['base_gcs_post0', 'base_gcs']}.items():
        z = pd.to_numeric(d[cols[0]], errors='coerce')
        z = z.fillna(pd.to_numeric(d[cols[1]], errors='coerce'))
        X[v] = z
    for v in ['wbc', 'bun', 'creat', 'sodium', 'potassium', 'platelets']:
        X[v] = pd.to_numeric(d[v], errors='coerce')
    for v in ['chf', 'htn', 'diabetes', 'renal']:
        X[v] = pd.to_numeric(d[v], errors='coerce').fillna(0)
    X['comorbidity_count'] = pd.to_numeric(d.comorbidity_count, errors='coerce')
    X['mechvent'] = pd.to_numeric(d.baseline_mechvent, errors='coerce').fillna(0)
    X['vaso'] = pd.to_numeric(d.baseline_vasopressor, errors='coerce').fillna(0)
    if db == 'eicu':
        X['apache'] = pd.to_numeric(d.apache, errors='coerce')
    for c in list(X.columns):
        if X[c].notna().sum() == 0:      # 全缺失列直接弃用
            X = X.drop(columns=c)
        elif X[c].isna().any():
            X[c+'_miss'] = X[c].isna().astype(float)
            X[c] = X[c].fillna(X[c].median())
    return X

def outcomes(d, db, grace=0):
    od = ccw.outcome_definition(d, db, 'd28' if db == 'mimic4' else 'hosp')
    ev = od['event']; ftime = np.minimum(od['natural_end'], H)
    return ev.astype(int), np.maximum(ftime, 1e-6)

def cox_python(rows, cluster=None):
    """Piecewise-exponential Poisson = discrete-time Cox; returns log HR + SE + p."""
    y = rows['ev'].astype(float)
    x = sm.add_constant(rows[['tx']].astype(float), has_constant='add')
    m = sm.GLM(y, x, family=sm.families.Binomial(), offset=np.log(rows['risktime']))
    fit = m.fit(maxiter=200, disp=0)
    b = fit.params['tx']; se = fit.bse['tx']
    return dict(log_hr=float(b), se=float(se), hr=float(np.exp(b)),
                ci=[float(np.exp(b-1.96*se)), float(np.exp(b+1.96*se))],
                p=float(2*pnorm_neg(abs(b/se))))

def pnorm_neg(z):
    from math import erf, sqrt
    return 1-0.5*(1+erf(z/sqrt(2)))

def expand(d, ev, ftime, tx):
    """Zhang-shape total-time expansion (immortal-time INCLUDED, faithful to design)."""
    rows = []
    for i in range(len(d)):
        if not np.isfinite(ftime[i]) or ftime[i] <= 0: continue
        rows.append((i, float(tx[i]), float(ftime[i]), float(ev[i]), 1.0))
    return pd.DataFrame(rows, columns=['pid', 'tx', 'risktime', 'ev', 'weight'])

def psm_1to1(Xps, treat, caliper_mult=0.05):
    """1:1 nearest neighbour with caliper = 0.05 x SD(logit PS)."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(max_iter=2000, C=1e6)
    m.fit(Xps.to_numpy(), treat)
    lp = m.predict_log_proba(Xps.to_numpy())[:, 1] - m.predict_log_proba(Xps.to_numpy())[:, 0]
    order_c = np.argsort(lp[treat == 0])
    ctrl = lp[treat == 0][order_c]
    used = np.zeros(len(ctrl), bool)
    caliper = caliper_mult*np.std(lp, ddof=1)
    idx_t = np.where(treat == 1)[0]
    np.random.default_rng(20260826).shuffle(idx_t)
    pairs = []
    for i in idx_t:
        pos = np.searchsorted(ctrl, lp[i])
        best, bd = -1, np.inf
        for c in (pos-1, pos):
            if 0 <= c < len(ctrl) and not used[c]:
                dist = abs(ctrl[c]-lp[i])
                if dist < bd: bd, best = dist, c
        if best >= 0 and bd <= caliper:
            used[best] = True
            pairs.append((i, np.where(treat == 0)[0][order_c[best]]))
    return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]), lp

def smd(x, t):
    a, b = x[t == 1], x[t == 0]
    return float(abs(a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2)) if (a.var()+b.var()) > 0 else 0.0

def run(db):
    started = time.time()
    d = build_frame(db)
    X = covars(d, db)
    ev, ftime = outcomes(d, db)
    treat = d.z_bb72.to_numpy(int)
    n_all, n_tx = len(d), int(treat.sum())
    # Step 1a: crude (immortal time INCLUDED — the literature's shape)
    rows = expand(d, ev, ftime, treat)
    crude = cox_python(rows)
    # Step 1b: multivariable Cox (Zhang Table2b shape)
    Xm = pd.concat([X.reset_index(drop=True), rows.reset_index(drop=True)], axis=1)
    cols = [c for c in X.columns if Xm[c].nunique() > 1]
    xmat = sm.add_constant(Xm[cols+['tx']].astype(float), has_constant='add')
    mv = sm.GLM(Xm['ev'].astype(float), xmat, family=sm.families.Binomial(),
                offset=np.log(Xm['risktime'])).fit(maxiter=300, disp=0)
    b_mv, se_mv = float(mv.params['tx']), float(mv.bse['tx'])
    multi = dict(log_hr=b_mv, hr=float(np.exp(b_mv)),
                 ci=[float(np.exp(b_mv-1.96*se_mv)), float(np.exp(b_mv+1.96*se_mv))],
                 p=float(2*pnorm_neg(abs(b_mv/se_mv))))
    # Step 2: PSM
    it, ic, lp = psm_1to1(X, treat)
    keep = np.zeros(len(d), bool); keep[it] = True; keep[ic] = True
    sub = d[keep].reset_index(drop=True); subX = X[keep].reset_index(drop=True)
    sub_t = treat[keep]
    smd_before = max(smd(X[c].to_numpy(), treat) for c in X.columns)
    smd_after = max(smd(subX[c].to_numpy(), sub_t) for c in subX.columns)
    rows_m = expand(sub, ev[keep], ftime[keep], sub_t)
    psm_crude = cox_python(rows_m)
    Xm2 = pd.concat([subX.reset_index(drop=True), rows_m.reset_index(drop=True)], axis=1)
    cols2 = [c for c in subX.columns if Xm2[c].nunique() > 1]
    xmat2 = sm.add_constant(Xm2[cols2+['tx']].astype(float), has_constant='add')
    mv2 = sm.GLM(Xm2['ev'].astype(float), xmat2, family=sm.families.Binomial(),
                 offset=np.log(Xm2['risktime'])).fit(maxiter=300, disp=0)
    b2, s2 = float(mv2.params['tx']), float(mv2.bse['tx'])
    psm_adj = dict(hr=float(np.exp(b2)), ci=[float(np.exp(b2-1.96*s2)), float(np.exp(b2+1.96*s2))],
                   p=float(2*pnorm_neg(abs(b2/s2))))
    # IPW (Zhang Table2e shape): IPTW-Cox
    from sklearn.linear_model import LogisticRegression as LR
    pm = LR(max_iter=2000, C=1e6).fit(X.to_numpy(), treat)
    ps = np.clip(pm.predict_proba(X.to_numpy())[:, 1], .01, .99)
    w_ipw = np.where(treat == 1, 1/ps, 1/(1-ps))
    rows_w = expand(d, ev, ftime, treat); rows_w['weight'] = w_ipw
    y = rows_w['ev'].astype(float)/rows_w['weight']
    expo = np.log(rows_w['risktime'])
    xw = sm.add_constant(rows_w[['tx']].astype(float)*rows_w['weight'].to_numpy()[:, None], has_constant='add')
    mw = sm.GLM(y, xw, family=sm.families.Poisson(), offset=expo).fit(maxiter=200, disp=0)
    bw, sw = float(mw.params['tx']), float(mw.bse['tx'])
    ipw = dict(hr=float(np.exp(bw)), ci=[float(np.exp(bw-1.96*sw)), float(np.exp(bw+1.96*sw))],
               p=float(2*pnorm_neg(abs(bw/sw))))
    res = {
        'analysis_version': 'ccw48_v3.1_step12_literature_replication_zhang_shape',
        'definitive': True, 'database': db,
        'cohort': {'n': n_all, 'zhang_bb72_treated': n_tx},
        'exposure': {'window_h': 72, 'drug_list': list(ZHANG_DRUGS),
                     'note': 'Zhang exact list; carvedilol excluded (theirs), esmolol included'},
        'step1a_crude_cox': crude, 'step1b_multivariable_cox': multi,
        'step2_psm': {'pairs': int(len(it)), 'caliper': '0.05xSD(logit PS)',
                      'smd_before_max': smd_before, 'smd_after_max': smd_after,
                      'crude_cox_matched': psm_crude, 'multivariable_cox_matched': psm_adj,
                      'ipw_cox': ipw},
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'elapsed_seconds': float(time.time()-started),
    }
    out = RESULTS/f'v31_step12_literep_{db}.json'
    out.write_text(json.dumps(res, indent=2), encoding='utf-8')
    print(f'[{db}] n={n_all} treated={n_tx} | crude HR={crude["hr"]:.3f} '
          f'[{crude["ci"][0]:.2f},{crude["ci"][1]:.2f}] | multivar HR={multi["hr"]:.3f} '
          f'[{multi["ci"][0]:.2f},{multi["ci"][1]:.2f}]')
    print(f'      PSM {len(it)} pairs | matched crude HR={psm_crude["hr"]:.3f} '
          f'[{psm_crude["ci"][0]:.2f},{psm_crude["ci"][1]:.2f}] | matched adj HR={psm_adj["hr"]:.3f} '
          f'[{psm_adj["ci"][0]:.2f},{psm_adj["ci"][1]:.2f}] | IPW HR={ipw["hr"]:.3f}')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', required=True)
    a = ap.parse_args()
    if a.db == 'mimic3': sys.exit('[R3] mimic3 removed')
    run(a.db)
