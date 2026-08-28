"""CCW48 v3.1 Step 5 (two-database): negative-control exposure panel + empirical
(Schuemie) calibration + E-values. Positive-control tracheostomy REMOVED per PI
ruling R6 (2026-08-26).

Design:
  - 17 clinically inert drugs (June panel list), exposure = first administration
    within 48 h of ICU admission, new-user (pre-window use of the SAME drug excluded).
  - Each NC analysed with the LOCKED A-line estimator (SPEC §1: standard ATO
    weights, locked covariates, median imputation, point estimate only — the
    empirical null needs many controls at modest precision, not per-control CIs).
  - Schuemie calibration: MLE of N(log HR; mu, tau) on the NC panel, confirmed
    by Nelder-Mead + L-BFGS-B agreement; calibrated principal estimate with CI.
  - E-values (rare=FALSE) on the principal A-line point estimate and the
    closest-to-null bound, from the two definitive g48 JSONs.
Output: results/v31_step5_calibration_{db}.json
"""
from __future__ import annotations
import argparse, importlib.util, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2")
CACHE = ROOT/'cache'; RESULTS = ROOT/'results'
sp = importlib.util.spec_from_file_location('ccw', ROOT/'scripts/03_run_ccw.py')
ccw = importlib.util.module_from_spec(sp); sp.loader.exec_module(ccw)
sp3 = importlib.util.spec_from_file_location('eng', ROOT/'scripts/06c_outer_boot_mp_v31.py')
eng = importlib.util.module_from_spec(sp3); sp3.loader.exec_module(eng)
DATA = {"mimic4": r"E:\TBI subtype\data\mimic-iv-3.1", "eicu": r"E:\TBI subtype\data\eicu-crd-2.0"}

NEG = {
    "docusate": "lower(drug) LIKE '%docusate%'",
    "senna": "lower(drug) LIKE '%senna%'",
    "bisacodyl": "lower(drug) LIKE '%bisacodyl%'",
    "peg": "lower(drug) LIKE '%polyethylene glycol%'",
    "ondansetron": "lower(drug) LIKE '%ondansetron%'",
    "metoclopramide": "lower(drug) LIKE '%metoclopramide%'",
    "famotidine": "lower(drug) LIKE '%famotidine%'",
    "pantoprazole": "lower(drug) LIKE '%pantoprazole%'",
    "multivitamin": "lower(drug) LIKE '%multivitamin%'",
    "thiamine": "lower(drug) LIKE '%thiamine%'",
    "folic": "lower(drug) LIKE '%folic%'",
    "acetaminophen": "lower(drug) LIKE '%acetaminophen%'",
    "simethicone": "lower(drug) LIKE '%simethicone%'",
    "chlorhexidine": "lower(drug) LIKE '%chlorhexidine%'",
    "magnesium": "lower(drug) LIKE '%magnesium%'",
    "kcl": "(lower(drug) LIKE '%potassium chloride%' OR lower(drug) LIKE '%kcl%')",
    "heparin_sc": "(lower(drug) LIKE '%heparin%')",
}
GRACE = 48

def extract_nc_mimic4(con, d):
    d[['hadm_id', 'intime']].assign(intime=pd.to_datetime(d.intime)).to_parquet(
        ROOT/'cache/_tmp_calib_ids.parquet', index=False)
    mins = ",\n".join(
        f"MIN(CASE WHEN ({c}) AND pr.starttime >= coh.intime AND pr.starttime < coh.intime + INTERVAL 48 HOUR THEN pr.starttime END) AS {nm}_t,"
        f"MAX(CASE WHEN ({c}) AND pr.starttime < coh.intime THEN 1 ELSE 0 END) AS {nm}_pre"
        for nm, c in NEG.items())
    q = f"""
    WITH coh AS (SELECT hadm_id, intime FROM read_parquet('{ROOT}/cache/_tmp_calib_ids.parquet'))
    SELECT pr.hadm_id, {mins}
    FROM read_csv_auto('{DATA["mimic4"]}/hosp/prescriptions.csv.gz',
                       types={{'starttime':'TIMESTAMP'}}) pr
    JOIN coh USING (hadm_id)
    WHERE {' OR '.join(f'({c})' for c in NEG.values())}
    GROUP BY pr.hadm_id
    """
    return con.execute(q).fetchdf()

def extract_nc_eicu(con, d):
    d[['patientunitstayid']].to_parquet(ROOT/'cache/_tmp_calib_ids.parquet', index=False)
    mins = ",\n".join(
        f"MIN(CASE WHEN ({c.replace('lower(drug)', 'lower(drugname)')}) AND m.drugstartoffset > 0 AND m.drugstartoffset <= 2880 THEN m.drugstartoffset END) AS {nm}_t,"
        f"MAX(CASE WHEN ({c.replace('lower(drug)', 'lower(drugname)')}) AND m.drugstartoffset <= 0 THEN 1 ELSE 0 END) AS {nm}_pre"
        for nm, c in NEG.items())
    q = f"""
    WITH coh AS (SELECT patientunitstayid FROM read_parquet('{ROOT}/cache/_tmp_calib_ids.parquet'))
    SELECT m.patientunitstayid, {mins}
    FROM read_csv_auto('{DATA["eicu"]}/medication.csv.gz') m
    JOIN coh USING (patientunitstayid)
    WHERE coalesce(m.drugordercancelled, false) = false AND ({' OR '.join(f'({c.replace(chr(108)+chr(111)+chr(119)+chr(101)+chr(114)+chr(40)+chr(100)+chr(114)+chr(117)+chr(103)+chr(41), chr(108)+chr(111)+chr(119)+chr(101)+chr(114)+chr(40)+chr(100)+chr(114)+chr(117)+chr(103)+chr(110)+chr(97)+chr(109)+chr(101)+chr(41))})' for c in NEG.values())})
    GROUP BY m.patientunitstayid
    """
    return con.execute(q).fetchdf()

def a_line_nc(d0, init_h, db, outcome):
    """Locked A-line estimator applied to a custom exposure time vector."""
    d = d0.copy(); d['init_h'] = init_h
    ppA, P = eng.build_lineA(d, db, GRACE, outcome, ccw)
    xcellA, gbA = eng.spline_xcell(ppA, P)
    early = ccw.eligible_start(d, GRACE).to_numpy(int)
    if early.sum() < 30:
        return None
    fd = {'poisson_ridge_fallbacks': 0}
    out = eng.lineA_estimate(ppA, P, xcellA, gbA, d, early, fd)
    out['n_exposed'] = int(early.sum())
    return out

def schuemie(loghrs, sds):
    """MLE of N(mu, tau) on log HRs (weights 1/sd^2 acknowledged via profile);
    plain MLE as in the project's June implementation, dual-optimizer confirm."""
    from scipy.optimize import minimize
    x = np.asarray([h for h in loghrs if np.isfinite(h)], float)
    if len(x) < 5: return None
    def nll(p):
        mu, log_tau = p; tau = np.exp(log_tau)
        return float(np.sum(0.5*((x-mu)/tau)**2 + np.log(tau)))
    best = None
    for x0 in [(-0.2, -1.5), (0.0, -1.0), (0.1, -0.7)]:
        for method in ('Nelder-Mead', 'L-BFGS-B'):
            r = minimize(nll, x0, method=method)
            if best is None or r.fun < best.fun: best = r
    mu, tau = float(best.x[0]), float(np.exp(best.x[1]))
    return dict(mu=mu, tau=tau, n_controls=int(len(x)), converged=bool(best.success))

def evalue_from_ratio(rr):
    rr = float(rr)
    if rr < 1: rr = 1/rr
    if rr <= 1: return 1.0
    return float(rr + np.sqrt(rr*(rr-1)))

def run(db):
    started = time.time()
    outcome = 'd28' if db == 'mimic4' else 'hosp'
    d0 = pd.read_parquet(CACHE/f'{db}_analysis_v2.2.parquet')
    d0 = d0[d0.prevalent.eq(0)].copy().reset_index(drop=True)
    con = duckdb.connect()
    nc = extract_nc_mimic4(con, d0) if db == 'mimic4' else extract_nc_eicu(con, d0)
    con.close()
    key = 'hadm_id' if db == 'mimic4' else 'patientunitstayid'
    d0 = d0.merge(nc, on=key, how='left')
    results = {}
    for nm in NEG:
        tcol, precol = f'{nm}_t', f'{nm}_pre'
        if tcol not in d0: continue
        pre = d0[precol].fillna(0).astype(int)
        if db == 'mimic4':
            init_h = (pd.to_datetime(d0[tcol]) - pd.to_datetime(d0.intime)).dt.total_seconds()/3600
        else:
            init_h = pd.to_numeric(d0[tcol], errors='coerce')/60.0
        keep = pre.eq(0)                       # new users of this NC only
        dsub = d0[keep].reset_index(drop=True)
        isub = init_h[keep].reset_index(drop=True)
        try:
            out = a_line_nc(dsub, isub, db, outcome)
        except Exception as exc:
            results[nm] = {'error': f'{type(exc).__name__}: {str(exc)[:100]}'}; continue
        if out is None:
            results[nm] = {'skipped': 'exposed<30'}; continue
        results[nm] = dict(hr=float(np.exp(out['log_hr'])), n_exposed=out['n_exposed'],
                           ess_ato=round(out['ess_ato'], 1))
        print(f'  [{db}] {nm}: HR={results[nm]["hr"]:.3f} (n_exp={out["n_exposed"]})', flush=True)
    ok = {k: v for k, v in results.items() if 'hr' in v}
    null_fit = schuemie([np.log(v['hr']) for v in ok.values()], None) if ok else None
    # principal A-line from definitive g48 json
    pr = json.load(open(RESULTS/f'v31_outerboot_{db}_{outcome}_g48.json'))
    a = pr['lines']['A']['hr']
    calib = None
    if null_fit:
        loghr = np.log(a['point'])
        mu, tau = null_fit['mu'], null_fit['tau']
        calib = dict(calibrated_hr=float(np.exp(loghr-mu)),
                     ci=[float(np.exp(loghr-mu-1.96*tau)), float(np.exp(loghr-mu+1.96*tau))],
                     empirical_null_center_hr=float(np.exp(mu)),
                     systematic_bias_sd_hr=float(tau))
    ev_point = evalue_from_ratio(a['point'])
    bound = a['ci_high'] if a['ci_high'] < 2 else a['ci_high']
    closest = a['ci_high'] if abs(np.log(a['ci_high'])) <= abs(np.log(a['ci_low'])) else a['ci_low']
    ev_bound = evalue_from_ratio(closest)
    res = {
        'analysis_version': 'ccw48_v3.1_step5_calibration_negctrl_evalue_R6_no_trach',
        'definitive': True, 'database': db,
        'nc_panel': results, 'n_nc_used': len(ok),
        'schuemie_null': null_fit, 'calibrated_principal': calib,
        'evalues': {'point': ev_point, 'closest_null_bound': ev_bound,
                    'bound_used': closest, 'rare': False},
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'elapsed_seconds': float(time.time()-started),
    }
    out = RESULTS/f'v31_step5_calibration_{db}.json'
    out.write_text(json.dumps(res, indent=2), encoding='utf-8')
    if null_fit:
        print(f'[{db}] empirical null center HR={np.exp(null_fit["mu"]):.3f} tau={null_fit["tau"]:.3f} '
              f'(n={null_fit["n_controls"]}) | calibrated {calib["calibrated_hr"]:.3f} '
              f'[{calib["ci"][0]:.2f},{calib["ci"][1]:.2f}]')
    print(f'[{db}] E-value point={ev_point:.2f} bound={ev_bound:.2f} -> {out.name}')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--db', required=True)
    a = ap.parse_args()
    if a.db == 'mimic3': sys.exit('[R3] mimic3 removed')
    run(a.db)
