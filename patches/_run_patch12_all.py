"""_run_patch12_all.py — 用 patch_12 修正估计量重跑 12/12b 全部输出 (v4.0 回填数据源)
产出(新文件, 不覆盖作废 JSON):
  ccw48_v2/results/v31_step12_literep_{db}_v40fix.json
  ccw48_v2/results/v31_step12b_zhang_rules_experiment_v40fix.json
判定格: 任何新值 == 作废值(1.13/0.82/0.94/0.91/0.75/0.57/0.69/0.95) → assert 失败。
"""
import sys, importlib.util, json, time
from datetime import datetime, timezone
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = Path(r"E:\TBI subtype\02_betablocker_TTE")
sys.path.insert(0, str(HERE))

import patch_12_literature_replication as P12

def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m
lit = load('lit', ROOT/'ccw48_v2/scripts/12_literature_replication_v31.py')

INVALIDATED = {1.129, 0.820, 0.936, 0.843, 0.753, 0.574, 0.774, 0.910, 0.951, 0.821, 0.691}
def guard(hr, where):
    for bad in INVALIDATED:
        assert abs(hr - bad) > 2e-3, f"[{where}] 新值 {hr:.3f} ≈ 作废值 {bad} — 疑用旧输出, 禁止回填"

# ---- 干净实现(避免上面占位语法) ----
def run_db(db):
    d = lit.build_frame(db)
    X = lit.covars(d, db)
    ev, ftime = lit.outcomes(d, db)
    treat = d.z_bb72.to_numpy(int)
    rows = lit.expand(d, ev, ftime, treat)
    crude = P12.cox_pe_poisson(rows, cluster=rows['pid'].to_numpy())
    Xm = pd.concat([X.reset_index(drop=True), rows.reset_index(drop=True)], axis=1)
    cols = [c for c in X.columns if Xm[c].nunique() > 1]
    mv = P12.cox_pe_poisson(rows, covariates=Xm[cols], cluster=rows['pid'].to_numpy())
    it, ic, lp = lit.psm_1to1(X, treat)
    keep = np.zeros(len(d), bool); keep[it] = True; keep[ic] = True
    sub = d[keep].reset_index(drop=True); subX = X[keep].reset_index(drop=True); sub_t = treat[keep]
    rows_m = lit.expand(sub, ev[keep], ftime[keep], sub_t)
    psm_crude = P12.cox_pe_poisson(rows_m, cluster=rows_m['pid'].to_numpy())
    Xm2 = pd.concat([subX.reset_index(drop=True), rows_m.reset_index(drop=True)], axis=1)
    cols2 = [c for c in subX.columns if Xm2[c].nunique() > 1]
    psm_adj = P12.cox_pe_poisson(rows_m, covariates=Xm2[cols2], cluster=rows_m['pid'].to_numpy())
    from sklearn.linear_model import LogisticRegression as LR
    pm = LR(max_iter=2000, C=1e6).fit(X.to_numpy(), treat)
    ps = np.clip(pm.predict_proba(X.to_numpy())[:, 1], .01, .99)
    w_ipw = np.where(treat == 1, 1/ps, 1/(1-ps))
    ipw = P12.iptw_cox(ftime, ev, treat, w_ipw)
    res = {
      'analysis_version': 'ccw48_v40_step12_literep_corrected_estimators_C1C2',
      'definitive': True, 'database': db,
      'cohort': {'n': len(d), 'zhang_bb72_treated': int(treat.sum())},
      'exposure': {'window_h': 72, 'drug_list': list(lit.ZHANG_DRUGS)},
      'step1a_crude_cox': crude, 'step1b_multivariable_cox': mv,
      'step2_psm': {'pairs': int(len(it)),
                    'crude_cox_matched': psm_crude,
                    'multivariable_cox_matched': psm_adj,
                    'ipw_cox': ipw,
                    'smd_before_max': float(max(lit.smd(X[c].to_numpy(), treat) for c in X.columns)),
                    'smd_after_max': float(max(lit.smd(subX[c].to_numpy(), sub_t) for c in subX.columns))},
      'generated_utc': datetime.now(timezone.utc).isoformat(),
    }
    for k, v in [('crude', crude['hr']), ('mv', mv['hr']), ('psm_adj', psm_adj['hr']), ('ipw', ipw['hr'])]:
        guard(v, f'{db}.{k}')
    out = ROOT/'ccw48_v2/results'/f'v31_step12_literep_{db}_v40fix.json'
    out.write_text(json.dumps(res, indent=2), encoding='utf-8')
    print(f"[{db}] n={len(d)} treated={treat.sum()} | crude {crude['hr']:.3f} [{crude['ci'][0]:.2f},{crude['ci'][1]:.2f}]"
          f" | mv {mv['hr']:.3f} | PSM({len(it)}) adj {psm_adj['hr']:.3f} [{psm_adj['ci'][0]:.2f},{psm_adj['ci'][1]:.2f}]"
          f" | IPW {ipw['hr']:.3f} [{ipw['ci'][0]:.2f},{ipw['ci'][1]:.2f}]")

def run_zhang_rules():
    d = lit.build_frame('mimic4')
    n0 = len(d)
    con = duckdb.connect()
    d[['hadm_id']].to_parquet(ROOT/'ccw48_v2/cache/_tmp_zrule_ids.parquet', index=False)
    q = f"""
    WITH coh AS (SELECT hadm_id FROM read_parquet('{ROOT}/ccw48_v2/cache/_tmp_zrule_ids.parquet')),
    tb AS (SELECT di.hadm_id FROM read_csv_auto('E:/TBI subtype/data/mimic-iv-3.1/hosp/diagnoses_icd.csv.gz') di
           JOIN coh USING (hadm_id) WHERE di.seq_num <= 3
             AND ((di.icd_version = 9 AND substr(di.icd_code,1,3) IN ('850','851','852','853','854','800','801','802','803','804'))
               OR (di.icd_version = 10 AND di.icd_code LIKE 'S06%')) GROUP BY di.hadm_id)
    SELECT * FROM tb"""
    tb3 = con.execute(q).fetchdf(); con.close()
    d = d[d.hadm_id.isin(tb3.hadm_id)].reset_index(drop=True); n1 = len(d)
    d = d[pd.to_numeric(d.icu_los_h, errors='coerce') >= 24].reset_index(drop=True); n2 = len(d)
    X = lit.covars(d, 'mimic4'); ev, ftime = lit.outcomes(d, 'mimic4'); treat = d.z_bb72.to_numpy(int)
    it, ic, lp = lit.psm_1to1(X, treat)
    keep = np.zeros(len(d), bool); keep[it] = True; keep[ic] = True
    sub = d[keep].reset_index(drop=True); subX = X[keep].reset_index(drop=True); sub_t = treat[keep]
    rows_m = lit.expand(sub, ev[keep], ftime[keep], sub_t)
    psm_crude = P12.cox_pe_poisson(rows_m)
    Xm2 = pd.concat([subX.reset_index(drop=True), rows_m.reset_index(drop=True)], axis=1)
    cols2 = [c for c in subX.columns if Xm2[c].nunique() > 1]
    try:
        psm_adj = P12.cox_pe_poisson(rows_m, covariates=Xm2[cols2], cluster=rows_m['pid'].to_numpy())
    except np.linalg.LinAlgError:
        psm_adj = P12.cox_pe_poisson(rows_m, covariates=Xm2[cols2])
        psm_adj['engine'] = 'model-based SE (cluster-robust Hessian singular on this subset)'
    guard(psm_adj['hr'], 'zhang_rules.psm_adj')
    res = {'analysis_version': 'ccw48_v40_step12b_zhang_rules_corrected_estimators',
           'definitive': True,
           'cascade': {'fresh_cohort': n0, 'after_tb_first3': n1, 'after_los24h': n2},
           'psm': {'pairs': int(len(it)), 'crude_cox_matched': psm_crude,
                   'multivariable_cox_matched': psm_adj},
           'zhang_published_psm_hr': [0.43, 0.31, 0.60]}
    out = ROOT/'ccw48_v2/results/v31_step12b_zhang_rules_experiment_v40fix.json'
    out.write_text(json.dumps(res, indent=2), encoding='utf-8')
    print(f"[zhang_rules] {n0}->{n1}->{n2} | PSM({len(it)}) adj {psm_adj['hr']:.3f} "
          f"[{psm_adj['ci'][0]:.2f},{psm_adj['ci'][1]:.2f}] p={psm_adj['p']:.3g}")

if __name__ == '__main__':
    t0 = time.time()
    run_db('mimic4'); run_db('eicu'); run_zhang_rules()
    print(f"ALL DONE in {time.time()-t0:.0f}s")
