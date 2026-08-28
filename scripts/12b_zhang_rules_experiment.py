"""12b_zhang_rules_experiment.py — 🔴-1 决定性实验 (2026-08-26)
把 Zhang 2025 的队列规则加回我们的 MIMIC-IV 队列, 看其 PSM 估计 0.43 是否重现:
  规则 A: ICU LOS >= 24 h (幸存者条件化)
  规则 B: TBI 列于前三位诊断 (diagnoses_icd seq_num <= 3)
暴露/协变量/PSM 与 12 号文献复现完全相同 (复用其函数)。
预期判读: HR 落回 0.4-0.6 → 差异归因于队列规则, 封死。
输出: results/v31_step12b_zhang_rules_experiment.json
"""
import sys, importlib.util, json, time
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from datetime import datetime, timezone
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(r"E:\TBI subtype\02_betablocker_TTE")
sp = importlib.util.spec_from_file_location('lit', ROOT/'ccw48_v2/scripts/12_literature_replication_v31.py')
lit = importlib.util.module_from_spec(sp); sp.loader.exec_module(lit)

started = time.time()
d = lit.build_frame('mimic4')          # Zhang 暴露 + 首24h实验室 + race (复用)
n0 = len(d)

# --- 规则 B: TBI 前三诊断 ---
con = duckdb.connect()
d[['hadm_id']].to_parquet(ROOT/'ccw48_v2/cache/_tmp_zrule_ids.parquet', index=False)
q = f"""
WITH coh AS (SELECT hadm_id FROM read_parquet('{ROOT}/ccw48_v2/cache/_tmp_zrule_ids.parquet')),
tb AS (
  SELECT di.hadm_id
  FROM read_csv_auto('E:/TBI subtype/data/mimic-iv-3.1/hosp/diagnoses_icd.csv.gz') di
  JOIN coh USING (hadm_id)
  WHERE di.seq_num <= 3
    AND ( (di.icd_version = 9 AND substr(di.icd_code,1,3) IN ('850','851','852','853','854','800','801','802','803','804'))
       OR (di.icd_version = 10 AND di.icd_code LIKE 'S06%') )
  GROUP BY di.hadm_id
)
SELECT * FROM tb
"""
tb3 = con.execute(q).fetchdf(); con.close()
d = d[d.hadm_id.isin(tb3.hadm_id)].copy().reset_index(drop=True)
n1 = len(d)

# --- 规则 A: ICU LOS >= 24 h ---
d = d[pd.to_numeric(d.icu_los_h, errors='coerce') >= 24].copy().reset_index(drop=True)
n2 = len(d)

print(f"Zhang 规则级联: 原队列 {n0} -> TBI前三诊断 {n1} -> +LOS>=24h {n2}")
assert n2 > 500, n2

X = lit.covars(d, 'mimic4')
ev, ftime = lit.outcomes(d, 'mimic4')
treat = d.z_bb72.to_numpy(int)

rows = lit.expand(d, ev, ftime, treat)
crude = lit.cox_python(rows)
Xm = pd.concat([X.reset_index(drop=True), rows.reset_index(drop=True)], axis=1)
cols = [c for c in X.columns if Xm[c].nunique() > 1]
xmat = sm.add_constant(Xm[cols + ['tx']].astype(float), has_constant='add')
mv = sm.GLM(Xm['ev'].astype(float), xmat, family=sm.families.Binomial(),
            offset=np.log(Xm['risktime'])).fit(maxiter=300, disp=0)
b, s = float(mv.params['tx']), float(mv.bse['tx'])
multi = dict(hr=float(np.exp(b)), ci=[float(np.exp(b-1.96*s)), float(np.exp(b+1.96*s))],
             p=float(2*lit.pnorm_neg(abs(b/s))))
it, ic, lp = lit.psm_1to1(X, treat)
keep = np.zeros(len(d), bool); keep[it] = True; keep[ic] = True
sub = d[keep].reset_index(drop=True); subX = X[keep].reset_index(drop=True)
sub_t = treat[keep]
rows_m = lit.expand(sub, ev[keep], ftime[keep], sub_t)
psm_crude = lit.cox_python(rows_m)
Xm2 = pd.concat([subX.reset_index(drop=True), rows_m.reset_index(drop=True)], axis=1)
cols2 = [c for c in subX.columns if Xm2[c].nunique() > 1]
xmat2 = sm.add_constant(Xm2[cols2 + ['tx']].astype(float), has_constant='add')
mv2 = sm.GLM(Xm2['ev'].astype(float), xmat2, family=sm.families.Binomial(),
             offset=np.log(Xm2['risktime'])).fit(maxiter=300, disp=0)
b2, s2 = float(mv2.params['tx']), float(mv2.bse['tx'])
psm_adj = dict(hr=float(np.exp(b2)), ci=[float(np.exp(b2-1.96*s2)), float(np.exp(b2+1.96*s2))],
               p=float(2*lit.pnorm_neg(abs(b2/s2))))

res = {
 'analysis_version': 'ccw48_v31_step12b_zhang_rules_counterfactual_experiment',
 'definitive': True,
 'question': 'Does restoring Zhang cohort rules (ICU LOS>=24h; TBI in first 3 diagnoses) '
             'restore their PSM estimate 0.43 [0.31-0.60] on our pipeline?',
 'cascade': {'fresh_cohort': n0, 'after_tb_first3': n1, 'after_los24h': n2,
             'zhang_treated_exposed': int(treat.sum())},
 'crude_cox': crude, 'multivariable_cox': multi,
 'psm': {'pairs': int(len(it)), 'crude_cox_matched': psm_crude,
         'multivariable_cox_matched': psm_adj,
         'smd_before': float(max(lit.smd(X[c].to_numpy(), treat) for c in X.columns)),
         'smd_after': float(max(lit.smd(subX[c].to_numpy(), sub_t) for c in subX.columns))},
 'zhang_published_psm_hr': [0.43, 0.31, 0.60],
 'generated_utc': datetime.now(timezone.utc).isoformat(),
 'elapsed_seconds': float(time.time()-started),
}
out = ROOT/'ccw48_v2/results/v31_step12b_zhang_rules_experiment.json'
out.write_text(json.dumps(res, indent=2), encoding='utf-8')
print(f"crude HR={crude['hr']:.3f} | multivar HR={multi['hr']:.3f} [{multi['ci'][0]:.2f},{multi['ci'][1]:.2f}]")
print(f"PSM {len(it)} pairs | matched crude HR={psm_crude['hr']:.3f} | matched ADJ HR="
      f"{psm_adj['hr']:.3f} [{psm_adj['ci'][0]:.2f},{psm_adj['ci'][1]:.2f}] p={psm_adj['p']:.3g}")
print("Zhang published: 0.43 [0.31, 0.60] -> ", out.name)
