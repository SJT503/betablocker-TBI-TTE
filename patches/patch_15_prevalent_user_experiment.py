"""patch_15_prevalent_user_experiment.py
================================================================================
R 项决定性实验：Zhang 2025 的 HR 0.43 缺口到底由什么造成？

背景（审查报告 00_REVIEW_REPORT_zh.md 谱系 R 项 + P 项）
--------------------------------------------------------------------------------
手稿 Discussion 给出一个"两步分解账"：先把队列规则加回去（12b），再把估计量差异
算上，就能解释 Zhang 的 0.43。但 12b 自己的结果否证了这个账——恢复队列规则后
HR 从 0.9362 只走到 0.9507（log 尺度 +0.0153，方向还是**远离** 0.43），
解释比例 −2.04%。也就是说：目前手稿里那句"差异归因于队列规则"没有证据支持。

审查发现队列规格对齐仍有三处未还原（对照 PMID 39911850 / PMC11794503 原文）：

  (1) 【新用药者限制】Zhang **没有**排除入 ICU 前已用 β 阻滞剂者；本项目排除了
      218 例（MIMIC-IV，手稿 L21/L36）。Zhang 队列 1,516 例中暴露 750 例
      （49.5%），本项目 12b 队列 1,899 例中暴露 651 例（34.3%），差 15.2 个
      百分点。Zhang 药物构成中 atenolol 6.00%、propranolol 2.31%——这两种药在
      急性 TBI 的 ICU 里几乎不会新起始，占比能到 6% 只可能是院前长期用药院内
      续用，即 prevalent user。**这是 0.45 倍缺口最可能的来源。**

  (2) 【rule B 的 ICD 范围】12b L36 的"TBI 列前三诊断"过滤器用了
      ('850'..'854','800'..'804')，比 Zhang 的 ICD-9 code 85（850-854）更宽。
      注意：基础队列构建（01_build_base_cohorts.py L59-60）本身只用 850-854/S06，
      手稿 L21 写的 "or 800-804" 与代码不符，是需要单独更正的 Methods 错误。

  (3) 【估计量实现】12/12b 的 cox_python() 用 Binomial 家族配 log(risktime)
      offset，exp(b) 不是 HR；模拟自检显示 log HR 被放大约 1.84 倍
      （patch_12 --selftest）。IPW 段用 y=ev/w 配 x=tx*w，也不是加权 Cox。

本脚本用一个 **2×2×2 因子实验 + 两套估计量** 把这三件事一次性拆开定量。

设计
--------------------------------------------------------------------------------
因子 A  new_user      : True  = 现行（排除 prevalent user） / False = Zhang 做法（保留）
因子 B  zhang_rules   : False = 现行 / True = 加回 TBI 前三诊断 + ICU LOS>=24h
因子 C  icd_scope     : 'broad' = 12b 现行（含 800-804） / 'zhang' = 850-854+S06
                        （仅当 zhang_rules=True 时有意义）

  cell 1  NU=T  ZR=F            ← 复现锚点：应 = 已发表 Step 1-2（n=2838, 642 对, adj HR 0.9362）
  cell 2  NU=T  ZR=T  broad     ← 复现锚点：应 = 已发表 12b（n=1899, 419 对, adj HR 0.9507）
  cell 3  NU=T  ZR=T  zhang
  cell 4  NU=F  ZR=F
  cell 5  NU=F  ZR=T  broad
  cell 6  NU=F  ZR=T  zhang     ← 与 Zhang 规格最接近；目标对标 n≈1516, 暴露≈49.5%, 473 对, HR 0.43

每个 cell 都同时跑：
  estimator='ORIGINAL' —— 逐字复刻 12/12b 的实现（Binomial+offset；y=ev/w）
  estimator='FIXED'    —— patch_12 的正确实现（Poisson+offset；lifelines 加权 Cox + robust）

预先设定的判读规则（**先写死，再看结果**，避免事后编故事）
--------------------------------------------------------------------------------
  P1  若 cell 6 (FIXED) 的 HR 落进 [0.31, 0.60]（Zhang 的 CI），
      → 结论："0.43 可由队列规格差异完全解释"，R 项从软肋变卖点，
        Discussion 的分解账改写成"prevalent user + 队列规则"两项，可量化。
  P2  若 cell 6 (FIXED) 仍在 0.80 以上，
      → 结论："队列规格差异不能解释 0.43"，必须删掉现有的两步分解账，
        改写成"我们无法复现，残差只能来自协变量集/插补/数据库版本"，
        并把这一点作为"观察性证据不可复算"的正面论据。
  P3  cell 4/5/6 相对 cell 1/2/3 的 log HR 位移 = prevalent-user 贡献（可直接报数）。
  P4  cell 3/6 相对 cell 2/5 的位移 = ICD 范围贡献。
  P5  FIXED 相对 ORIGINAL 的位移 = 估计量实现贡献。
  P3+P4+P5 之和与总缺口 log(0.43) − log(0.9362) = −0.7780 的比值 = 真正的解释比例。

运行
--------------------------------------------------------------------------------
    python patch_15_prevalent_user_experiment.py \
        --scripts-dir  "E:/TBI subtype/02_betablocker_TTE/ccw48_v2/scripts" \
        --cache-dir    "E:/TBI subtype/02_betablocker_TTE/ccw48_v2/cache" \
        --mimic4-dir   "E:/TBI subtype/data/mimic-iv-3.1" \
        --out          "E:/TBI subtype/02_betablocker_TTE/ccw48_v2/results/v31_step15_prevalent_user_experiment.json"

可选：
    --db eicu                # 默认 mimic4（Zhang 只做了 MIMIC-IV）
    --frame-cache PATH       # 把超集 frame 存/读为 parquet，二次运行跳过 duckdb 抽取
    --n-boot 500             # 给 FIXED 的 IPTW 加患者级 bootstrap CI（慢，建议先 0）

依赖：duckdb, numpy, pandas, statsmodels, scikit-learn；lifelines 可选（缺失时
自动退回加权 Poisson + cluster-robust，会在输出里标明 engine）。

预计运行时间：与单次运行 12_literature_replication_v31.py 相当（瓶颈是
labevents.csv.gz 抽取），本脚本只抽取一次，之后 6 个 cell 复用。

作者：Biomni 独立审查（2026-08-27）。本脚本不修改任何原始脚本。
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
import pandas as pd
import statsmodels.api as sm

Z = 1.959963984540054

# Zhang 2025 已发表的对标值（PMID 39911850；仅用于计算距离，不参与任何估计）
ZHANG = dict(n=1516, n_treated=750, pct_treated=0.4947229551451187,
             psm_pairs=473, psm_adj_hr=0.43, psm_adj_ci=[0.31, 0.60],
             ipw_hr=0.42, ipw_ci=[0.29, 0.60],
             mortality_overall=0.1660, mortality_bb=0.1205, mortality_nobb=0.2114,
             drug_mix={"metoprolol": 0.4175, "atenolol": 0.0600, "propranolol": 0.0231})

# 本项目已发表的锚点值（results_json/，用于验证本脚本的 harness 是否忠实复现）
ANCHOR = {
    "cell1": dict(n=2838, pairs=642, psm_adj_hr=0.9362141452399055,
                  src="v31_step12_literep_mimic4.json step2_psm"),
    "cell2": dict(n=1899, pairs=419, psm_adj_hr=0.9506545754324714,
                  src="v31_step12b_zhang_rules_experiment.json psm"),
}

ZHANG_DRUGS = ("metoprolol", "atenolol", "propranolol", "esmolol", "nadolol",
               "bisoprolol", "betaxolol", "acebutolol")


# --------------------------------------------------------------------------- #
# 动态载入原始脚本 12 与 patch_12
# --------------------------------------------------------------------------- #
def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# 超集 frame：与 lit.build_frame 完全相同，唯一差别是 **不过滤 prevalent**
# 额外返回：首个 β 阻滞剂药名（用于与 Zhang 药物构成对标）
# --------------------------------------------------------------------------- #
def build_frame_superset(lit, db: str, cache_dir: Path, mimic4_dir: str, eicu_dir: str):
    import duckdb
    d = pd.read_parquet(cache_dir / f"{db}_analysis_v2.2.parquet")
    if "prevalent" not in d.columns:
        raise SystemExit("[FATAL] analysis parquet 中没有 prevalent 列，无法做本实验")
    d = d.reset_index(drop=True)
    con = duckdb.connect()
    if db == "mimic4":
        z = lit.extract_zhang_exposure_mimic4(con, d)
        d = d.merge(z, on="hadm_id", how="left")
        d["z_bb72"] = d.z_bb_t.notna().astype(int)
        d["z_init_h"] = (pd.to_datetime(d.z_bb_t) - pd.to_datetime(d.intime)).dt.total_seconds() / 3600
        drug = _first_bb_drug_mimic4(con, lit, d, mimic4_dir)
        d = d.merge(drug, on="hadm_id", how="left")
        labs = lit.extract_labs_mimic4(con, d)
        d = d.merge(labs, on="hadm_id", how="left")
        race = lit.extract_race_mimic4(con, d)
        d = d.merge(race, on="hadm_id", how="left")
    else:
        z = lit.extract_zhang_exposure_eicu(con, d)
        d = d.merge(z, on="patientunitstayid", how="left")
        d["z_bb72"] = d.z_bb_min.notna().astype(int)
        d["z_init_h"] = d.z_bb_min / 60.0
        drug = _first_bb_drug_eicu(con, lit, d, eicu_dir)
        d = d.merge(drug, on="patientunitstayid", how="left")
        labs = lit.extract_labs_eicu(con, d)
        d = d.merge(labs, on="patientunitstayid", how="left")
        d["white"] = (d.ethnicity.astype(str).str.lower() == "caucasian").astype(int)
    con.close()
    return d


def _contains(field, values):
    return " OR ".join(f"lower({field}) LIKE '%{v}%'" for v in values)


def _first_bb_drug_mimic4(con, lit, d, base):
    """72 h 内最早一条合格 β 阻滞剂医嘱的药名（arg_min）。"""
    ids = d[["hadm_id", "intime"]].copy()
    ids["intime"] = pd.to_datetime(ids.intime)
    tmp = Path(lit.ROOT) / "cache" / "_tmp_p15_drugids.parquet"
    ids.to_parquet(tmp, index=False)
    q = f"""
    WITH coh AS (SELECT hadm_id, intime FROM read_parquet('{tmp.as_posix()}'))
    SELECT p.hadm_id,
           arg_min(lower(p.drug), p.starttime) AS z_bb_drug
    FROM read_csv_auto('{base}/hosp/prescriptions.csv.gz', types={{'starttime':'TIMESTAMP'}}) p
    JOIN coh USING (hadm_id)
    WHERE ({_contains('p.drug', ZHANG_DRUGS)})
      AND p.starttime >= coh.intime
      AND p.starttime <  coh.intime + INTERVAL 72 HOUR
    GROUP BY p.hadm_id
    """
    return con.execute(q).fetchdf()


def _first_bb_drug_eicu(con, lit, d, base):
    tmp = Path(lit.ROOT) / "cache" / "_tmp_p15_drugids.parquet"
    d[["patientunitstayid"]].to_parquet(tmp, index=False)
    q = f"""
    WITH coh AS (SELECT patientunitstayid FROM read_parquet('{tmp.as_posix()}'))
    SELECT m.patientunitstayid,
           arg_min(lower(m.drugname), m.drugstartoffset) AS z_bb_drug
    FROM read_csv_auto('{base}/medication.csv.gz') m
    JOIN coh USING (patientunitstayid)
    WHERE coalesce(m.drugordercancelled, false) = false
      AND ({_contains('m.drugname', ZHANG_DRUGS)})
      AND m.drugstartoffset > 0 AND m.drugstartoffset <= 4320
    GROUP BY m.patientunitstayid
    """
    return con.execute(q).fetchdf()


# --------------------------------------------------------------------------- #
# TBI 前三诊断标志：两套 ICD 范围各算一次（只查一次数据库）
# --------------------------------------------------------------------------- #
def tbi_first3_flags(lit, d, db: str, mimic4_dir: str, eicu_dir: str):
    import duckdb
    con = duckdb.connect()
    if db == "mimic4":
        tmp = Path(lit.ROOT) / "cache" / "_tmp_p15_zrule_ids.parquet"
        d[["hadm_id"]].to_parquet(tmp, index=False)
        q = f"""
        WITH coh AS (SELECT hadm_id FROM read_parquet('{tmp.as_posix()}'))
        SELECT di.hadm_id,
               max(CASE WHEN (di.icd_version = 9 AND substr(di.icd_code,1,3) IN
                              ('850','851','852','853','854','800','801','802','803','804'))
                          OR (di.icd_version = 10 AND di.icd_code LIKE 'S06%%')
                        THEN 1 ELSE 0 END) AS tbi3_broad,
               max(CASE WHEN (di.icd_version = 9 AND substr(di.icd_code,1,3) IN
                              ('850','851','852','853','854'))
                          OR (di.icd_version = 10 AND di.icd_code LIKE 'S06%%')
                        THEN 1 ELSE 0 END) AS tbi3_zhang
        FROM read_csv_auto('{mimic4_dir}/hosp/diagnoses_icd.csv.gz',
                           types={{'icd_code':'VARCHAR'}}) di
        JOIN coh USING (hadm_id)
        WHERE di.seq_num <= 3
        GROUP BY di.hadm_id
        """
        f = con.execute(q).fetchdf()
        con.close()
        out = d[["hadm_id"]].merge(f, on="hadm_id", how="left")
    else:
        # eICU 无 seq_num；用 diagnosispriority='Primary' + 每次入住最早 3 条诊断近似
        tmp = Path(lit.ROOT) / "cache" / "_tmp_p15_zrule_ids.parquet"
        d[["patientunitstayid"]].to_parquet(tmp, index=False)
        q = f"""
        WITH coh AS (SELECT patientunitstayid FROM read_parquet('{tmp.as_posix()}')),
        r AS (
          SELECT dg.patientunitstayid, dg.icd9code, dg.diagnosisstring,
                 row_number() OVER (PARTITION BY dg.patientunitstayid
                                    ORDER BY dg.diagnosisoffset, dg.diagnosisid) AS rn
          FROM read_csv_auto('{eicu_dir}/diagnosis.csv.gz') dg
          JOIN coh USING (patientunitstayid)
        )
        SELECT patientunitstayid,
               max(CASE WHEN regexp_matches(coalesce(icd9code,''),
                        '(^|[, ]+)(85[0-4]|80[0-4]|S06)') THEN 1 ELSE 0 END) AS tbi3_broad,
               max(CASE WHEN regexp_matches(coalesce(icd9code,''),
                        '(^|[, ]+)(85[0-4]|S06)') THEN 1 ELSE 0 END) AS tbi3_zhang
        FROM r WHERE rn <= 3
        GROUP BY patientunitstayid
        """
        f = con.execute(q).fetchdf()
        con.close()
        out = d[["patientunitstayid"]].merge(f, on="patientunitstayid", how="left")
    for c in ("tbi3_broad", "tbi3_zhang"):
        out[c] = out[c].fillna(0).astype(int)
    return out[["tbi3_broad", "tbi3_zhang"]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# ORIGINAL 估计量（逐字复刻 12/12b，仅供对照，切勿用于发表）
# --------------------------------------------------------------------------- #
def _orig_cox(rows, covariates=None):
    y = rows["ev"].astype(float).to_numpy()
    des = pd.DataFrame({"tx": rows["tx"].astype(float).to_numpy()})
    if covariates is not None:
        cov = covariates.reset_index(drop=True).astype(float)
        cov = cov.loc[:, cov.nunique() > 1]
        des = pd.concat([cov, des], axis=1)
    X = sm.add_constant(des, has_constant="add")
    fit = sm.GLM(y, X, family=sm.families.Binomial(),
                 offset=np.log(rows["risktime"].astype(float).to_numpy())
                 ).fit(maxiter=300, disp=0)
    b, se = float(fit.params["tx"]), float(fit.bse["tx"])
    return _pack(b, se)


def _orig_ipw(rows_w):
    y = rows_w["ev"].astype(float) / rows_w["weight"]
    expo = np.log(rows_w["risktime"])
    xw = sm.add_constant(rows_w[["tx"]].astype(float) * rows_w["weight"].to_numpy()[:, None],
                         has_constant="add")
    fit = sm.GLM(y, xw, family=sm.families.Poisson(), offset=expo).fit(maxiter=200, disp=0)
    return _pack(float(fit.params["tx"]), float(fit.bse["tx"]))


def _pack(b, se):
    from scipy.stats import norm
    b, se = float(b), float(se)
    return dict(log_hr=b, se=se, hr=math.exp(b),
                ci=[math.exp(b - Z * se), math.exp(b + Z * se)],
                p=float(2 * norm.sf(abs(b / se))))


# --------------------------------------------------------------------------- #
# 单个 cell 的完整分析
# --------------------------------------------------------------------------- #
def run_cell(lit, p12, sup, tbi3, db, new_user, zhang_rules, icd_scope, n_boot=0):
    from sklearn.linear_model import LogisticRegression

    mask = np.ones(len(sup), bool)
    if new_user:
        mask &= sup["prevalent"].to_numpy() == 0
    if zhang_rules:
        col = "tbi3_zhang" if icd_scope == "zhang" else "tbi3_broad"
        mask &= tbi3[col].to_numpy() == 1
        mask &= pd.to_numeric(sup["icu_los_h"], errors="coerce").fillna(-1).to_numpy() >= 24

    d = sup[mask].copy().reset_index(drop=True)
    if len(d) < 200:
        return dict(error=f"cell n={len(d)} 过小，跳过")

    X = lit.covars(d, db)
    ev, ftime = lit.outcomes(d, db)
    ev = np.asarray(ev, int)
    ftime = np.asarray(ftime, float)
    treat = d.z_bb72.to_numpy(int)
    n, n_tx = len(d), int(treat.sum())

    rows = lit.expand(d, ev, ftime, treat)
    # rows 的 pid 与 d 的行序一一对应（expand 逐行 append），可直接对齐协变量
    Xr = X.reset_index(drop=True).iloc[rows["pid"].to_numpy()].reset_index(drop=True)

    res = dict(
        design=dict(new_user=bool(new_user), zhang_rules=bool(zhang_rules),
                    icd_scope=(icd_scope if zhang_rules else None)),
        cohort=dict(n=n, n_exposed=n_tx, pct_exposed=float(n_tx / n),
                    n_prevalent_in_cell=int((d["prevalent"] == 0).eq(False).sum()),
                    n_events=int(ev.sum()),
                    mortality_overall=float(ev.mean()),
                    mortality_exposed=float(ev[treat == 1].mean()) if n_tx else None,
                    mortality_unexposed=float(ev[treat == 0].mean()) if n_tx < n else None),
        drug_mix=_drug_mix(d),
    )

    # ---- crude ----
    res["crude"] = {"ORIGINAL": _orig_cox(rows),
                    "FIXED": p12.cox_pe_poisson(rows)}
    # ---- multivariable ----
    res["multivariable"] = {"ORIGINAL": _orig_cox(rows, Xr),
                            "FIXED": p12.cox_pe_poisson(rows, covariates=Xr)}

    # ---- PSM ----
    it, ic, lp = lit.psm_1to1(X, treat)
    keep = np.zeros(n, bool)
    keep[it] = True
    keep[ic] = True
    sub = d[keep].reset_index(drop=True)
    subX = X[keep].reset_index(drop=True)
    sub_t = treat[keep]
    rows_m = lit.expand(sub, ev[keep], ftime[keep], sub_t)
    subXr = subX.iloc[rows_m["pid"].to_numpy()].reset_index(drop=True)
    res["psm"] = dict(
        pairs=int(len(it)), caliper="0.05xSD(logit PS)",
        smd_before_max=float(max(lit.smd(X[c].to_numpy(), treat) for c in X.columns)),
        smd_after_max=float(max(lit.smd(subX[c].to_numpy(), sub_t) for c in subX.columns)),
        crude_matched={"ORIGINAL": _orig_cox(rows_m),
                       "FIXED": p12.cox_pe_poisson(rows_m)},
        adj_matched={"ORIGINAL": _orig_cox(rows_m, subXr),
                     "FIXED": p12.cox_pe_poisson(rows_m, covariates=subXr)},
    )

    # ---- IPTW ----
    pm = LogisticRegression(max_iter=2000, C=1e6).fit(X.to_numpy(), treat)
    ps = np.clip(pm.predict_proba(X.to_numpy())[:, 1], .01, .99)
    w = np.where(treat == 1, 1 / ps, 1 / (1 - ps))
    rows_w = lit.expand(d, ev, ftime, treat)
    rows_w["weight"] = w[rows_w["pid"].to_numpy()]
    res["iptw"] = {
        "ORIGINAL": _orig_ipw(rows_w),
        "FIXED": p12.iptw_cox(ftime, ev, treat, w, n_boot=n_boot),
        "information_floor_se": p12.information_floor_se(int(ev.sum()), float(treat.mean())),
        "ps_summary": dict(median=float(np.median(ps)), p05=float(np.percentile(ps, 5)),
                           p95=float(np.percentile(ps, 95))),
    }

    # ---- 与 Zhang 的距离 ----
    for key, node in (("multivariable", res["multivariable"]),
                      ("psm_adj", res["psm"]["adj_matched"]),
                      ("iptw", res["iptw"])):
        for est in ("ORIGINAL", "FIXED"):
            if isinstance(node.get(est), dict) and "log_hr" in node[est]:
                node[est]["log_distance_to_zhang_043"] = float(
                    node[est]["log_hr"] - math.log(ZHANG["psm_adj_hr"]))
    return res


def _drug_mix(d):
    if "z_bb_drug" not in d.columns:
        return None
    s = d.loc[d.z_bb72 == 1, "z_bb_drug"].astype(str).str.lower()
    if len(s) == 0:
        return None
    out = {}
    for drug in ZHANG_DRUGS:
        out[drug] = float(s.str.contains(drug).mean())
    out["_n_exposed_with_drugname"] = int(s.notna().sum())
    return out


# --------------------------------------------------------------------------- #
# --dryrun：在**合成数据**上跑通全部控制流，用于在花 30 分钟抽数之前确认
#           本机 pandas / statsmodels / sklearn / lifelines 版本兼容。
#           ⚠️ 合成数据仅用于验证代码路径，其任何数字都不得进入手稿。
#           与 patch_12 --selftest 属同一类"实现验证"，不是分析结果。
# --------------------------------------------------------------------------- #
class _StubLit:
    """只在 --dryrun 下使用：复刻 12 号脚本中与数据库无关的纯计算函数。"""
    ROOT = Path(".")

    @staticmethod
    def covars(d, db):
        X = pd.DataFrame(index=d.index)
        for c in ("age", "hr", "map", "gcs", "wbc"):
            X[c] = pd.to_numeric(d[c], errors="coerce")
        X["male"] = d["male"].astype(float)
        for c in list(X.columns):
            if X[c].isna().any():
                X[c + "_miss"] = X[c].isna().astype(float)
                X[c] = X[c].fillna(X[c].median())
        return X

    @staticmethod
    def outcomes(d, db, grace=0):
        return d["ev"].to_numpy(int), np.maximum(d["ftime"].to_numpy(float), 1e-6)

    @staticmethod
    def expand(d, ev, ftime, tx):
        rows = []
        for i in range(len(d)):
            if not np.isfinite(ftime[i]) or ftime[i] <= 0:
                continue
            rows.append((i, float(tx[i]), float(ftime[i]), float(ev[i]), 1.0))
        return pd.DataFrame(rows, columns=["pid", "tx", "risktime", "ev", "weight"])

    @staticmethod
    def psm_1to1(Xps, treat, caliper_mult=0.05):
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(max_iter=2000, C=1e6).fit(Xps.to_numpy(), treat)
        lp = (m.predict_log_proba(Xps.to_numpy())[:, 1]
              - m.predict_log_proba(Xps.to_numpy())[:, 0])
        order_c = np.argsort(lp[treat == 0])
        ctrl = lp[treat == 0][order_c]
        used = np.zeros(len(ctrl), bool)
        caliper = caliper_mult * np.std(lp, ddof=1)
        idx_t = np.where(treat == 1)[0]
        np.random.default_rng(20260826).shuffle(idx_t)
        pairs = []
        for i in idx_t:
            pos = np.searchsorted(ctrl, lp[i])
            best, bd = -1, np.inf
            for c in (pos - 1, pos):
                if 0 <= c < len(ctrl) and not used[c]:
                    dist = abs(ctrl[c] - lp[i])
                    if dist < bd:
                        bd, best = dist, c
            if best >= 0 and bd <= caliper:
                used[best] = True
                pairs.append((i, np.where(treat == 0)[0][order_c[best]]))
        return (np.array([p[0] for p in pairs], int),
                np.array([p[1] for p in pairs], int), lp)

    @staticmethod
    def smd(x, t):
        a, b = x[t == 1], x[t == 0]
        return float(abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)) \
            if (a.var() + b.var()) > 0 else 0.0


DRYRUN_TRUE_HR = 0.85


def _dryrun_frame(n=3000, seed=20260827):
    """合成队列：真实条件 HR = DRYRUN_TRUE_HR，28 天死亡率调到 ~17%（贴近真实数据）。"""
    rng = np.random.default_rng(seed)
    age = rng.normal(65, 16, n)
    z = (age - 65) / 16
    ps = 1 / (1 + np.exp(-(-1.0 + 0.9 * z)))
    tx = rng.binomial(1, ps)
    lam = 0.0067 * np.exp(np.log(DRYRUN_TRUE_HR) * tx + 0.7 * z)   # 每天
    ftime = np.minimum(rng.exponential(1 / lam) * 24, 672.0)
    ev = (ftime < 672.0).astype(int)
    d = pd.DataFrame(dict(
        hadm_id=np.arange(n), prevalent=rng.binomial(1, 0.08, n),
        icu_los_h=np.maximum(rng.exponential(90, n), 1.0),
        z_bb72=tx, age=age, male=rng.binomial(1, 0.6, n),
        hr=rng.normal(88, 18, n), map=rng.normal(80, 14, n),
        gcs=rng.integers(3, 16, n).astype(float), wbc=rng.normal(11, 4, n),
        ev=ev, ftime=ftime))
    d.loc[rng.random(n) < 0.1, "gcs"] = np.nan
    d["z_bb_drug"] = np.where(tx == 1,
                              rng.choice(["metoprolol tartrate", "atenolol", "propranolol"],
                                         n, p=[0.85, 0.10, 0.05]), None)
    tbi3 = pd.DataFrame(dict(tbi3_broad=rng.binomial(1, 0.92, n),
                             tbi3_zhang=rng.binomial(1, 0.85, n)))
    return d, tbi3


def _dryrun(p12, n_boot=0):
    print("=" * 78)
    print("DRYRUN — 合成数据，仅验证代码路径；任何数字都不得进入手稿或图表。")
    print(f"合成真值：条件 HR = {DRYRUN_TRUE_HR}（正向混杂：年龄同时抬高用药概率与风险）")
    print("注意：ORIGINAL 与 FIXED 的差距大小取决于事件率与协变量集，")
    print("      本次合成设定下的位移幅度不能外推到真实数据。")
    print("=" * 78)
    sup, tbi3 = _dryrun_frame()
    lit = _StubLit
    out = {}
    for name, nu, zr, sc in (("cell1_NU_noRules", True, False, None),
                             ("cell2_NU_rules_broad", True, True, "broad"),
                             ("cell3_NU_rules_zhang", True, True, "zhang"),
                             ("cell4_ALL_noRules", False, False, None),
                             ("cell5_ALL_rules_broad", False, True, "broad"),
                             ("cell6_ALL_rules_zhang", False, True, "zhang")):
        r = run_cell(lit, p12, sup, tbi3, "mimic4", nu, zr, sc, n_boot=n_boot)
        out[name] = r
        if "error" in r:
            print(f"{name}: {r['error']}")
            continue
        c = r["cohort"]
        pa = r["psm"]["adj_matched"]
        print(f"{name:24s} n={c['n']:5d} exposed={c['pct_exposed']:.1%} "
              f"pairs={r['psm']['pairs']:4d} "
              f"psm_adj ORIG={pa['ORIGINAL']['hr']:.4f} FIXED={pa['FIXED']['hr']:.4f} "
              f"iptw FIXED={r['iptw']['FIXED']['hr']:.4f} "
              f"[{r['iptw']['FIXED'].get('engine', 'n/a')}]")
    print("-" * 78)
    for k, v in _decompose(out).items():
        print(f"decomp {k:38s} Δlog={v['delta_log_hr']:+.4f}")
    print("-" * 78)
    print("DRYRUN 通过：控制流、PSM、两套估计量、IPTW、分解与 JSON 组装均可运行。")
    return out


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="R 项：prevalent-user / 队列规则 / 估计量 三因子分解")
    ap.add_argument("--dryrun", action="store_true",
                    help="用合成数据验证代码路径（不读数据库，不产出可发表数字）")
    ap.add_argument("--scripts-dir", help="含 12_literature_replication_v31.py 的目录")
    ap.add_argument("--cache-dir", help="含 {db}_analysis_v2.2.parquet 的目录")
    ap.add_argument("--mimic4-dir", default=r"E:\TBI subtype\data\mimic-iv-3.1")
    ap.add_argument("--eicu-dir", default=r"E:\TBI subtype\data\eicu-crd-2.0")
    ap.add_argument("--patch12", default=None, help="patch_12_literature_replication.py 路径（默认同目录）")
    ap.add_argument("--db", default="mimic4", choices=["mimic4", "eicu"])
    ap.add_argument("--out")
    ap.add_argument("--frame-cache", default=None, help="超集 frame 的 parquet 缓存路径")
    ap.add_argument("--n-boot", type=int, default=0, help="FIXED IPTW 的患者级 bootstrap 次数")
    a = ap.parse_args()

    started = time.time()
    p12_path = Path(a.patch12) if a.patch12 else Path(__file__).with_name("patch_12_literature_replication.py")
    if not p12_path.exists():
        sys.exit(f"[FATAL] 找不到 patch_12：{p12_path}（用 --patch12 指定）")
    p12 = _load(p12_path, "p12")

    if a.dryrun:
        _dryrun(p12, n_boot=a.n_boot)
        return
    for req in ("scripts_dir", "cache_dir", "out"):
        if not getattr(a, req):
            sys.exit(f"[FATAL] 正式运行必须提供 --{req.replace('_', '-')}")
    sd = Path(a.scripts_dir)
    lit = _load(sd / "12_literature_replication_v31.py", "lit12")

    # ---- 超集 frame ----
    fc = Path(a.frame_cache) if a.frame_cache else None
    if fc and fc.exists():
        sup = pd.read_parquet(fc)
        print(f"[cache] 读取超集 frame：{fc}  n={len(sup)}")
    else:
        print("[build] 抽取超集 frame（含 prevalent user）……")
        sup = build_frame_superset(lit, a.db, Path(a.cache_dir), a.mimic4_dir, a.eicu_dir)
        if fc:
            fc.parent.mkdir(parents=True, exist_ok=True)
            sup.to_parquet(fc, index=False)
            print(f"[cache] 已写入 {fc}")
    sup = sup.reset_index(drop=True)
    n_prev = int((sup["prevalent"] == 1).sum())
    print(f"[frame] 超集 n={len(sup)}  其中 prevalent user={n_prev}  new-user={len(sup) - n_prev}")

    print("[build] 计算 TBI 前三诊断标志（两套 ICD 范围）……")
    tbi3 = tbi_first3_flags(lit, sup, a.db, a.mimic4_dir, a.eicu_dir)

    cells = [
        ("cell1_NU_noRules", True, False, None),
        ("cell2_NU_rules_broad", True, True, "broad"),
        ("cell3_NU_rules_zhang", True, True, "zhang"),
        ("cell4_ALL_noRules", False, False, None),
        ("cell5_ALL_rules_broad", False, True, "broad"),
        ("cell6_ALL_rules_zhang", False, True, "zhang"),
    ]
    out = {}
    for name, nu, zr, sc in cells:
        print(f"\n===== {name}  (new_user={nu}, zhang_rules={zr}, icd={sc}) =====")
        r = run_cell(lit, p12, sup, tbi3, a.db, nu, zr, sc, n_boot=a.n_boot)
        out[name] = r
        if "error" in r:
            print("  ", r["error"])
            continue
        c = r["cohort"]
        print(f"  n={c['n']}  exposed={c['n_exposed']} ({c['pct_exposed']:.1%})  "
              f"events={c['n_events']} ({c['mortality_overall']:.1%})")
        for lbl, node in (("multivar", r["multivariable"]),
                          ("psm_adj ", r["psm"]["adj_matched"]),
                          ("iptw    ", r["iptw"])):
            o, f = node["ORIGINAL"], node["FIXED"]
            print(f"  {lbl}  ORIGINAL HR={o['hr']:.4f} [{o['ci'][0]:.3f},{o['ci'][1]:.3f}]   "
                  f"FIXED HR={f['hr']:.4f} [{f['ci'][0]:.3f},{f['ci'][1]:.3f}]")
        print(f"  PSM pairs={r['psm']['pairs']}  SMD after={r['psm']['smd_after_max']:.4f}")
        if r["drug_mix"]:
            dm = r["drug_mix"]
            print("  drug mix: " + "  ".join(
                f"{k}={dm[k]:.3f}" for k in ("metoprolol", "atenolol", "propranolol")))

    # ---- harness 复现检查 ----
    checks = []
    for cell, anc in (("cell1_NU_noRules", ANCHOR["cell1"]), ("cell2_NU_rules_broad", ANCHOR["cell2"])):
        r = out.get(cell, {})
        if "cohort" not in r:
            continue
        got_n = r["cohort"]["n"]
        got_pairs = r["psm"]["pairs"]
        got_hr = r["psm"]["adj_matched"]["ORIGINAL"]["hr"]
        ok = (got_n == anc["n"] and got_pairs == anc["pairs"]
              and abs(got_hr - anc["psm_adj_hr"]) < 1e-6)
        checks.append(dict(cell=cell, expected=anc, got=dict(n=got_n, pairs=got_pairs, psm_adj_hr=got_hr),
                           reproduced=bool(ok)))
        print(f"\n[harness] {cell} 复现{'通过' if ok else '**失败**'}："
              f"n {got_n} vs {anc['n']}, pairs {got_pairs} vs {anc['pairs']}, "
              f"HR {got_hr:.6f} vs {anc['psm_adj_hr']:.6f}")
    if any(not c["reproduced"] for c in checks):
        print("[harness] 警告：锚点未复现，说明环境或数据与出稿时不一致，"
              "下列分解结果不可直接写进手稿，请先排查。")

    # ---- 分解 ----
    decomp = _decompose(out)
    for k, v in decomp.items():
        print(f"[decomp] {k}: Δlog HR = {v['delta_log_hr']:+.4f}  "
              f"(HR ratio {math.exp(v['delta_log_hr']):.4f})  {v['meaning']}")

    payload = dict(
        analysis_version="review_patch15_prevalent_user_factorial",
        purpose="Decompose the gap to Zhang 2025 HR 0.43 into prevalent-user inclusion, "
                "cohort rules, ICD scope of the first-3-diagnosis filter, and estimator implementation",
        database=a.db,
        zhang_reference=ZHANG,
        published_anchors=ANCHOR,
        harness_reproduction_checks=checks,
        cells=out,
        decomposition=decomp,
        prespecified_reading_rules={
            "P1": "cell6 FIXED psm_adj HR in [0.31,0.60] -> gap fully explained by cohort specification",
            "P2": "cell6 FIXED psm_adj HR > 0.80 -> gap NOT explained; delete the two-step account "
                  "in Discussion and report the failure to replicate as the finding",
            "P3": "cell4/5/6 minus cell1/2/3 = prevalent-user contribution",
            "P4": "cell3/6 minus cell2/5 = ICD-scope contribution",
            "P5": "FIXED minus ORIGINAL = estimator-implementation contribution",
        },
        generated_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=float(time.time() - started),
    )
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[done] {outp}   用时 {payload['elapsed_seconds']:.0f}s")


def _get(out, cell, est):
    try:
        return out[cell]["psm"]["adj_matched"][est]["log_hr"]
    except Exception:
        return None


def _decompose(out):
    d = {}

    def add(key, a_cell, b_cell, est, meaning):
        la, lb = _get(out, a_cell, est), _get(out, b_cell, est)
        if la is None or lb is None:
            return
        d[key] = dict(delta_log_hr=float(la - lb), from_cell=b_cell, to_cell=a_cell,
                      estimator=est, meaning=meaning)

    add("prevalent_user_noRules_ORIGINAL", "cell4_ALL_noRules", "cell1_NU_noRules",
        "ORIGINAL", "把 prevalent user 放回（无队列规则）")
    add("prevalent_user_noRules_FIXED", "cell4_ALL_noRules", "cell1_NU_noRules",
        "FIXED", "把 prevalent user 放回（无队列规则，正确估计量）")
    add("prevalent_user_rulesZhang_FIXED", "cell6_ALL_rules_zhang", "cell3_NU_rules_zhang",
        "FIXED", "把 prevalent user 放回（Zhang 规则下，正确估计量）")
    add("zhang_rules_NU_FIXED", "cell3_NU_rules_zhang", "cell1_NU_noRules",
        "FIXED", "加回 Zhang 队列规则（新用药者队列）")
    add("icd_scope_NU_FIXED", "cell3_NU_rules_zhang", "cell2_NU_rules_broad",
        "FIXED", "rule B 的 ICD 范围由 broad 收紧到 Zhang")
    add("total_to_zhang_spec_FIXED", "cell6_ALL_rules_zhang", "cell1_NU_noRules",
        "FIXED", "从现行队列走到最接近 Zhang 的规格（正确估计量）")

    for cell in ("cell1_NU_noRules", "cell6_ALL_rules_zhang"):
        lo, lf = _get(out, cell, "ORIGINAL"), _get(out, cell, "FIXED")
        if lo is not None and lf is not None:
            d[f"estimator_fix_{cell}"] = dict(
                delta_log_hr=float(lf - lo), from_cell=cell, to_cell=cell,
                estimator="FIXED-ORIGINAL", meaning="仅把估计量实现改对造成的位移")

    l1 = _get(out, "cell1_NU_noRules", "ORIGINAL")
    l6 = _get(out, "cell6_ALL_rules_zhang", "FIXED")
    if l1 is not None and l6 is not None:
        gap = math.log(ZHANG["psm_adj_hr"]) - l1
        d["explained_fraction"] = dict(
            delta_log_hr=float(l6 - l1),
            total_gap_log=float(gap),
            explained_fraction=float((l6 - l1) / gap) if gap != 0 else None,
            meaning="全部规格修正解释了到 Zhang 0.43 的缺口的比例（负数=走反方向）",
            from_cell="cell1_NU_noRules(ORIGINAL)", to_cell="cell6_ALL_rules_zhang(FIXED)",
            estimator="mixed")
    return d


if __name__ == "__main__":
    main()
