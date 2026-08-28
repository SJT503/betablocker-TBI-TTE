#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06d_propagate_s7_fix.py
-----------------------------------------------------------------------------
Make the corrected S7 standard errors the behaviour of the *engine*, so that
every downstream artefact (CSV, markdown report, Table S5, the supplementary
table file and the manuscript sentence) is regenerated from one source of
truth instead of being hand-edited.

The statistical issue
---------------------
`06_negctrl_panel_sensitivity.py` built all three robust S7 intervals as

    se_mu = tau_robust / sqrt(k)

`tau_robust` there is a *sigma* estimate (1.4826 x MAD, or the Huber
proposal-2 scale).  sigma/sqrt(k) is the sampling SE of a **mean**; it is not
the SE of

    median        asymptotically sqrt(pi/2) * sigma/sqrt(k) = 1.2533 sigma/sqrt(k)
    trimmed mean  Tukey-McLaughlin winsorised SE, strictly > sigma/sqrt(k)
    Huber M-est   sandwich SE

so the robust centre intervals were too narrow, in the direction that flatters
FLAG_A.

Replacement rule (identical to 06c_fix_s7_robust_se.py, which is retained as
the standalone verification script)
    PRIMARY   control-level nonparametric bootstrap of the location estimator
              (B = 10000, seed 20260828, the same device as S4).  Assumption
              free, which matters because S7 exists precisely because
              normality is rejected in MIMIC-IV and the 1.2533 factor is
              itself a normal-theory result.
    CROSSCHK  the estimator-specific asymptotic SE.
    VERDICT   conservative: FLAG_A only if BOTH intervals exclude 1.00; the
              reported centre interval is the wider of the two;
              se_mu = max(se_boot, se_analytic) enters the calibrated variance
              half = Z * sqrt(se_main^2 + tau_robust^2 + se_mu^2).

Point estimates and robust scales are unchanged and are gate-checked against
the frozen values.

Files rewritten (staged in /workspace, copied to /mnt/results):
    patches/06_negctrl_panel_sensitivity.py     engine S7 code path
    patches/06_make_outputs.py                  section 11 / 14.2 / 15 wording
    manuscript_v3.3/06_make_table_s5.py         Table S5 footnote
    06_negctrl_panel_sensitivity.{csv,md}       regenerated
    06_negctrl_panel_subset_rates.csv           regenerated
    figures/FigureS_panel_robustness.{png,svg}  regenerated
    manuscript_v3.3/table_S5_generated.txt      regenerated
    manuscript_v3.3/Tables_supplementary_v3.3_marked.txt   Table S5 block spliced
    manuscript_v3.3/Manuscript_v3.3_marked.txt  methods clause
    manuscript_v3.3/nc_edits_v33.py             same clause, so the edit
                                                pipeline reproduces it
    manuscript_v3.3/CHANGELOG_v3.3.md           same clause in the recorded text
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys

HERE = "/workspace/patches_out"
OUT = "/mnt/results/review_betablocker_TTE_v31"
MS = os.path.join(OUT, "manuscript_v3.3")
BAK = "/workspace/s7fix/pre_propagate"
os.makedirs(BAK, exist_ok=True)


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def rd(p):
    return open(p, encoding="utf-8").read()


def wr(p, s):
    with open(p, "w", encoding="utf-8") as f:
        f.write(s)


def sub1(text, old, new, tag):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"[{tag}] expected exactly 1 occurrence, found {n}")
    return text.replace(old, new)


# ===========================================================================
# 1. engine: 06_negctrl_panel_sensitivity.py
# ===========================================================================
ENG = os.path.join(HERE, "06_negctrl_panel_sensitivity.py")
shutil.copy(ENG, os.path.join(BAK, "06_negctrl_panel_sensitivity.py"))
e = rd(ENG)

e = sub1(e, "import json\nimport os\nimport sys\n",
         "import json\nimport os\nimport sys\nimport zlib\n", "eng-import-zlib")
e = sub1(e, "from math import sqrt\n", "from math import pi, sqrt\n",
         "eng-import-pi")

# -- docstring: document the robust-estimator SE rule
e = sub1(
    e,
    """  Calibration (identical to patch_13_calibration.py, the CORRECTED variance""",
    """  Robust alternatives (S7).  For the median, the 10% symmetric trimmed
  mean and the Huber M-estimate the reported scale is a sigma estimate
  (1.4826 x MAD, or the Huber proposal-2 scale) and tau/sqrt(k) is NOT the
  standard error of the location estimator: sigma/sqrt(k) is the SE of a
  mean only.  For these three rows SE(mu) is therefore
      PRIMARY   control-level nonparametric bootstrap of the estimator
                (B = B_PANEL, seed SEED), which makes no normality assumption
      CROSSCHK  the estimator-specific asymptotic SE
                  median  sqrt(pi/2) * sigma/sqrt(k)
                  trim10  Tukey-McLaughlin winsorised SE, t(k-2g-1) quantile
                  huber   empirical sandwich
                          s*sqrt(mean(psi^2)) / (|mean(psi')|*sqrt(k))
  The reported centre interval is the wider of the two, SE(mu) entering the
  calibrated variance is max(bootstrap SD, asymptotic SE), and FLAG_A is
  declared only when BOTH intervals exclude 1.00.

  Calibration (identical to patch_13_calibration.py, the CORRECTED variance""",
    "eng-docstring")

# -- helper functions, inserted just before the loader
e = sub1(
    e,
    "def load():",
    '''def _se_median_analytic(x, sigma):
    """Asymptotic SE of the sample median, sqrt(pi/2)*sigma/sqrt(k); this is
    1.2533 x the SE of the mean, not 1.0 x it."""
    k = x.size
    return sqrt(pi / 2.0) * sigma / sqrt(k), float("nan"), k - 1


def _se_trim_analytic(x, gamma=0.10):
    """Tukey-McLaughlin winsorised SE of a symmetric trimmed mean, with its
    matching t reference distribution (df = k - 2g - 1)."""
    x = np.sort(np.asarray(x, float))
    k = x.size
    g = int(np.floor(gamma * k))
    w = x.copy()
    if g > 0:
        w[:g] = x[g]
        w[k - g:] = x[k - g - 1]
    s_w = float(np.std(w, ddof=1))
    se = s_w / ((1.0 - 2.0 * gamma) * sqrt(k))
    df = k - 2 * g - 1
    return se, float(stats.t.ppf(0.975, df)), df


def _se_huber_analytic(x, loc, s, c=1.345):
    """Empirical sandwich SE, s*sqrt(mean(psi^2))/(|mean(psi')|*sqrt(k))."""
    x = np.asarray(x, float)
    k = x.size
    r = (x - loc) / s
    psi = np.clip(r, -c, c)
    dpsi = (np.abs(r) <= c).astype(float)
    den = abs(float(dpsi.mean()))
    if den == 0:
        return float("nan"), float("nan"), k - 1
    return s * sqrt(float((psi ** 2).mean())) / (den * sqrt(k)), float("nan"), k - 1


def _loc_median(x):
    return float(np.median(x))


def _loc_trim(x):
    return float(stats.trim_mean(x, 0.10))


def _loc_huber(x):
    return huber(x)[0]


LOCF = {"S7_median_MAD": _loc_median,
        "S7_trimmed10_MAD": _loc_trim,
        "S7_huber_c1.345": _loc_huber}
DB_OFFSET = {"mimic4": 1, "eicu": 2}


def load():''',
    "eng-helpers")

# -- S7 block
OLD_S7 = """        for lab, mu_, tau_, note in [
            ("S7_median_MAD", med, mad, "median + 1.4826xMAD"),
            ("S7_trimmed10_MAD", trim, mad, "10% symmetric trimmed mean + 1.4826xMAD"),
            ("S7_huber_c1.345", hl, hs, "Huber M-estimate (c=1.345) + proposal-2 scale")]:
            se_ = tau_ / sqrt(k)
            half = Z * sqrt(ms ** 2 + tau_ ** 2 + se_ ** 2)
            lo, hi = float(np.exp(mu_ - Z * se_)), float(np.exp(mu_ + Z * se_))
            clo, chi = float(np.exp(ml - mu_ - half)), float(np.exp(ml - mu_ + half))
            rows.append(row(lab, "S7", db, [],
                            dict(k=k, mu_log=mu_, mu_hr=float(np.exp(mu_)),
                                 mu_ci_low=lo, mu_ci_high=hi, tau=tau_, se_mu=se_,
                                 cal_hr=float(np.exp(ml - mu_)),
                                 cal_ci_low=clo, cal_ci_high=chi,
                                 flag_A_mu_excl_1=bool(hi < 1 or lo > 1),
                                 flag_B_cal_excl_043=bool(clo > BENCH or chi < BENCH)),
                            note))
"""
NEW_S7 = '''        s7se = []
        for lab, mu_, tau_, note in [
            ("S7_median_MAD", med, mad, "median + 1.4826xMAD"),
            ("S7_trimmed10_MAD", trim, mad, "10% symmetric trimmed mean + 1.4826xMAD"),
            ("S7_huber_c1.345", hl, hs, "Huber M-estimate (c=1.345) + proposal-2 scale")]:
            # tau_ is a SIGMA estimate; tau_/sqrt(k) is the SE of a MEAN and is
            # not the SE of any of these three location estimators.  PRIMARY =
            # control-level nonparametric bootstrap; CROSSCHK = the correct
            # asymptotic SE; the wider interval is reported.
            # crc32, not the builtin hash(): str hashing is salted per process.
            rng = np.random.default_rng(
                [SEED, DB_OFFSET[db],
                 int(zlib.crc32(lab.encode("utf-8")) % 100000)])
            bidx = rng.integers(0, k, size=(B_PANEL, k))
            bl = np.array([LOCF[lab](loghr[i]) for i in bidx], float)
            b_lo, b_hi = np.percentile(bl, [2.5, 97.5])
            se_boot = float(bl.std(ddof=1))

            if lab == "S7_median_MAD":
                se_an, tq, dfree = _se_median_analytic(loghr, mad)
            elif lab == "S7_trimmed10_MAD":
                se_an, tq, dfree = _se_trim_analytic(loghr)
            else:
                se_an, tq, dfree = _se_huber_analytic(loghr, hl, hs)
            crit = Z if not np.isfinite(tq) else tq
            a_lo, a_hi = mu_ - crit * se_an, mu_ + crit * se_an

            flagA = bool(((np.exp(b_hi) < 1.0) or (np.exp(b_lo) > 1.0)) and
                         ((np.exp(a_hi) < 1.0) or (np.exp(a_lo) > 1.0)))
            se_ = max(se_boot, se_an)
            half = Z * sqrt(ms ** 2 + tau_ ** 2 + se_ ** 2)
            lo, hi = float(np.exp(min(b_lo, a_lo))), float(np.exp(max(b_hi, a_hi)))
            clo, chi = float(np.exp(ml - mu_ - half)), float(np.exp(ml - mu_ + half))
            note = (f"{note}; mu 95% CI = control-level bootstrap percentile "
                    f"(B={B_PANEL}, seed {SEED}) widened to the correct analytic "
                    f"asymptotic SE where that is larger; se_boot={se_boot:.6f}, "
                    f"se_analytic={se_an:.6f}"
                    + (f" (t{dfree} crit {crit:.4f})" if np.isfinite(tq) else "")
                    + f"; se_mu used for calibration = {se_:.6f}; the naive "
                      f"tau/sqrt(k)={tau_ / sqrt(k):.6f} is the SE of a MEAN and "
                      f"is not valid for this estimator; FLAG_A requires both "
                      f"intervals to exclude 1.00")
            s7se.append(dict(scenario=lab, se_boot=se_boot, se_analytic=se_an,
                             se_naive=tau_ / sqrt(k), se_used=se_, crit=crit,
                             df=dfree,
                             boot_lo=float(np.exp(b_lo)), boot_hi=float(np.exp(b_hi)),
                             an_lo=float(np.exp(a_lo)), an_hi=float(np.exp(a_hi))))
            rows.append(row(lab, "S7", db, [],
                            dict(k=k, mu_log=mu_, mu_hr=float(np.exp(mu_)),
                                 mu_ci_low=lo, mu_ci_high=hi, tau=tau_, se_mu=se_,
                                 cal_hr=float(np.exp(ml - mu_)),
                                 cal_ci_low=clo, cal_ci_high=chi,
                                 flag_A_mu_excl_1=flagA,
                                 flag_B_cal_excl_043=bool(clo > BENCH or chi < BENCH)),
                            note))
        X[f"{db}_s7se"] = s7se
'''
e = sub1(e, OLD_S7, NEW_S7, "eng-S7")
wr(ENG, e)
print("patched engine :", ENG)

# ===========================================================================
# 2. renderer: 06_make_outputs.py
# ===========================================================================
MK = os.path.join(HERE, "06_make_outputs.py")
shutil.copy(MK, os.path.join(BAK, "06_make_outputs.py"))
m = rd(MK)

OLD_11 = '''    A("**三种稳健估计量在两库都给出与正态 MLE 相同的旗标判定**；MIMIC-IV 下稳健尺度"
      "（MAD 0.136）远小于 τ（0.272），说明 τ 的一大半来自单个离群对照，"
      "换用稳健估计量后 FLAG_A 反而更牢固。")
    A("")
'''
NEW_11 = '''    A("")
    A("稳健位置估计量的**抽样 SE 不是 σ/√k**：MAD 与 Huber proposal-2 都是 σ 的估计，"
      "而 σ/√k 只对均值型估计量成立（中位数渐近为 `sqrt(π/2)·σ/√k` ≈ 1.2533·σ/√k，"
      "10% 截尾均值需 Tukey–McLaughlin winsorised SE，Huber M 估计需 sandwich SE）。"
      "上表的 μ 区间因此以**控制层非参数自助**（B=" + f"{nc.B_PANEL:,}" + "，seed "
      + f"{nc.SEED}" + "）为主，并与各自正确的渐近 SE 交叉核对，报告两者中更宽者；"
      "FLAG_A 采用保守判据 —— **两个区间都排除 1.00 才算成立**。三种 SE 的对照：")
    A("")
    A("| 库 | 估计量 | se_boot | se_渐近 | 自助 95% CI | 渐近 95% CI | 误用的 σ/√k |")
    A("|---|---|---|---|---|---|---|")
    for db in ("mimic4", "eicu"):
        for s in X[f"{db}_s7se"]:
            crit = ("" if not np.isfinite(s["crit"]) or abs(s["crit"] - nc.Z) < 1e-9
                    else f" (t{int(s['df'])}, crit {s['crit']:.4f})")
            A(f"| {DBLAB[db]} | {s['scenario'].replace('S7_','')} | "
              f"{s['se_boot']:.6f} | {s['se_analytic']:.6f}{crit} | "
              f"{ci(s['boot_lo'], s['boot_hi'])} | {ci(s['an_lo'], s['an_hi'])} | "
              f"{s['se_naive']:.6f} |")
    A("")
    _s7tau = df[(df.group == "S7") & (df.database == "MIMIC-IV") &
                (df.scenario == "S7_median_MAD")].iloc[0]["tau"]
    _s0tau = df[(df.group == "S0") & (df.database == "MIMIC-IV")].iloc[0]["tau"]
    _nA = int(df[(df.group == "S7")]["flag_A_mu_excl_1"].sum())
    _nT = int((df.group == "S7").sum())
    A(f"**三种稳健估计量在两库都给出与正态 MLE 相同的旗标判定**（{_nA}/{_nT} 个稳健拟合"
      "仍排除 1.00；MIMIC-IV FLAG_A/FLAG_B 均成立，eICU FLAG_A 成立、FLAG_B 不成立）。"
      f"MIMIC-IV 的稳健尺度（MAD {_s7tau:.3f}）约为 τ（{_s0tau:.3f}）的一半，说明拟合出的"
      "系统误差散布有一大半来自单个离群对照 metoclopramide。"
      "**但尺度变小并不等于该判定更精确** —— 用正确 SE 后稳健区间并不比正态 MLE 区间窄；"
      "稳健估计量在此的作用是证明 FLAG_A 不依赖正态假设，而不是提供更强的证据。")
    A("")
'''
m = sub1(m, OLD_11, NEW_11, "mk-sec11")

OLD_142 = '''      "Replacing the normal MLE with median/MAD, 10% trimmed and Huber "
      "estimators reproduced every verdict in both databases, although in "
      f"MIMIC-IV the robust scale ({_s7_m4['tau']:.3f}) was half the "
      f"normal-theory tau ({_s0_m4['tau']:.3f}) (Table S5, Figure S1). "
'''
NEW_142 = '''      "Replacing the normal MLE with median/MAD, 10% trimmed and Huber "
      "estimators reproduced every verdict in both databases. Because "
      "tau/sqrt(k) is the standard error of a mean and not of these "
      "estimators, the centre intervals for the robust fits were obtained by "
      f"control-level nonparametric bootstrap (B={nc.B_PANEL:,}, seed "
      f"{nc.SEED}) and cross-checked against the estimator-specific "
      "asymptotic standard errors (sqrt(pi/2) x sigma/sqrt(k) for the median, "
      "the Tukey-McLaughlin winsorised standard error for the trimmed mean, a "
      "sandwich standard error for the Huber estimate), the wider interval "
      "being reported and exclusion of unity being required under both; in "
      f"MIMIC-IV the robust scale ({_s7_m4['tau']:.3f}) was half the "
      f"normal-theory tau ({_s0_m4['tau']:.3f}), which reflects the leverage "
      "of a single outlying control rather than greater precision "
      "(Table S5, Figure S1). "
'''
m = sub1(m, OLD_142, NEW_142, "mk-sec142")

OLD_15 = '''    A("4. **旗标是二值判读**：FLAG_A/FLAG_B 用 95% CI 覆盖与否定义，属于阈值化结论，"
      "边界附近的子集（如 eICU 校准下界 0.4243 vs 阈值 0.43）应结合连续值看。")
    A("")
'''
NEW_15 = '''    A("4. **旗标是二值判读**：FLAG_A/FLAG_B 用 95% CI 覆盖与否定义，属于阈值化结论，"
      "边界附近的子集（如 eICU 校准下界 0.4243 vs 阈值 0.43）应结合连续值看。")
    A("5. **稳健估计量的 SE 不能沿用 σ/√k**：S7 三行的位置估计量都不是均值，"
      "故改用控制层非参数自助为主、估计量专属渐近 SE 交叉核对，报告更宽者。"
      f"但 k={int(df[(df.group=='S0')&(df.database=='MIMIC-IV')].iloc[0]['k'])}/"
      f"{int(df[(df.group=='S0')&(df.database=='eICU')].iloc[0]['k'])} 时自助分布本身很粗糙"
      "（k=16 的样本中位数只有有限个可能取值，自助百分位区间呈阶梯状），"
      "这些区间应当作量级判断而非精确推断；把面板扩到 40–60 个对照才能同时解决 τ 与 SE(μ) "
      "两个精度问题。")
    A("")
'''
m = sub1(m, OLD_15, NEW_15, "mk-sec15")
wr(MK, m)
print("patched render :", MK)

# ===========================================================================
# 3. Table S5 builder footnote
# ===========================================================================
T5 = os.path.join(HERE, "06_make_table_s5.py")
shutil.copy(T5, os.path.join(BAK, "06_make_table_s5.py"))
t = rd(T5)
OLD_FN = '''        "SE(log HR_principal) = 0.129 (MIMIC-IV) and 0.325 (eICU) from the 1000-replicate "
        "patient-level outer bootstrap.",'''
NEW_FN = '''        "SE(log HR_principal) = 0.129 (MIMIC-IV) and 0.325 (eICU) from the 1000-replicate "
        "patient-level outer bootstrap.",
        "In the three robust-null rows the location estimator is not a mean, so "
        "tau/sqrt(k) is not its standard error and is not used. The centre interval "
        "there is the control-level nonparametric bootstrap percentile interval "
        "(B = 10000, seed 20260828) widened to the estimator-specific asymptotic "
        "standard error where the latter is wider: sqrt(pi/2) x sigma/sqrt(k) for the "
        "median, the Tukey-McLaughlin winsorised standard error on t(k - 2g - 1) for "
        "the 10% trimmed mean, and an empirical sandwich standard error for the Huber "
        "M-estimate; exclusion of 1.00 is required under both intervals, and the "
        "larger of the two standard errors enters the calibrated variance in place of "
        "tau^2/k.",'''
t = sub1(t, OLD_FN, NEW_FN, "t5-footnote")
wr(T5, t)
print("patched tableS5:", T5)

print("\nstaged patches OK")
