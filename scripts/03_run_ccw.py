"""Run clone-censor-weight analyses for the locked 24/48/72 h strategies.

This executable writes patient-level person-period files only to the local cache and
aggregate estimates/diagnostics to results.  It performs a deterministic
median-plus-missing-indicator run; the multiply-imputed and full patient-bootstrap
run is a separate definitive stage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import sklearn
import statsmodels.api as sm
from patsy import build_design_matrices, dmatrix
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2")
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
SEED = 20260801


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def db_spec(db: str) -> dict:
    if db == "mimic4":
        return {"dt": 6.0, "age": "age", "cat": ["first_careunit"],
                "primary": "d28", "severity": []}
    if db == "eicu":
        return {"dt": 6.0, "age": "age_num", "cat": ["unittype"],
                "primary": "hosp", "severity": []}
    return {"dt": 24.0, "age": "age_num", "cat": ["first_careunit"],
            "primary": "d28", "severity": []}


def eligible_start(d: pd.DataFrame, grace: float) -> pd.Series:
    # Episode censoring follows the continuous-episode definition (02c output
    # analysis_v2.2.parquet): episode_end_h, not the single-stay icu_los_h.
    deadline = np.minimum(grace, d["episode_end_h"].clip(lower=0))
    eligible = d.init_h.notna() & d.init_h.ge(0) & d.init_h.le(deadline)
    # A recorded order cannot establish initiation after death. Exact ties are
    # conservatively treated as death before documented initiation.
    if "hosp_death" in d:
        known_death = d.death_h.notna() & d.death_h.ge(0)
        if "database" in d and d.database.astype(str).str.lower().eq("eicu").all():
            known_death &= d.hosp_death.eq(1)
        eligible &= (~known_death) | d.init_h.lt(d.death_h)
    return eligible


def design_matrix(d: pd.DataFrame, db: str, extra: list[str] | None = None,
                  fit_columns: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    s = db_spec(db)
    nums = [s["age"], "male", "base_gcs", "base_hr", "comorbidity_count",
            "htn", "afib", "ihd", "chf", "diabetes", "renal",
            "chronic_pulm", "cancer", "dementia"] + s["severity"]
    nums += ["tbi_hemorrhage","tbi_concussion","tbi_other_code",
             "baseline_mechvent","baseline_vasopressor","baseline_sedative",
             "baseline_icp_monitor"]
    if d["base_map"].notna().mean() >= 0.50:
        nums.append("base_map")
    if extra:
        nums += extra
    nums = list(dict.fromkeys(c for c in nums if c in d.columns))
    x = pd.DataFrame(index=d.index)
    for c in nums:
        z = pd.to_numeric(d[c], errors="coerce")
        x[c + "__miss"] = z.isna().astype(float)
        med = float(z.median()) if z.notna().any() else 0.0
        z = z.fillna(med).astype(float)
        if z.nunique() > 2:
            sd = float(z.std(ddof=0))
            if sd > 0:
                z = (z - float(z.mean())) / sd
        x[c] = z
    for c in s["cat"]:
        if c in d.columns:
            one = pd.get_dummies(d[c].fillna("Missing").astype(str), prefix=c,
                                 drop_first=True, dtype=float)
            x = pd.concat([x, one], axis=1)
    x = x.loc[:, x.nunique(dropna=False) > 1]
    if fit_columns is not None:
        x = x.reindex(columns=fit_columns, fill_value=0.0)
        return x.astype(float), fit_columns
    return x.astype(float), list(x.columns)


def logistic_prob(x: pd.DataFrame, y: pd.Series) -> tuple[np.ndarray, LogisticRegression]:
    model = LogisticRegression(C=100.0, solver="lbfgs", max_iter=2000,
                               random_state=SEED)
    model.fit(x, y.astype(int))
    p = model.predict_proba(x)[:, 1]
    return np.clip(p, 0.005, 0.995), model


def add_history(risk: pd.DataFrame, ts: pd.DataFrame, base: pd.DataFrame,
                dt: float, grace: float) -> pd.DataFrame:
    full = risk[["id", "k"]].drop_duplicates().copy()
    for v in ("gcs", "hr", "map"):
        z = ts.loc[ts[v].notna() & ts.offset_h.le(grace), ["id", "offset_h", v]].copy()
        z["available_k"] = np.ceil(np.maximum(z.offset_h, 0) / dt).astype(int)
        z = z[z.available_k.le(int(np.ceil(grace / dt)) - 1)]
        z = z.sort_values(["id", "available_k", "offset_h"]).drop_duplicates(
            ["id", "available_k"], keep="last")
        z = z[["id", "available_k", v]].rename(columns={"available_k": "k", v: f"lag_{v}"})
        full = full.merge(z, on=["id", "k"], how="left")
        full[f"lag_{v}"] = pd.to_numeric(full[f"lag_{v}"], errors="coerce").astype(float)
        full[f"lag_{v}"] = full.groupby("id", sort=False)[f"lag_{v}"].ffill()
        bm = base.set_index("id")[f"base_{v}"]
        full[f"lag_{v}"] = full[f"lag_{v}"].fillna(pd.to_numeric(full.id.map(bm), errors="coerce").astype(float))
    return risk.merge(full, on=["id", "k"], how="left")


def treatment_paths(d: pd.DataFrame, ts: pd.DataFrame, db: str, grace: float,
                    ps_columns: list[str]) -> tuple[pd.DataFrame, dict]:
    dt = db_spec(db)["dt"]
    starts = eligible_start(d, grace)
    start_bin = pd.Series(-1, index=d.index, dtype=int)
    start_bin.loc[starts] = np.maximum(
        0, np.ceil(pd.to_numeric(d.loc[starts, "init_h"], errors="coerce") / dt).astype(int) - 1
    )
    event_death_h = d["death_h"].where(d["death_h"].ge(0), np.inf)
    if db == "eicu":
        event_death_h = d["death_h"].where(d["hosp_death"].eq(1) & d["death_h"].ge(0), np.inf)
    frames = []
    for k, t in enumerate(np.arange(0.0, grace, dt)):
        at = (d.episode_end_h > t) & (event_death_h > t) & (~starts | start_bin.ge(k))
        f = d.loc[at, ["id"]].copy()
        f["k"] = k
        f["t"] = t
        f["start_event"] = (starts.loc[at] & start_bin.loc[at].eq(k)).astype(int).values
        frames.append(f)
    risk = pd.concat(frames, ignore_index=True)
    risk = add_history(risk, ts, d, dt, grace)
    # Preserve explicitly supplied completed-data covariates (notably the
    # original-missingness flags) when reconstructing baseline values on the
    # treatment-risk rows. Otherwise reindexing silently creates all-zero
    # columns and they are removed from the IPCW models as constants.
    supplied_extra = [c for c in ps_columns if c in d.columns]
    base_x, _ = design_matrix(d, db, extra=supplied_extra, fit_columns=ps_columns)
    base_x["id"] = d.id.values
    risk = risk.merge(base_x, on="id", how="left")

    # Full denominator: baseline, interval indicators, and lagged pre-decision history.
    extra_cols = []
    for v in ("lag_gcs", "lag_hr", "lag_map"):
        if risk[v].notna().mean() >= 0.50:
            z = pd.to_numeric(risk[v], errors="coerce")
            risk[v + "__miss"] = z.isna().astype(float)
            z = z.fillna(float(z.median()))
            sd = float(z.std(ddof=0))
            risk[v] = (z - float(z.mean())) / sd if sd > 0 else z * 0
            extra_cols += [v, v + "__miss"]
    kvals = pd.get_dummies(risk.k.astype(str), prefix="k", drop_first=True, dtype=float)
    xden = pd.concat([risk[ps_columns].reset_index(drop=True),
                      risk[extra_cols].reset_index(drop=True), kvals.reset_index(drop=True)], axis=1)
    xden = xden.loc[:, xden.nunique(dropna=False) > 1]
    xnum = pd.concat([risk[ps_columns].reset_index(drop=True),
                      kvals.reset_index(drop=True)], axis=1)
    xnum = xnum.loc[:, xnum.nunique(dropna=False) > 1]
    pden, _ = logistic_prob(xden, risk.start_event)
    pnum, _ = logistic_prob(xnum, risk.start_event)
    risk["p_den"] = pden
    risk["p_num"] = pnum
    risk["ratio_no"] = (1 - pnum) / (1 - pden)
    risk["ratio_yes"] = pnum / pden
    risk["cum_before"] = risk.groupby("id", sort=False).ratio_no.cumprod() / risk.ratio_no
    risk["path_no"] = risk.cum_before * risk.ratio_no
    risk["path_start"] = risk.cum_before * risk.ratio_yes
    diag = {
        "treatment_risk_rows": int(len(risk)),
        "treatment_events": int(risk.start_event.sum()),
        "p_den_min": float(pden.min()), "p_den_max": float(pden.max()),
        "p_num_min": float(pnum.min()), "p_num_max": float(pnum.max()),
        "denominator_columns": list(xden.columns),
        "lagged_columns": extra_cols,
    }
    return risk, diag


def outcome_definition(d: pd.DataFrame, db: str, outcome: str) -> dict[str, np.ndarray]:
    horizon = 28.0 * 24
    if outcome == "d28":
        event = d.d28.fillna(0).astype(int).to_numpy()
        event_time = np.where(event == 1, pd.to_numeric(d.death_h, errors="coerce"), np.inf)
        competing = np.zeros(len(d), dtype=int)
        competing_time = np.repeat(np.inf, len(d))
        natural_end = np.repeat(horizon, len(d))
    else:
        event = d.hosp_death.fillna(0).astype(int).to_numpy()
        death = pd.to_numeric(d.death_h, errors="coerce").to_numpy(dtype=float)
        if db == "mimic4":
            discharge = (pd.to_datetime(d.dischtime) - pd.to_datetime(d.intime)).dt.total_seconds().to_numpy() / 3600
        elif db == "mimic3":
            discharge = (pd.to_datetime(d.DISCHTIME) - pd.to_datetime(d.INTIME)).dt.total_seconds().to_numpy() / 3600
        else:
            discharge = pd.to_numeric(d.hospitaldischargeoffset, errors="coerce").to_numpy(dtype=float) / 60
        death = np.where(np.isfinite(death), death, discharge)
        event = ((event == 1) & np.isfinite(death) & (death >= 0) & (death <= horizon)).astype(int)
        event_time = np.where(event == 1, death, np.inf)
        competing = ((event == 0) & np.isfinite(discharge) & (discharge >= 0) &
                     (discharge <= horizon)).astype(int)
        competing_time = np.where(competing == 1, discharge, np.inf)
        natural_end = np.minimum(horizon, np.minimum(event_time, competing_time))
    event_time = np.where(np.isfinite(event_time), np.clip(event_time, 1e-6, horizon), np.inf)
    competing_time = np.where(np.isfinite(competing_time), np.clip(competing_time, 1e-6, horizon), np.inf)
    return {"event":event,"event_time":event_time,"competing":competing,
            "competing_time":competing_time,"natural_end":natural_end}


def make_person_period(d: pd.DataFrame, paths: pd.DataFrame, db: str, grace: float,
                       outcome: str, base_weight: np.ndarray) -> tuple[pd.DataFrame, dict]:
    dt = db_spec(db)["dt"]
    od = outcome_definition(d, db, outcome)
    event, event_time = od["event"], od["event_time"]
    competing, competing_time, natural_end = od["competing"], od["competing_time"], od["natural_end"]
    early = eligible_start(d, grace).to_numpy()
    init = pd.to_numeric(d.init_h, errors="coerce").to_numpy(dtype=float)
    deadline = np.minimum(grace, np.maximum(pd.to_numeric(d.episode_end_h, errors="coerce").to_numpy(), 0))
    lookup = {(str(r.id), int(r.k)): (float(r.path_no), float(r.path_start))
              for r in paths[["id","k","path_no","path_start"]].itertuples(index=False)}
    last_k = paths.groupby("id").k.max().to_dict()
    start_k = np.zeros(len(init), dtype=int)
    start_k[early] = np.maximum(0, np.ceil(init[early] / dt).astype(int) - 1)
    rows = []
    horizon = 28.0 * 24
    artificial_a = 0; artificial_b = 0
    for i, row in enumerate(d.itertuples(index=False)):
        ident = str(row.id)
        for arm in (0, 1):  # 0 no initiation; 1 initiate
            censor = init[i] if (arm == 0 and early[i]) else (deadline[i] if (arm == 1 and not early[i]) else np.inf)
            if np.isfinite(censor) and censor < natural_end[i] - 1e-9:
                if arm == 1: artificial_a += 1
                else: artificial_b += 1
            final = min(horizon, censor, natural_end[i])
            if final <= 0 and not (event[i] == 1 and event_time[i] <= censor + 1e-9):
                continue
            t = 0.0
            while t < final - 1e-10:
                stop = min(t + dt, final)
                ev = int(event[i] == 1 and event_time[i] > t and event_time[i] <= stop + 1e-9 and event_time[i] <= censor + 1e-9)
                comp = int(competing[i] == 1 and competing_time[i] > t and competing_time[i] <= stop + 1e-9 and competing_time[i] <= censor + 1e-9)
                k = min(int(np.floor(t / dt)), int(last_k.get(ident, 0)))
                no_path, yes_path = lookup.get((ident, k), (1.0, 1.0))
                if arm == 1 and early[i] and t + 1e-9 >= init[i]:
                    sk = min(int(start_k[i]), int(last_k.get(ident, 0)))
                    ipc = lookup.get((ident, sk), (1.0, 1.0))[1]
                else:
                    ipc = no_path
                rows.append((ident, arm, t, stop, ev, comp, int(np.floor(t / dt)), base_weight[i], ipc))
                if ev or comp:
                    break
                t = stop
    pp = pd.DataFrame(rows, columns=["id","arm","tstart","tstop","event","competing","period","base_weight","ipcw"])
    pp["weight_raw"] = pp.base_weight * pp.ipcw
    # Normalize separately by strategy, then truncate at global P1/P99.
    pp["weight"] = pp.weight_raw / pp.groupby("arm").weight_raw.transform("mean")
    lo, hi = pp.weight.quantile([0.01, 0.99])
    pp["weight_trunc"] = pp.weight.clip(lo, hi)
    pp["weight_cap10"] = pp.weight.clip(upper=10)
    diag = {
        "rows": int(len(pp)), "events_by_arm": pp.groupby("arm").event.sum().astype(int).to_dict(),
        "competing_discharges_by_arm": pp.groupby("arm").competing.sum().astype(int).to_dict(),
        "artificial_censor_A": int(artificial_a), "artificial_censor_B": int(artificial_b),
        "time_zero_clones": int(2*len(d)),
        "early_deaths_in_both_arms": int(sum(
            pp.loc[pp.event.eq(1) & pp.tstop.le(grace)].groupby("id").arm.nunique().eq(2)
        )),
        "weight_quantiles": {str(q): float(pp.weight.quantile(q)) for q in [0,.01,.5,.99,1]},
        "truncation_bounds": [float(lo), float(hi)],
        "truncated_fraction": float(((pp.weight < lo) | (pp.weight > hi)).mean()),
    }
    return pp, diag


def weighted_smd(d: pd.DataFrame, treated: np.ndarray, p: np.ndarray, db: str,
                 estimand: str = "overlap") -> dict:
    x, _ = design_matrix(d, db)
    if estimand == "iptw":
        marg = float(treated.mean())
        wt = np.where(treated == 1, marg / p, (1 - marg) / (1 - p))
    elif estimand == "overlap":
        wt = np.where(treated == 1, 1 - p, p)
    else:
        wt = np.ones(len(treated))
    out = {}
    for c in x.columns:
        z = x[c].to_numpy(dtype=float)
        a = treated == 1
        if a.sum() == 0 or (~a).sum() == 0:
            continue
        m1 = np.average(z[a], weights=wt[a]); m0 = np.average(z[~a], weights=wt[~a])
        v1 = np.average((z[a]-m1)**2, weights=wt[a]); v0 = np.average((z[~a]-m0)**2, weights=wt[~a])
        den = np.sqrt((v1+v0)/2)
        out[c] = float(abs(m1-m0)/den) if den > 0 else 0.0
    return {"max_abs_smd": float(max(out.values(), default=0)),
            "n_above_0.1": int(sum(v >= .1 for v in out.values())), "all": out}


def pooled_logistic(pp: pd.DataFrame, weight_col: str = "weight_trunc") -> dict:
    z = pp.copy()
    # Piecewise-exponential hazards are constant within each prespecified
    # interval. Partial event/discharge intervals retain their exact exposure
    # duration through the offset but must not alter the time-basis value.
    z["start_day"] = z.tstart / 24.0
    basis = dmatrix("bs(start_day, df=5, degree=3, include_intercept=False)", z, return_type="dataframe")
    basis_info = basis.design_info
    basis.columns = [f"s{i}" for i in range(basis.shape[1])]
    # Patsy adds an intercept column; an explicit constant below is sufficient.
    if basis.iloc[:, 0].nunique() == 1:
        basis = basis.iloc[:, 1:]
        basis.columns = [f"s{i}" for i in range(basis.shape[1])]
    x = pd.DataFrame({"arm": z.arm.astype(float).values})
    for c in basis.columns:
        x[c] = basis[c].to_numpy()
        x[f"arm_{c}"] = x.arm * x[c]
    x = sm.add_constant(x, has_constant="add")
    nominal_dt = float((z.tstop-z.tstart).round(6).mode().iloc[0])
    duration_fraction = np.clip((z.tstop-z.tstart).to_numpy(dtype=float) / nominal_dt, 1e-8, 1)
    offset = np.log(duration_fraction)
    def fit_cause(y: pd.Series):
        model = sm.GLM(y, x,
                       family=sm.families.Poisson(),
                       freq_weights=z[weight_col], offset=offset)
        return model.fit(maxiter=100, disp=0)
    fit = fit_cause(z.event)
    fit_comp = fit_cause(z.competing) if z.competing.sum() > 0 else None
    # Standardized discrete hazards on the observed interval grid.
    grid = z.groupby("period", as_index=False).agg(tstart=("tstart","min"), tstop=("tstop","max"))
    grid["start_day"] = grid.tstart / 24.0
    gb = pd.DataFrame(build_design_matrices([basis_info], grid)[0], index=grid.index,
                      columns=basis_info.column_names)
    if gb.iloc[:, 0].nunique() == 1:
        gb = gb.iloc[:, 1:]
    gb.columns = basis.columns
    risks = {}; max_hazard_sum = 0.0
    for arm in (0, 1):
        gx = pd.DataFrame({"arm": np.repeat(float(arm), len(grid))})
        for c in gb.columns:
            gx[c] = gb[c].to_numpy(); gx[f"arm_{c}"] = arm * gx[c]
        gx = sm.add_constant(gx, has_constant="add").reindex(columns=x.columns, fill_value=0.0)
        mu = np.clip(fit.predict(gx, offset=np.zeros(len(gx))), 0, None)
        h = 1-np.exp(-mu)
        if fit_comp is None:
            risks[arm] = float(1 - np.prod(1 - h))
        else:
            muc = np.clip(fit_comp.predict(gx, offset=np.zeros(len(gx))), 0, None)
            # Exact transition probabilities for two piecewise-constant
            # cause-specific hazards in the same interval.
            total = mu + muc
            leave = 1-np.exp(-total)
            h = np.divide(mu, total, out=np.zeros_like(mu), where=total>0) * leave
            hc = np.divide(muc, total, out=np.zeros_like(muc), where=total>0) * leave
            max_hazard_sum = max(max_hazard_sum, float(total.max()))
            surv = 1.0; cif = 0.0
            for hd, hdisc in zip(h, hc):
                cif += surv * hd
                surv *= max(0.0, 1.0-hd-hdisc)
            risks[arm] = float(cif)
    rd = risks[1] - risks[0]
    rr = risks[1] / risks[0] if risks[0] > 0 else np.nan
    return {"risk_no_init": risks[0], "risk_init": risks[1], "risk_difference": rd,
            "risk_ratio": rr, "converged": bool(fit.converged),
            "iterations": int(fit.fit_history.get("iteration", -1)),
            "link":"piecewise_exponential_poisson_log_with_log_duration_offset",
            "risk_function":"cumulative_incidence_with_live_discharge_competing" if fit_comp is not None else "one_minus_survival",
            "competing_model_converged":bool(fit_comp.converged) if fit_comp is not None else None,
            "maximum_predicted_sum_of_cause_cumulative_hazards_per_interval":max_hazard_sum if fit_comp is not None else None,
            "nominal_interval_h":nominal_dt,
            "arm_log_hazard_coef": float(fit.params["arm"]),
            "arm_log_hazard_se_model": float(fit.bse["arm"])}


def run(db: str, grace: float, outcome: str, estimand: str, m3_time: str="exclude") -> Path:
    # Episode-aware analysis set: 02c merged continuous-episode columns into
    # *_analysis_v2.2.parquet; episode_end_h is the censoring boundary.
    d = pd.read_parquet(CACHE / f"{db}_analysis_v2.2.parquet")
    ts = pd.read_parquet(CACHE / f"{db}_physiology.parquet")
    d = d.loc[d.prevalent.eq(0)].copy().reset_index(drop=True)
    if db == "mimic3" and "same_day_anybb" in d.columns:
        if m3_time == "exclude":
            d = d.loc[~d.same_day_anybb.fillna(False)].copy().reset_index(drop=True)
        elif m3_time in ("earliest","latest"):
            d["init_h"] = pd.to_numeric(d[f"init_h_{m3_time}"], errors="coerce")
        else:
            raise ValueError(f"Unsupported MIMIC-III timing convention: {m3_time}")
    d["id"] = d.id.astype(str); ts["id"] = ts.id.astype(str)
    early = eligible_start(d, grace).astype(int)
    x, cols = design_matrix(d, db)
    p, _ = logistic_prob(x, early)
    if estimand == "overlap":
        base_weight = p * (1 - p)
    elif estimand == "iptw":
        # Stabilized IPTW: marginal initiation fraction in numerator.
        marg = float(early.mean())
        base_weight = np.where(early == 1, marg / p, (1 - marg) / (1 - p))
    else:
        base_weight = np.ones(len(d))
    paths, pathdiag = treatment_paths(d, ts, db, grace, cols)
    pp, ppdiag = make_person_period(d, paths, db, grace, outcome, base_weight)
    suffix = f"_{m3_time}" if db == "mimic3" and m3_time != "exclude" else ""
    ppname = f"pp_{db}_{outcome}_g{int(grace)}_{estimand}{suffix}.parquet"
    ppp = CACHE / ppname; pp.to_parquet(ppp, index=False)
    estimate = pooled_logistic(pp, "weight_trunc")
    untruncated = pooled_logistic(pp, "weight")
    cap10 = pooled_logistic(pp, "weight_cap10")
    smd = weighted_smd(d, early.to_numpy(), p, db, estimand)
    first = pp.sort_values(["id","arm","tstart"]).drop_duplicates(["id","arm"])
    ess = {str(int(a)): float((g.weight_trunc.sum()**2)/(g.weight_trunc.pow(2).sum()))
           for a,g in first.groupby("arm")}
    res = {
        "analysis_version":"ccw48_v2.3_technical_median_indicator_exact_competing_transition",
        "definitive":False,
        "limitation":"Technical effect run; MI m=20 and full 1000 patient bootstrap are pending.",
        "generated_utc":datetime.now(timezone.utc).isoformat(),
        "database":db,"grace_h":grace,"outcome":outcome,"estimand":estimand,
        "outcome_label":"28-day all-cause mortality" if outcome=="d28" else "28-day in-hospital death cumulative incidence with live discharge competing",
        "followup_horizon_h":28.0*24,
        "mimic3_timing_convention":m3_time if db=="mimic3" else None,
        "n":int(len(d)),"observed_early_initiators":int(early.sum()),
        "initiation_fraction":float(early.mean()),
        "propensity":{"min":float(p.min()),"p01":float(np.quantile(p,.01)),
                      "median":float(np.median(p)),"p99":float(np.quantile(p,.99)),"max":float(p.max())},
        "balance_observed_groups_overlap_weighted":smd,
        "treatment_model":pathdiag,"clone_person_period":ppdiag,"ess_first_row":ess,
        "principal_p1p99":estimate,"untruncated":untruncated,"cap10":cap10,
        "input_analysis_sha256":sha256(CACHE/f"{db}_analysis_v2.2.parquet"),
        "input_physiology_sha256":sha256(CACHE/f"{db}_physiology.parquet"),
        "person_period_sha256":sha256(ppp),"script_sha256":sha256(Path(__file__)),
        "runtime":{"python":platform.python_version(),"pandas":pd.__version__,
                   "numpy":np.__version__,"pyarrow":pyarrow.__version__,
                   "sklearn":sklearn.__version__,"statsmodels":sm.__version__},
    }
    rp = RESULTS / f"03_ccw_{db}_{outcome}_g{int(grace)}_{estimand}{suffix}.json"
    rp.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"DONE={db} outcome={outcome} grace={grace:g} estimand={estimand} "
          f"n={len(d)} init={early.sum()} RD={estimate['risk_difference']:.4f} "
          f"RR={estimate['risk_ratio']:.3f} maxSMD={smd['max_abs_smd']:.3f}")
    return rp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", choices=["mimic4","eicu","mimic3"], required=True)
    ap.add_argument("--grace", type=float, required=True)
    ap.add_argument("--outcome", choices=["d28","hosp"], default=None)
    ap.add_argument("--estimand", choices=["overlap","ate","iptw"], default="overlap")
    ap.add_argument("--m3-time", choices=["exclude","earliest","latest"], default="exclude")
    args = ap.parse_args()
    outcome = args.outcome or db_spec(args.db)["primary"]
    run(args.db,args.grace,outcome,args.estimand,args.m3_time)


if __name__ == "__main__":
    main()
