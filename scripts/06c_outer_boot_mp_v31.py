"""CCW48 v3.1 MULTIPROCESS outer-bootstrap engine (DEV-3).

Same statistics as 06b_outer_boot_v31.py (SPEC v3.1 §2), engineered for speed
and crash resilience on the 12-core host:

  - One task per bootstrap index b_i, farmed to a ProcessPoolExecutor.
  - Each b_i uses its OWN deterministic rng seed  default_rng([SEED, db_off, b_i])
    (order-independent; draws differ from the sequential 06b stream — both are
    valid iid bootstrap samples; documented in DEV-3).
  - Worker initializer loads data + 03/05 modules once per worker process.
  - Checkpoint every 25 completed tasks (completed b_i -> thetas); resume skips
    them. BrokenProcessPool -> checkpoint, rebuild pool, continue (max 15).
  - Inner resilience + outer .bat watchdog + 30-min cron = three layers.

PI ruling R3: mimic3 refused.
"""
from __future__ import annotations
import argparse, importlib.util, json, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix, build_design_matrices
from sklearn.experimental import enable_iterative_imputer  # noqa:F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression

SEED = 20260824
HORIZON = 28.0*24
LOCKED_NUM = ['age', 'base_gcs', 'base_hr', 'base_map']
LOCKED_BIN = ['male', 'htn', 'afib', 'ihd', 'chf', 'diabetes', 'renal', 'chronic_pulm',
              'cancer', 'dementia', 'tbi_hemorrhage', 'baseline_vasopressor',
              'baseline_sedative', 'baseline_mechvent']

# ---- worker globals (set by _init_worker; each process independent) ----
W = {}

def _load_modules():
    root = Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2")
    sp = importlib.util.spec_from_file_location('ccw', root/'scripts/03_run_ccw.py')
    ccw = importlib.util.module_from_spec(sp); sp.loader.exec_module(ccw)
    sp2 = importlib.util.spec_from_file_location('mi', root/'scripts/05_mi_ccw.py')
    mi = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(mi)
    return ccw, mi

def _init_worker(db, grace, outcome):
    ccw, mi = _load_modules()
    cache = Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2\cache")
    d0 = pd.read_parquet(cache/f'{db}_analysis_v2.2.parquet')
    d0 = d0[d0.prevalent.eq(0)].copy().reset_index(drop=True); d0.id = d0.id.astype(str)
    ts = pd.read_parquet(cache/f'{db}_physiology.parquet'); ts.id = ts.id.astype(str)
    ts_sorted = ts.sort_values('id', kind='stable').reset_index(drop=True)
    ranges = {k: (v[0], v[-1]+1) for k, v in ts_sorted.groupby('id', sort=False).indices.items()}
    W.update(db=db, grace=grace, outcome=outcome, ccw=ccw, mi=mi,
             d0=d0, ts=ts, ts_sorted=ts_sorted, ranges=ranges,
             earlyA=ccw.eligible_start(d0, grace).to_numpy(int))
    W['ppA'], W['PA'] = build_lineA(d0, db, grace, outcome, ccw)
    W['xcellA'], W['gbA'] = spline_xcell(W['ppA'], W['PA'])

# ---- shared statistical components (identical algebra to 06b) ----
def fit_prob(x, y):
    m = LogisticRegression(C=100., solver='lbfgs', max_iter=2000, random_state=SEED)
    m.fit(x, y)
    return np.clip(m.predict_proba(x)[:, 1], .005, .995)

def completed_draw(d0, db, grace, outcome, seed, mi):
    f, cols = mi.imputation_frame(d0, db, grace, outcome)
    imp = IterativeImputer(random_state=seed, sample_posterior=True, max_iter=10,
                           initial_strategy='median', skip_complete=True)
    z = pd.DataFrame(imp.fit_transform(f), columns=f.columns, index=f.index)
    d = d0.copy()
    original_missing = [c for c in cols if d0[c].isna().any()]
    for c in original_missing: d[f'origmiss_{c}'] = d0[c].isna().astype(float)
    for c in cols: d[c] = z[c]
    if 'base_gcs' in d: d.base_gcs = d.base_gcs.clip(3, 15)
    if 'base_hr'  in d: d.base_hr  = d.base_hr.clip(20, 250)
    if 'base_map' in d: d.base_map = d.base_map.clip(20, 200)
    return d

def cell_outcome(E, D, C, xcell, P, fit_diag):
    def cause(events):
        keep = (E > 0) & np.isfinite(E) & np.isfinite(events)
        model = sm.GLM(events[keep], xcell.loc[keep], family=sm.families.Poisson(),
                       offset=np.log(E[keep]))
        try:
            return model.fit(maxiter=100, disp=0)
        except (ValueError, np.linalg.LinAlgError):
            fit_diag['poisson_ridge_fallbacks'] += 1
            return model.fit_regularized(alpha=1e-8, L1_wt=0, maxiter=1000)
    fd = cause(D); fc = cause(C) if C.sum() > 0 else None; risks = []
    for arm in (0, 1):
        x = xcell.iloc[arm*P:(arm+1)*P]
        if fc is None:
            hd = 1-np.exp(-np.clip(fd.predict(x), 0, None)); r = 1-np.prod(1-hd)
        else:
            ld = np.clip(fd.predict(x), 0, None); lc = np.clip(fc.predict(x), 0, None)
            total = ld+lc; leave = 1-np.exp(-total)
            hd = np.divide(ld, total, out=np.zeros_like(ld), where=total > 0)*leave
            hc = np.divide(lc, total, out=np.zeros_like(lc), where=total > 0)*leave
            surv = 1.; r = 0.
            for a, bb in zip(hd, hc): r += surv*a; surv *= max(0., 1-a-bb)
        risks.append(float(r))
    return risks[1]-risks[0], (risks[1]/risks[0] if risks[0] > 0 else np.nan), risks[0], risks[1]

def spline_xcell(pp, P):
    FORM = 'bs(start_day, df=5, degree=3, include_intercept=False)'
    pp2 = pp.copy(); pp2['start_day'] = pp2.tstart/24.
    dm = dmatrix(FORM, pp2, return_type='matrix')
    info = dm.design_info
    dm_frame = pd.DataFrame(np.asarray(dm), columns=info.column_names)
    if dm_frame.iloc[:, 0].nunique() == 1: dm_frame = dm_frame.iloc[:, 1:]
    grid = pp2.groupby('period', as_index=False).agg(tstart=('tstart', 'min'))
    grid['start_day'] = grid.tstart/24.
    gb = pd.DataFrame(np.asarray(build_design_matrices([info], grid)[0]),
                      columns=info.column_names)
    if gb.iloc[:, 0].nunique() == 1: gb = gb.iloc[:, 1:]
    assert list(gb.columns) == list(dm_frame.columns), 'spline basis column mismatch'
    gb.columns = [f's{i}' for i in range(gb.shape[1])]
    cells = []
    for arm in (0, 1):
        x = pd.DataFrame({'arm': np.repeat(float(arm), len(grid))})
        for c in gb.columns:
            x[c] = gb[c].to_numpy(); x[f'arm_{c}'] = arm*x[c].to_numpy()
        cells.append(sm.add_constant(x, has_constant='add'))
    return pd.concat(cells, ignore_index=True), gb

def build_lineA(d0, db, grace, outcome, ccw):
    od = ccw.outcome_definition(d0, db, outcome)
    ev, evt = od['event'], od['event_time']
    comp, compt, nend = od['competing'], od['competing_time'], od['natural_end']
    early = ccw.eligible_start(d0, grace).to_numpy(bool)
    init = pd.to_numeric(d0.init_h, errors='coerce').to_numpy(float)
    ftime = np.minimum(nend, HORIZON)
    rows = []
    for i in range(len(d0)):
        fin = ftime[i]
        if not np.isfinite(fin) or fin <= 0: continue
        start_tx = early[i] and np.isfinite(init[i]) and init[i] < fin-1e-9
        cut_u = init[i] if start_tx else fin
        rows.append((i, 0, 0., cut_u,
                     int(ev[i] == 1 and 0 < evt[i] <= cut_u+1e-9),
                     int(comp[i] == 1 and 0 < compt[i] <= cut_u+1e-9)))
        if start_tx:
            rows.append((i, 1, init[i], fin,
                         int(ev[i] == 1 and evt[i] <= fin+1e-9),
                         int(comp[i] == 1 and compt[i] <= fin+1e-9)))
    pp = pd.DataFrame(rows, columns=['pid', 'tx', 'tstart', 'tstop', 'event', 'competing'])
    dt = ccw.db_spec(db)['dt']
    pp['period'] = (pp.tstart/dt).astype(int)
    P = int(pp.period.max())+1
    pp['cell'] = pp.tx.to_numpy(int)*P + pp.period.to_numpy(int)
    return pp, P

def locked_ps_matrix(d):
    X = {}
    for v in LOCKED_NUM:
        z = pd.to_numeric(d[v], errors='coerce').to_numpy(float)
        miss = (~np.isfinite(z)).astype(float)
        med = np.nanmedian(np.where(np.isfinite(z), z, np.nan))
        z = np.where(np.isfinite(z), z, med)
        X[v] = z; X[v+'_miss'] = miss
    for v in LOCKED_BIN:
        z = pd.to_numeric(d[v], errors='coerce').to_numpy(float)
        X[v] = np.where(np.isfinite(z) & (z > 0), 1., 0.)
    return pd.DataFrame(X)

def lineA_estimate(ppA, P, xcellA, gbA, d, early, fit_diag):
    X = locked_ps_matrix(d)
    ps = fit_prob(X.to_numpy(), early.astype(int))
    w_ato = np.where(early == 1, 1-ps, ps)
    pid = ppA.pid.to_numpy(int); w = w_ato[pid]
    dur = (ppA.tstop-ppA.tstart).to_numpy(float)
    E = np.bincount(ppA.cell, weights=w*dur, minlength=2*P)
    D = np.bincount(ppA.cell, weights=w*ppA.event.to_numpy(float), minlength=2*P)
    C = np.bincount(ppA.cell, weights=w*ppA.competing.to_numpy(float), minlength=2*P)
    rd, rr, r0, r1 = cell_outcome(E, D, C, xcellA, P, fit_diag)
    xh = pd.DataFrame({'arm': np.repeat([0., 1.], len(gbA))})
    for c in gbA.columns: xh[c] = np.tile(gbA[c].to_numpy(), 2)
    xh = sm.add_constant(xh, has_constant='add')
    keep = E > 0
    model = sm.GLM(D[keep], xh.loc[keep], family=sm.families.Poisson(), offset=np.log(E[keep]))
    try:
        fit = model.fit(maxiter=100, disp=0)
    except (ValueError, np.linalg.LinAlgError):
        fit_diag['poisson_ridge_fallbacks'] += 1
        fit = model.fit_regularized(alpha=1e-8, L1_wt=0, maxiter=1000)
    return dict(rd=rd, rr=rr, r0=r0, r1=r1, log_hr=float(fit.params['arm']),
                ps_q=np.quantile(ps, [.01, .5, .99]).tolist(), pct_ps001=float(np.mean(ps < .01)),
                ess_ato=float(w_ato.sum()**2/np.sum(w_ato**2)))

def ccw_estimate(d, ts, db, grace, outcome, ccw, fit_diag):
    early = ccw.eligible_start(d, grace).astype(int)
    missing_flags = [c for c in d.columns if c.startswith('origmiss_')]
    xps, cols = ccw.design_matrix(d, db, extra=missing_flags)
    risk, diag = ccw.treatment_paths(d, ts, db, grace, cols)
    kvals = pd.get_dummies(risk.k.astype(str), prefix='k', drop_first=True, dtype=float)
    extra = diag['lagged_columns']
    xden = pd.concat([risk[cols].reset_index(drop=True), risk[extra].reset_index(drop=True),
                      kvals.reset_index(drop=True)], axis=1)
    xden = xden.loc[:, xden.nunique(dropna=False) > 1]
    xnum = pd.concat([risk[cols].reset_index(drop=True), kvals.reset_index(drop=True)], axis=1)
    xnum = xnum.loc[:, xnum.nunique(dropna=False) > 1]
    idmap = {v: i for i, v in enumerate(d.id.astype(str))}
    risk_pid = risk.id.astype(str).map(idmap).to_numpy(int)
    order = np.lexsort((risk.k.to_numpy(int), risk_pid))
    risk = risk.iloc[order].reset_index(drop=True)
    xden = xden.iloc[order].reset_index(drop=True); xnum = xnum.iloc[order].reset_index(drop=True)
    risk_pid = risk_pid[order]
    K = int(np.ceil(grace/ccw.db_spec(db)['dt'])); pidx = np.full((len(d), K), -1, dtype=int)
    pidx[risk_pid, risk.k.to_numpy(int)] = np.arange(len(risk))
    pp, _ = ccw.make_person_period(d, risk, db, grace, outcome, np.ones(len(d)))
    pp.id = pp.id.astype(str)
    ppid = pp.id.map(idmap).to_numpy(int); dt = ccw.db_spec(db)['dt']
    lastk = np.max(np.where(pidx >= 0, np.arange(pidx.shape[1])[None, :], -1), axis=1)
    lastk = np.maximum(lastk, 0)
    pk = np.minimum((pp.tstart.to_numpy()/dt).astype(int), lastk[ppid])
    ppidx = pidx[ppid, pk]; ppidx = np.where(ppidx >= 0, ppidx, 0)
    init = pd.to_numeric(d.init_h, errors='coerce').to_numpy(float)
    sk = np.zeros(len(d), dtype=int); eb = early.astype(bool)
    sk[eb] = np.maximum(0, np.ceil(init[eb]/dt).astype(int)-1)
    sidx = pidx[np.arange(len(d)), np.minimum(sk, pidx.shape[1]-1)]
    sidx = np.where(sidx >= 0, sidx, 0)
    use = (pp.arm.to_numpy(int) == 1) & eb[ppid] & (pp.tstart.to_numpy()+1e-9 >= init[ppid])
    dur = (pp.tstop.to_numpy()-pp.tstart.to_numpy())/dt
    P = int(pp.period.max())+1
    cell = pp.arm.to_numpy(int)*P + pp.period.to_numpy(int)
    ev = pp.event.to_numpy(float); comp = pp.competing.to_numpy(float)
    xcell, _ = spline_xcell(pp, P)
    ps = fit_prob(xps, early)
    pdn = fit_prob(xden, risk.start_event.to_numpy(int))
    pnm = fit_prob(xnum, risk.start_event.to_numpy(int))
    rn = (1-pnm)/(1-pdn); ry = pnm/pdn
    no = np.empty(len(risk)); yes = np.empty(len(risk))
    cuts = np.r_[0, np.flatnonzero(np.diff(risk_pid))+1, len(risk)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        cp = np.cumprod(rn[a:b]); no[a:b] = cp; yes[a:b] = np.r_[1., cp[:-1]]*ry[a:b]
    ipc = no[ppidx].copy(); ipc[use] = yes[sidx[ppid[use]]]
    bw = ps*(1-ps); raw = bw[ppid]*ipc
    wn = raw.copy()
    for arm in (0, 1):
        a = pp.arm.to_numpy(int) == arm
        wn[a] /= np.mean(raw[a])
    def wq(v, q):
        o2 = np.argsort(v); vv = v[o2]; cw = np.cumsum(np.ones(len(v)))[o2]
        return float(vv[min(np.searchsorted(cw, q*len(v)), len(v)-1)])
    lo = wq(wn, .01); hi = wq(wn, .99)
    wt = np.clip(wn, lo, hi)
    E = np.bincount(cell, weights=wt*dur, minlength=2*P)
    D = np.bincount(cell, weights=wt*ev, minlength=2*P)
    C = np.bincount(cell, weights=wt*comp, minlength=2*P)
    rd, rr, r0, r1 = cell_outcome(E, D, C, xcell, P, fit_diag)
    return dict(rd=rd, rr=rr, r0=r0, r1=r1)

def resample(d0, ranges, s):
    d_b = d0.iloc[s].reset_index(drop=True).copy()
    orig = d0.id.to_numpy()[s]
    d_b.id = [f'{o}#{k}' for k, o in enumerate(orig)]
    counts, blocks = [], []
    for o in orig:
        a, b = ranges.get(o, (0, 0)); counts.append(b-a)
        blocks.append(np.arange(a, b))
    ts_b = W['ts_sorted'].iloc[np.concatenate(blocks)].copy() if blocks else W['ts_sorted'].iloc[0:0].copy()
    ts_b['id'] = np.repeat(d_b.id.to_numpy(), counts)
    return d_b, ts_b

def task_b(payload):
    """One bootstrap index: everything self-contained in the worker."""
    b_i, db, grace, outcome, db_off, M = payload
    rng = np.random.default_rng([SEED, db_off, b_i])
    d0, ranges, ccw, mi = W['d0'], W['ranges'], W['ccw'], W['mi']
    n = len(d0)
    s = rng.integers(0, n, size=n)
    d_b, ts_b = resample(d0, ranges, s)
    early_b = ccw.eligible_start(d_b, grace).to_numpy(int)
    ppA_b, PA_b = build_lineA(d_b, db, grace, outcome, ccw)
    xcellA_b, gbA_b = spline_xcell(ppA_b, PA_b)
    fit_diag = {'poisson_ridge_fallbacks': 0}
    out = {'A': None, 'C': None, 'errs': {}}
    thA, thC = [], []
    for j in range(M):
        d = completed_draw(d_b, db, grace, outcome, SEED+200000+b_i*M+j, mi)
        try: thA.append(lineA_estimate(ppA_b, PA_b, xcellA_b, gbA_b, d, early_b, fit_diag))
        except Exception as exc:
            out['errs'].setdefault('A', f'{type(exc).__name__}: {str(exc)[:100]}')
        try: thC.append(ccw_estimate(d, ts_b, db, grace, outcome, ccw, fit_diag))
        except Exception as exc:
            out['errs'].setdefault('C', f'{type(exc).__name__}: {str(exc)[:100]}')
    if len(thA) >= max(1, M//2):
        rd = float(np.mean([t['rd'] for t in thA]))
        rr = float(np.exp(np.mean([np.log(t['rr']) for t in thA if t['rr'] > 0])))
        out['A'] = dict(rd=rd, rr=rr,
                        r0=float(np.mean([t['r0'] for t in thA])),
                        r1=float(np.mean([t['r1'] for t in thA])),
                        hr=float(np.exp(np.mean([t['log_hr'] for t in thA]))))
    if len(thC) >= max(1, M//2):
        rd = float(np.mean([t['rd'] for t in thC]))
        rr = float(np.exp(np.mean([np.log(t['rr']) for t in thC if t['rr'] > 0])))
        out['C'] = dict(rd=rd, rr=rr,
                        r0=float(np.mean([t['r0'] for t in thC])),
                        r1=float(np.mean([t['r1'] for t in thC])))
    return b_i, out

def combine_points(pts):
    out = dict(rd=float(np.mean([t['rd'] for t in pts])),
               rr=float(np.exp(np.mean([np.log(t['rr']) for t in pts if t['rr'] > 0]))),
               r0=float(np.mean([t['r0'] for t in pts])),
               r1=float(np.mean([t['r1'] for t in pts])))
    hrs = [t['log_hr'] for t in pts if np.isfinite(t.get('log_hr', np.nan))]
    if hrs: out['hr'] = float(np.exp(np.mean(hrs)))
    return out

def run(db, outcome, grace, B, M, workers):
    if db == 'mimic3':
        sys.exit('[R3 RULING 2026-08-24] mimic3 removed from all analysis; refusing to run.')
    started = time.time()
    results_dir = Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2\results")
    CKPT = results_dir/f'_ckpt_v31_mp_{db}_{outcome}_g{grace}_B{B}_M{M}.pkl'
    db_off = {'mimic4': 11, 'eicu': 22}[db]
    # checkpoint load
    completed = {}; point_thetas = {'A': [], 'C': []}; fail = {'A': 0, 'C': 0}
    fail_types = {'A': {}, 'C': {}}; diag_snapshot = {}; elapsed0 = 0.0
    if B >= 1000 and CKPT.exists():
        try:
            st = pickle.loads(CKPT.read_bytes())
            completed = st['completed']; point_thetas = st['point_thetas']
            fail = st['fail']; fail_types = st['fail_types']; diag_snapshot = st['diagnostics']
            elapsed0 = st['elapsed0']
            print(f'[resume] checkpoint loaded: {len(completed)} bootstraps done', flush=True)
        except Exception as exc:
            print(f'[resume] unreadable ({exc}); fresh start', flush=True)
            completed = {}; point_thetas = {'A': [], 'C': []}; fail = {'A': 0, 'C': 0}
            fail_types = {'A': {}, 'C': {}}; diag_snapshot = {}; elapsed0 = 0.0
    # main-process context for point draws
    ccw, mi = _load_modules()
    d0 = pd.read_parquet(Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2\cache")/f'{db}_analysis_v2.2.parquet')
    d0 = d0[d0.prevalent.eq(0)].copy().reset_index(drop=True); d0.id = d0.id.astype(str)
    n = len(d0)
    W.update(db=db, grace=grace, outcome=outcome, ccw=ccw, mi=mi, d0=d0)
    if not point_thetas['A'] and not point_thetas['C']:
        W['ts_sorted'] = pd.read_parquet(
            Path(r"E:\TBI subtype\02_betablocker_TTE\ccw48_v2\cache")/f'{db}_physiology.parquet')
        W['ts_sorted'].id = W['ts_sorted'].id.astype(str)
        W['ts_sorted'] = W['ts_sorted'].sort_values('id', kind='stable').reset_index(drop=True)
        W['ranges'] = {k: (v[0], v[-1]+1) for k, v in W['ts_sorted'].groupby('id', sort=False).indices.items()}
        ts = W['ts_sorted']
        ppA, PA = build_lineA(d0, db, grace, outcome, ccw)
        xcellA, gbA = spline_xcell(ppA, PA)
        earlyA = ccw.eligible_start(d0, grace).to_numpy(int)
        fit_diag = {'poisson_ridge_fallbacks': 0}
        for j in range(M):
            d = completed_draw(d0, db, grace, outcome, SEED+10000+j, mi)
            try:
                a = lineA_estimate(ppA, PA, xcellA, gbA, d, earlyA, fit_diag)
                point_thetas['A'].append(a)
                if j == 0:
                    diag_snapshot['lineA'] = dict(ps_q=a['ps_q'], pct_ps001=a['pct_ps001'],
                                                  ess_ato=a['ess_ato'])
            except Exception as exc:
                fail['A'] += 1
                key = f'point:{type(exc).__name__}'; fail_types['A'][key] = fail_types['A'].get(key, 0)+1
            try:
                c = ccw_estimate(d, ts, db, grace, outcome, ccw, fit_diag)
                point_thetas['C'].append(c)
                if j == 0: diag_snapshot['lineC_point_rd'] = c['rd']
            except Exception as exc:
                fail['C'] += 1
                key = f'point:{type(exc).__name__}'; fail_types['C'][key] = fail_types['C'].get(key, 0)+1
    # bootstrap tasks
    todo = [b for b in range(B) if b not in completed]
    payloads = [(b, db, grace, outcome, db_off, M) for b in todo]
    restarts = 0; done_counter = 0
    while payloads and restarts <= 15:
        try:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                     initargs=(db, grace, outcome)) as pool:
                futures = {pool.submit(task_b, p): p[0] for p in payloads}
                newly = 0
                for fut in as_completed(futures):
                    b_i, out = fut.result()
                    completed[b_i] = out
                    for line in ('A', 'C'):
                        if out[line] is None:
                            fail[line] += 1
                            k = out['errs'].get(line, 'unknown')
                            fail_types[line][k] = fail_types[line].get(k, 0)+1
                    newly += 1; done_counter += 1
                    if newly % 25 == 0:
                        st = dict(completed=completed, point_thetas=point_thetas, fail=fail,
                                  fail_types=fail_types, diagnostics=diag_snapshot,
                                  elapsed0=elapsed0+time.time()-started)
                        tmp = CKPT.with_suffix('.tmp')
                        tmp.write_bytes(pickle.dumps(st, protocol=4)); tmp.replace(CKPT)
                        print(f'progress={len(completed)}/{B} restarts={restarts} '
                              f'elapsed={elapsed0+time.time()-started:.0f}s', flush=True)
            payloads = []
        except Exception as exc:
            restarts += 1
            print(f'[pool-crash] {type(exc).__name__}: {str(exc)[:120]} -> restart {restarts}/15',
                  flush=True)
            st = dict(completed=completed, point_thetas=point_thetas, fail=fail,
                      fail_types=fail_types, diagnostics=diag_snapshot,
                      elapsed0=elapsed0+time.time()-started)
            tmp = CKPT.with_suffix('.tmp')
            tmp.write_bytes(pickle.dumps(st, protocol=4)); tmp.replace(CKPT)
            payloads = [(b, db, grace, outcome, db_off, M) for b in range(B) if b not in completed]
            time.sleep(30)
    # outputs
    boot_thetas = {'A': [], 'C': []}
    for b_i in sorted(completed):
        for line in ('A', 'C'):
            if completed[b_i][line] is not None:
                boot_thetas[line].append(completed[b_i][line])
    res = {'analysis_version': f'ccw48_v3.1_outer_bootstrap_within_mi_MP{workers}_locked_ato_and_ccw_contrast',
           'definitive': bool(B == 1000 and M == 10 and fail['A'] <= .02*B and fail['C'] <= .02*B),
           'generated_utc': datetime.now(timezone.utc).isoformat(),
           'database': db, 'outcome': outcome, 'grace_h': grace,
           'spec': 'STATISTICAL_EXECUTION_SPEC_CCW48_v3.1.md (frozen 2026-08-24) + DEV-3 MP',
           'n': n, 'B_outer': B, 'M_within': M, 'workers': workers,
           'lines': {}, 'failure_counts': fail, 'failure_types': fail_types,
           'diagnostics': diag_snapshot, 'pool_restarts': restarts,
           'seed': SEED, 'elapsed_seconds': float(elapsed0+time.time()-started)}
    for line in ('A', 'C'):
        pts, bts = point_thetas[line], boot_thetas[line]
        if not pts or not bts:
            res['lines'][line] = {'status': 'FAILED', 'n_point_draws': len(pts), 'n_boot': len(bts)}
            continue
        pnt = combine_points(pts)
        blk = {'status': 'ok', 'n_boot': len(bts), 'point': pnt}
        if line == 'A':
            arr_lhr = np.array([np.log(t['hr']) for t in bts])
            blk['hr'] = {'point': pnt['hr'], 'ci_low': float(np.exp(np.percentile(arr_lhr, 2.5))),
                         'ci_high': float(np.exp(np.percentile(arr_lhr, 97.5)))}
            blk['note'] = ('Line A reports HR only (DEV-1): observed-transition structure lacks '
                           'untreated support beyond the grace window.')
        else:
            arr_rd = np.array([t['rd'] for t in bts])
            arr_lrr = np.array([np.log(t['rr']) for t in bts])
            blk['rd'] = {'point': pnt['rd'], 'ci_low': float(np.percentile(arr_rd, 2.5)),
                         'ci_high': float(np.percentile(arr_rd, 97.5))}
            blk['rr'] = {'point': pnt['rr'], 'ci_low': float(np.exp(np.percentile(arr_lrr, 2.5))),
                         'ci_high': float(np.exp(np.percentile(arr_lrr, 97.5)))}
        res['lines'][line] = blk
    stem = f'v31_outerboot_{db}_{outcome}_g{grace}'
    if not (B == 1000 and M == 10): stem += f'_smoke_B{B}_M{M}'
    out = results_dir/f'{stem}.json'
    out.write_text(json.dumps(res, indent=2), encoding='utf-8')
    CKPT.unlink(missing_ok=True)
    print(f'DONE {db} {outcome} g{grace} -> {out.name}')
    for line in ('A', 'C'):
        blk = res['lines'][line]
        if blk.get('status') != 'ok': continue
        msg = f'  line {line}:'
        if 'hr' in blk:
            h = blk['hr']; msg += f" HR={h['point']:.3f} [{h['ci_low']:.3f},{h['ci_high']:.3f}]"
        if 'rd' in blk:
            r = blk['rd']; msg += f" RD={r['point']:.4f} [{r['ci_low']:.4f},{r['ci_high']:.4f}]"
        if 'rr' in blk:
            r = blk['rr']; msg += f" RR={r['point']:.3f} [{r['ci_low']:.3f},{r['ci_high']:.3f}]"
        print(msg)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', required=True); ap.add_argument('--outcome', required=True)
    ap.add_argument('--grace', type=int, default=48)
    ap.add_argument('--B', type=int, default=1000); ap.add_argument('--M', type=int, default=10)
    ap.add_argument('--workers', type=int, default=10)
    a = ap.parse_args(); run(a.db, a.outcome, a.grace, a.B, a.M, a.workers)
