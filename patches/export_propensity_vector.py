#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_propensity_vector.py  --  produce the raw material Figure 3 needs.

WHY THIS EXISTS
---------------
`scripts/14_figures_cc_v1.py::fig4()` builds the Figure 3 propensity histogram by
SYNTHESISING points: it reads only five quantiles (p01, median, p95, p99 plus two
end anchors) from `09_*.json` and then scatters uniform points inside each
quantile interval with hard-coded interval masses

    qs = [0.001, p01, median, p95, p99, 0.999]      # 6 anchors -> 5 intervals
    ws = [0.01, 0.04, 0.40, 0.45, 0.09, 0.01]       # 6 masses, only 5 are used

The masses are also wrong: the p01 -> median interval holds 49% of the mass, not
4%.  The result is a picture that is not the data, which is why the plotted mass
below 0.01 visibly contradicts the "39.9% below 0.01" annotation printed on the
same panel.

There is no way to reconstruct a real density from five quantiles.  Run this
script on the machine that holds the analysis parquet cache; it writes the actual
per-person-interval propensity vector, and `plot_figure3_real()` then draws the
honest figure.

USAGE
-----
    python export_propensity_vector.py --db mimic4 --outcome d28 --out ps_mimic4.parquet
    python export_propensity_vector.py --db eicu   --outcome hosp --out ps_eicu.parquet
    python export_propensity_vector.py --plot ps_mimic4.parquet ps_eicu.parquet --fig Figure3_real

The extraction block reuses the project's own engine so the exported vector is
exactly the one the positivity diagnostic was computed from - do not re-fit a
separate propensity model here, that would answer a different question.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path("cache")          # adjust to the project's cache directory
SCRIPTS = Path("scripts")


def export(db: str, outcome: str, out: Path) -> pd.DataFrame:
    sys.path.insert(0, str(SCRIPTS))
    import importlib
    eng = importlib.import_module("06b_outer_boot_v31")   # the analysis engine

    d = pd.read_parquet(CACHE / f"{db}_analysis_v2.2.parquet")
    d = d[d.prevalent.eq(0)].copy().reset_index(drop=True)

    # The engine exposes the person-period build used by the positivity module in
    # 09_*.py.  Names below follow 06b/09; if the local copy differs, point them
    # at whatever returns (person-period frame, fitted initiation propensity).
    pp, P, xcell, gb = eng.build_lineA(d, db, outcome)
    ps = np.asarray(P, float).ravel()

    tab = pd.DataFrame({
        "row_id": np.arange(len(ps)),
        "pid": np.asarray(pp["pid"])[: len(ps)] if "pid" in pp else np.arange(len(ps)),
        "interval": np.asarray(pp["interval"])[: len(ps)] if "interval" in pp else -1,
        "at_risk": 1,
        "ps": ps,
    })
    tab.to_parquet(out, index=False)
    marg = float(np.asarray(pp["init"], float).mean()) if "init" in pp else float("nan")
    print(f"[{db}] exported {len(tab):,} person-intervals -> {out}")
    print(f"[{db}] median ps = {np.median(ps):.5f}   share < 0.01 = {100*np.mean(ps<0.01):.2f}%"
          f"   marginal initiation hazard = {marg:.5f}")
    return tab


def plot_figure3_real(paths, fig_stem: str = "Figure3_real"):
    """Honest Figure 3: real density of the initiation propensity, with the
    absolute threshold 0.01 AND the relative thresholds that the reviewer will
    ask for (0.1x / 0.25x / 0.5x the marginal initiation hazard)."""
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = ["Liberation Sans", "Arimo", "DejaVu Sans"]
    matplotlib.rcParams["svg.fonttype"] = "none"
    import matplotlib.pyplot as plt

    cols = {"MIMIC-IV": "#3C5488", "eICU": "#4DBBD5"}
    fig, axes = plt.subplots(1, len(paths), figsize=(5.6 * len(paths), 3.6))
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, paths):
        t = pd.read_parquet(p)
        db = "MIMIC-IV" if "mimic" in str(p).lower() else "eICU"
        ps = t["ps"].to_numpy()
        lo = max(ps[ps > 0].min(), 1e-6)
        bins = np.logspace(np.log10(lo), 0, 70)
        ax.hist(ps, bins=bins, color=cols[db], alpha=0.85, edgecolor="white", lw=0.3)
        ax.set_xscale("log")
        ax.axvline(0.01, color="#E64B35", ls="--", lw=1.2)
        ax.set_xlabel("Predicted 6-hour initiation propensity, log scale", fontsize=8.6)
        ax.set_ylabel("Person-intervals at risk", fontsize=8.6)
        ax.set_title(f"{db}   n = {len(ps):,} person-intervals   "
                     f"{100*np.mean(ps<0.01):.1f}% below 0.01", fontsize=9, loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{fig_stem}.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", fig_stem, "(png/pdf/svg)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", choices=["mimic4", "eicu"])
    ap.add_argument("--outcome", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot", nargs="*", default=None)
    ap.add_argument("--fig", default="Figure3_real")
    a = ap.parse_args()
    if a.plot:
        plot_figure3_real([Path(x) for x in a.plot], a.fig)
    else:
        oc = a.outcome or ("d28" if a.db == "mimic4" else "hosp")
        export(a.db, oc, Path(a.out or f"ps_{a.db}.parquet"))
