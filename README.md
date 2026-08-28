Beta-blocker TBI two-database target trial emulation - code and results archive
============================================================================

Contents
--------
scripts/   15 analysis-pipeline scripts plus figureS2_network.py (Figure S2)
patches/   post-review patch scripts (corrected estimators, calibration,
           positive-control ladder, negative-control SE bootstrap,
           prevalent-user experiment, literature-pipeline null); includes the
           _run_patch12_all.py driver used for the independent re-run
results/   20 JSON result files. Definitive set (outer bootstrap, calibration,
           outcome-blind diagnostics, sequential-trials support) plus the
           post-review re-run outputs used for v4.0: corrected-estimator
           literature replication (step12 *_v40fix), Zhang cohort-rules
           experiment (step12b *_v40fix), prevalent-user experiment (step15),
           patch-16 negative-control SE bootstrap calibration (systematic-error
           component), patch-17 positive-control ladder, and the
           literature-pipeline empirical null (addendum_*).
06_negctrl_panel_sensitivity_85scenarios.csv  machine-readable table of all
           85 panel-robustness scenarios (Table S5 / Figure S1 source)
FigureS2_flip_pairs.csv  pair-level flip table behind Figure S2
checksums_sha256.txt     SHA-256 manifest covering every file above

The scripts run against MIMIC-IV v3.1 and eICU-CRD v2.0 under PhysioNet
credentialed access; no patient-level data are included here.
