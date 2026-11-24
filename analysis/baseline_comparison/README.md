# Phase 2 evidence

- `baseline_comparison.csv` is the original reproduction table from GitHub.
- `undiac_confidence_quartiles.csv` is independently recomputed from all 14,455 saved Undiac scores.
- `phase2_reported_instance_transitions.csv` and `phase2_reported_full_benefit_by_quartile.csv` are transcribed from the submitted `NLP_project_phase2.pdf`, Table 3 (p. 3) and Table 4 (p. 4). They are reported historical results, not a new per-instance replay. Counts are consistent with the aggregate baseline and quartile totals. Full-test Wild and Full per-item prediction files were not supplied, so the exact transitions cannot be independently regenerated from this package alone.

The optional `scripts/phase2/analyze_baseline.py --wild ... --full ...` reconstructs these analyses when complete aligned input tables are available. The final-only Full predictions cannot be used for this purpose.
