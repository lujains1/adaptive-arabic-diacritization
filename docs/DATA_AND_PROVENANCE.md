# Data and reproducibility provenance

The baseline repository export and the Phase 3 experiment archives supply the original experiment evidence. The executable implementation contains the selected pipeline only. Archived request JSONLs, raw score records, model predictions, split IDs, selective input text and the audited qualitative workbook are retained. Source archive SHA-256 values are recorded in `metadata/source_archive_sha256.json`.

- The selective input was reconstructed from saved preprocessing artifacts and is the frozen input used by the archived inference runs. Its SHA-256 is unchanged. The preprocessing script implements the morphological ambiguity detector, position matching and sequence alignment, with whole-token copying. The optional full regeneration has not been verified against the upstream datasets.
- Calibration uses the saved 650 selective evaluations and the frozen threshold grid. The final threshold is 0.08; the final evaluation is not used for threshold selection.
- Exact prompts, actual choice letters (including nonconsecutive A/B/C/E), constant dummy targets and raw model score records are retained. The original prompt-construction program was not supplied. Offline evaluation uses the true answer keys; Harness dummy accuracy is not the research metric.
- Fixed Selective combines new inference, identical Undiac prompts and reused adaptive predictions according to the original reuse manifest. Source tags are normalized to the manifest convention; scores and predictions are unchanged.
- Full-test Wild/Full per-instance records and raw Undiac baseline sample files were not supplied. The Phase 2 reported tables are distinguished from CPU-recomputed results.
- The qualitative sample uses the original selection masks and seed; the audited annotations are AI-assisted and not independently human-validated.
- The reported analysis is descriptive. Summary exports include accuracy, instance transitions, recovery/harm and routing metrics. Presentation metadata and metric summaries use the final reporting schema; raw evidence remains unchanged.

`metadata/frozen_artifact_sha256.json` verifies the packaged evidence. `docs/CPU_VALIDATION.txt` records the executed CPU replay. Generated outputs go to `work/`. Full GPU inference and upstream dataset regeneration are not covered by that validation.
