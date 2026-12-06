# Reproduction guide

Run from the repository root. The frozen evidence is read-only by convention; all new generated files go under `work/`.

## A. CPU replay (recommended for reviewing the submitted project)

```bash
python -m pip install -r requirements-phase3-cpu.txt
python scripts/verify_reproduction.py
```

Individual stages, if desired:

```bash
python scripts/phase2/analyze_baseline.py
python scripts/phase3/04_parse_predictions.py all
python scripts/phase3/02_pass1_and_routing.py
python scripts/phase3/05_evaluate.py
python scripts/phase3/06_qualitative_analysis.py
python scripts/phase3/07_routing_ablation.py
```

`04` runs before `02` in replay because the calibration sweep consumes the already-produced calibration Pass-2 predictions. `02` verifies the archived 650 calibration requests, every original Pass-1 score and final route. The calibration grid covers 0 to 0.50 as specified in `configs/phase3.json`; the 650-query sample is larger than the largest threshold subset. At tau 0.08 there are 102 routed calibration items; accuracy is 63.929889%. The final rounded grid omits the earlier non-rounded candidate. In the original sweep that candidate tied in accuracy but routed 195 questions, so the selected threshold was already 0.08. The historical archive is unchanged. Final labels never select tau.

## B. Optional: regenerate the selective input from upstream datasets

Use a separate preprocessing environment compatible with CAMeL Tools 1.6.0:

```bash
python -m pip install -r requirements-phase3-preprocessing.txt
camel_data -i morphology-db-msa-r13
python scripts/phase3/01_build_selective.py
```

The source notebook used `go-inoue/ArabicMMLU_undiac` and `go-inoue/ArabicMMLU_full`, config `All`, split `test`. The script applies the morphological ambiguity detector and token alignment policy in one pass. It checks the seed-42 split, counts (103,851 candidates; 102,792 copies; 13,950 eligible), gold keys and every serialized field against the frozen selective input. If the assertion fails, do **not** replace the archived file or report that the rebuild reproduced the selective input. The upstream dataset revision was not captured; the archived input is authoritative. This optional path was not run in the CPU validation.

## C. Optional: fresh GPU inference

Use a Linux/RunPod environment with CUDA, a compatible PyTorch installation, and an 80 GB BF16-capable GPU. The baseline and Phase 3 environments are separate. For Phase 3:

```bash
python -m pip install -r requirements-phase3-cpu.txt -r requirements-phase3-gpu.txt
python scripts/phase3/03_run_inference.py calibration smoke
python scripts/phase3/03_run_inference.py calibration full
python scripts/phase3/03_run_inference.py adaptive_selective smoke
python scripts/phase3/03_run_inference.py adaptive_selective full
python scripts/phase3/03_run_inference.py fixed_selective smoke
python scripts/phase3/03_run_inference.py fixed_selective full
```

Run each full stage only after its smoke succeeds. The task YAML is identical to the supplied template except for substitution of its absolute JSONL location. Inference consumes exactly the archived label-free prompts (constant dummy targets), never `data/phase3/offline/`. Do not report Harness dummy accuracy. No generation, chat template, scoring-rule change, or new calibration policy is introduced. If using a local checkpoint, pass `--local-model /path/to/exact/snapshot` only after verifying the pinned revision. `--run-name` can create a new non-overwriting run directory.

Fresh results are in `work/gpu/reproduction/<stage>/full/outputs/`. On Linux, parse these into a separate directory:

```bash
python scripts/phase3/04_parse_predictions.py calibration --samples "$(find work/gpu/reproduction/calibration/full/outputs -name 'samples_*.jsonl' -print -quit)" --output work/fresh_predictions
python scripts/phase3/04_parse_predictions.py adaptive_selective --samples "$(find work/gpu/reproduction/adaptive_selective/full/outputs -name 'samples_*.jsonl' -print -quit)" --output work/fresh_predictions
python scripts/phase3/04_parse_predictions.py fixed_selective --samples "$(find work/gpu/reproduction/fixed_selective/full/outputs -name 'samples_*.jsonl' -print -quit)" --output work/fresh_predictions --adaptive-predictions work/fresh_predictions/adaptive_selective/ArabicMMLU_final_pass2_predictions.csv
python scripts/phase3/05_evaluate.py --predictions work/fresh_predictions --output work/fresh_evaluation --fresh
```

The fresh selective replay reuses the archived Undiac/Full baseline and the same fixed route/reuse manifest. It is not a fresh baseline rerun. The 431 identical-input rows reuse archived Undiac predictions. Fresh calibration predictions may differ due to hardware/dependencies; the final threshold is frozen and must not be reselected from final outcomes. Compare fresh predictions with the archived CSVs separately. The GPU path was statically checked but not executed in the CPU validation.

## D. Original baseline reproduction

`env.sh`, `scripts/run_baseline.sh`, the baseline aggregate results, logs, and original metadata are preserved. The original runner expects:

- repository at `/workspace/adaptive-diacritization`;
- upstream paper code at `/root/do_diacritics_matter` checked out at `metadata/paper_repo_commit.txt`;
- virtual environment `/root/adaptive-diacritization-env` with the original dependencies;
- local Qwen checkpoint at the path specified in the script.

Install dependencies using `metadata/requirements_original.txt` and consult `metadata/package_versions_baseline_2026-10-08.txt` for the recorded environment. Run baseline commands in a **separate copy** of the repo to protect original outputs:

```bash
bash scripts/run_baseline.sh undiac
bash scripts/run_baseline.sh wild
bash scripts/run_baseline.sh full
```

The original baseline sample logs are now bundled for all three conditions. To reproduce the entire Phase 2 analysis on CPU, run the original notebook `notebooks/phase2/01_baseline_analysis.ipynb` or:

```bash
python scripts/phase2/analyze_baseline.py
```

The code reads the original 120 sample logs, checks ID alignment and computes accuracy, confidence quartiles, prediction transitions and benefit-by-confidence tables. No new inference is needed. The generated tables are written to `work/phase2/`.

## E. Qualitative analysis

`06_qualitative_analysis.py` samples six instances per outcome using the original group masks and `random_state=42`. It checks exact IDs, order, predictions, margins, subject and the selective input text using `analysis/Qualitative_Error_Analysis_30_Cases.csv`. Undiac text is preserved from the original case export; this CPU path does not independently retrieve the original Undiac corpus. Category counts are recomputed from the preserved factor labels in the CSV. Categories overlap. Interpret the counts descriptively, without inferring causality or prevalence across ArabicMMLU.

## F. Routing ablation

`07_routing_ablation.py` uses the evaluated per-question predictions from `work/evaluation/`, with no additional model calls. Same Threshold uses the original threshold without eligibility; Same Budget selects the lowest 622 margins without eligibility. The ablation changes only routing, not selective input construction.
