# When to Diacritize?

**Adaptive Two-Pass Inference for LLMs on Arabic Multiple-Choice QA**

This repository reproduces Qwen3-8B on ArabicMMLU and investigates whether selective Arabic diacritization should be applied adaptively rather than to every question. It includes the baseline experiment, the selective diacritization pipeline, frozen calibration and inference inputs, original model outputs, and quantitative and qualitative analyses.

## Research question and method

Can an automatically detectable morphological-ambiguity signal, combined with uncertainty in the undiacritized prediction, identify questions that benefit from selective diacritization?

1. **Pass 1:** use the original Undiac Harness answer-letter log-likelihoods. Compute softmax over the actual available answer options; the confidence signal is the difference between the two largest probabilities.
2. **Morphological ambiguity detection:** use CAMeL Tools (`calima-msa-r13`, no backoff) to find content-word candidates with different `(lex, POS)` analyses and distinct diacritized forms after the original approximate final-mark filter. Align Undiac and Full and copy whole matching Full tokens. Fields with unequal token counts are aligned by sequence matching. An item is eligible when at least one token is copied.
3. **Calibration:** evaluate all 2,168 calibration questions using the original 650 selective evaluations, which cover every triggered question for the final rounded threshold grid. Maximize adaptive accuracy; use the lowest threshold to break ties. The selected threshold is **0.08**.
4. **Pass 2:** on the 12,287 final questions, apply selective diacritization iff `Top2_Margin < 0.08 and eligible == 1`. Use Pass-2 prediction whenever routed, otherwise retain Pass 1.
5. **Fixed Selective:** compare with selective input on every final question. The original run evaluates 11,234 new prompts and reuses 622 adaptive predictions and 431 exactly identical Undiac prompts.

The frozen selective input was reconstructed from saved preprocessing artifacts and is the input used in the inference runs. Whole-token copying permits orthographic substitutions; therefore its effects cannot all be attributed to diacritics alone.

## Results

### Phase 2 — baseline reproduction (14,455 questions)

Model: `Qwen/Qwen3-8B` · LM Evaluation Harness 0.4.9.1 · NVIDIA A100-SXM4-80GB.

| Condition | Published accuracy | Reproduced accuracy |
|---|---:|---:|
| Undiac | 62.5% | 62.4351% |
| Wild | 62.4% | 62.4006% |
| Full | 56.6% | 56.4995% |

### Phase 3 — final evaluation (12,287 questions)

| Condition | Correct | Accuracy |
|---|---:|---:|
| Undiac | 7,643 | 62.2040% |
| Full | 6,906 | 56.2057% |
| Fixed Selective | 7,401 | 60.2344% |
| **Adaptive Selective** | **7,651** | **62.2691%** |

- Adaptive triggers 622 questions (5.0623%); 113 recovered, 105 harmed, net +8.
- Fixed Selective: 614 recovered, 856 harmed; net −242.
- Routing (benefit = Undiac incorrect → Fixed correct): precision 18.17%, recall 18.40%, F1 18.28%; 501 missed beneficial instances.
- The numerical gain over Undiac is +0.06511 percentage points. Results are descriptive; no inferential claim of improvement or equivalence is made.
- Qualitative sample: 30 selected instances (6 per outcome category); overlapping factor annotations yield 14 incorrect diacritization, 4 potential knowledge limitations, and 28 contextually irrelevant ambiguity cases.

See [quantitative results](analysis/phase3_quantitative/) and [qualitative cases (CSV)](analysis/Qualitative_Error_Analysis_30_Cases.csv).

### Routing ablation (same Selective inputs)

| Strategy | Triggered | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|---:|---:|
| Confidence-only (Same Threshold) | 635 | 62.2691 | 17.80 | 18.40 | 18.09 |
| Confidence-only (Same Budget) | 622 | 62.2609 | 17.85 | 18.08 | 17.96 |
| Adaptive Selective (Ours) | 622 | 62.2691 | 18.17 | 18.40 | 18.28 |

Both ablations reuse the original frozen Selective predictions. The same-budget comparison selects the 622 lowest-margin questions irrespective of eligibility. These are retrospective comparisons, not measured runtime. The extra condition excludes 13 unchanged inputs at the same threshold and yields one additional correct answer at the same budget.

## Repository structure

```text
analysis/
  baseline_comparison/       Original baseline summary + verified confidence quartiles
  phase3_quantitative/       Calibration, adaptive and four-way results
  Qualitative_Error_Analysis_30_Cases.csv  Original and selective text, predictions and factor annotations
configs/                     Frozen settings and original Harness task templates
data/phase3/                 Frozen input CSVs, label-free inference requests, offline gold
metadata/                    Split IDs, environment, revision and SHA-256 records
notebooks/                   Full implementation in ordered, readable notebooks
outputs/baseline/            Original baseline logs, aggregate results and 120 raw sample files
outputs/phase3/              Original calibration, adaptive and fixed scores and predictions
reports/                     Final paper PDF as supplied
scripts/                     Full baseline and Phase 2/3 implementations
docs/                        Execution details, provenance and validation notes
```

## Quick start — reproduce the saved results on CPU

From the repository root (Python 3.10/3.11 recommended):

```bash
python -m pip install -r requirements-phase3-cpu.txt
python scripts/verify_reproduction.py
```

This verifies hashes, recomputes the baseline summary, confidence quartiles, instance transitions and benefit-by-confidence tables from all 43,365 baseline records, parses all 12,506 original Phase 3 score records, checks all 14,455 Pass-1 margins, repeats calibration, rebuilds the 622-item routing plan, recomputes the four-way results and instance-level transitions, checks the 30-case qualitative sample and its annotations, and recomputes both confidence-only ablations. No GPU, Hugging Face download, or API key is required. Recomputed outputs go to ignored `work/`; the archived results are never overwritten.

For interactive execution, open `notebooks/` in numerical order. The notebooks contain the full algorithmic code and analysis cells, not subprocess wrappers. The script implementations remain available for command-line reproduction. For a new inference run or a rebuild of the selective input, see [Reproduction guide](docs/REPRODUCIBILITY.md). These optional paths require the original datasets or a compatible GPU environment.

## Reproducibility boundaries and limitations

- Model revision: `b968826d9c46dd6066d109eabc6255188de91218`; original paper repository commit: `4d16ef849a93caf4f0732655a3b533d1c9335067`. Original Phase 3 tasks use `lm-eval==0.4.9.1`, `transformers==4.57.6`, BF16, batch size 1 and zero-shot scoring of answer-letter continuations. The original baseline command and environment records are preserved.
- All 120 original baseline sample logs (40 per condition) and the original Phase 2 notebook are included. The notebook uses repository-relative paths, with its analysis code preserved.
- The original pre-inference prompt-construction program was not included. The exact requests it produced are preserved byte-for-byte, with request checksums and descriptive metadata. Thus the inference inputs can be replayed without reconstructing or guessing the original prompt template.
- The CPU replay was executed on the final rounded calibration grid, including the routing ablation. Full GPU inference and regeneration from CAMeL Tools/Hugging Face were not executed during repository cleanup. Regeneration checks against the frozen input before it can be used. Dataset revisions and some dependency versions were not captured; exact fresh-run equivalence is not guaranteed.
- The final split is disjoint from calibration but the source test set had previously been explored during Phase 2. Low confidence and morphological ambiguity are proxies, not direct estimators of diacritization benefit. The routing ablation isolates the eligibility flag in the routing decision, not the independent contribution of morphological ambiguity detection to Selective construction.
- Dataset-derived text, including copied prompts and raw samples, is included in this **private** research package. Verify the upstream dataset permissions before public release. No model weights or caches are included.

## Reference

Inoue, G., Alhafni, B., Habash, N., & Baldwin, T. (2026). *Do Diacritics Matter? Evaluating the Impact of Arabic Diacritics on Tokenization and LLM Benchmarks.* Findings of EACL 2026. https://aclanthology.org/2026.findings-eacl.22/

The Phase 2 results are recomputed directly from the original sample logs; see [Phase 2 evidence](analysis/baseline_comparison/README.md).
