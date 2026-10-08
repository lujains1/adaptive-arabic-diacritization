# Adaptive Arabic Diacritization

This repository contains the reproduction baseline and proposed methods for
adaptive Arabic diacritization during LLM inference on ArabicMMLU.

## Baseline Reproduction

**Model:** Qwen/Qwen3-8B  
**Dataset:** ArabicMMLU  
**Evaluation:** lm-evaluation-harness 0.4.9.1  
**Test set:** 14,455 questions  
**GPU:** NVIDIA A100-SXM4-80GB  

| Condition | Paper Accuracy | Reproduced Accuracy | Difference |
|---|---:|---:|---:|
| Undiacritized | 62.5% | 62.4351% | -0.0649 pp |
| Wild / Natural | 62.4% | 62.4006% | +0.0006 pp |
| Fully Diacritized | 56.6% | 56.4995% | -0.1005 pp |

## Repository Structure

- `scripts/` — experiment scripts
- `metadata/` — model, code, environment, and hardware versions
- `outputs/` — baseline reproduction outputs
- `analysis/` — processed results and baseline comparison
- `proposed/` — fixed-selective and adaptive methods
- `docs/` — experiment and reproduction documentation

## Reproducibility

Paper repository commit:

`4d16ef849a93caf4f0732655a3b533d1c9335067`

Qwen3-8B revision:

`b968826d9c46dd6066d109eabc6255188de91218`