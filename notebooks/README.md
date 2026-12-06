# Full project notebooks

Run from the extracted repository in Jupyter or VS Code (or mount/extract the repository in Colab and set the working directory to its root). Install `requirements-phase3-cpu.txt` for CPU analysis. Each notebook contains the actual implementation as Python cells, with headings and comments. They do not merely invoke command-line scripts. The scripts remain available for reproducibility.

| Notebook | Purpose | Runtime |
|---|---|---|
| `phase2/01_baseline_analysis.ipynb` | Original baseline comparison, confidence quartiles and complete instance analysis | CPU |
| `phase3/01_selective.ipynb` | Complete morphology detector, alignment, copying and split | CPU + CAMeL Tools + upstream datasets |
| `phase3/02_calibration_and_routing.ipynb` | Pass-1 confidence, full calibration sweep and final route | CPU |
| `phase3/03_inference.ipynb` | Complete GPU inference and original score parsing/reuse | CPU by default; GPU optional |
| `phase3/04_adaptive_evaluation.ipynb` | Adaptive evaluation and instance changes | CPU |
| `phase3/05_four_way_evaluation.ipynb` | Four-way comparison and routing metrics | CPU |
| `phase3/06_routing_ablation.ipynb` | Both confidence-only ablations | CPU |
| `phase3/07_qualitative_analysis.ipynb` | Sample selection, text checks and factor counts | CPU |

For reviewing existing results, the selective inputs and model scores are already supplied. Start with the Phase 2 notebook, then run 03 (leave GPU disabled), 02, 04, 05, 06 and 07. Notebook 01 is the full preprocessing implementation and is needed only for a new rebuild; it validates against the saved inputs. Notebook 03 parses saved scores before notebook 05 consumes them. All generated outputs are saved under `work/`.

The original baseline runner (`scripts/run_baseline.sh`) and the full Python implementations are preserved. The original Phase 2 notebook and all three sets of full-test predictions are included. The original prompt-construction program is not bundled; exact inference requests are included.
