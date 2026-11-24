# Notebooks

Open from this repository in Jupyter or VS Code. Install the CPU requirements first. For Colab, mount or upload/extract the entire repository and change into its root before running; the notebook finds the root automatically from the current directory. The scripts contain the only implementation of each algorithm.

1. `phase2/01_baseline_analysis.ipynb`
2. `phase3/01_selective.ipynb` (optional rebuild disabled by default)
3. `phase3/02_calibration_and_routing.ipynb`
4. `phase3/03_inference.ipynb` (archived scores; new GPU inference is a separate optional CLI)
5. `phase3/04_final_evaluation.ipynb`
6. `phase3/05_qualitative_analysis.ipynb`

The equivalent one-command CPU replay is `python scripts/verify_reproduction.py`.
