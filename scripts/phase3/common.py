"""Paths and frozen experiment settings; no model or dataset is loaded here."""
import json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/phase3"
OUTPUTS = ROOT / "outputs/phase3"
ANALYSIS = ROOT / "analysis/phase3_quantitative"
CONFIG = json.loads((ROOT / "configs/phase3.json").read_text())
WORK = ROOT / "work"
FIELDS = ["Context", "Question"] + [f"Option {i}" for i in range(1, 6)]

def read_csv(path, **kwargs):
    return pd.read_csv(path, dtype={"ID": str}, **kwargs)

def save_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")

def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
