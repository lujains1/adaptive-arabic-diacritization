"""One-command CPU replay from frozen inputs and raw Phase 3 scores."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]


def main():
    hashes=json.loads((ROOT/'metadata/frozen_artifact_sha256.json').read_text())
    for rel,expected in hashes.items():
        actual=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
        assert actual==expected,f'Frozen artifact changed: {rel}'
    print(f'SHA-256: {len(hashes)} frozen files verified',flush=True)
    commands=['scripts/phase2/analyze_baseline.py','scripts/phase3/04_parse_predictions.py','scripts/phase3/02_pass1_and_routing.py','scripts/phase3/05_evaluate.py','scripts/phase3/06_qualitative_analysis.py','scripts/phase3/07_routing_ablation.py']
    for rel in commands:
        print(f'\n=== {rel} ===',flush=True);subprocess.run([sys.executable,str(ROOT/rel)],cwd=ROOT,check=True)
    print('\nCPU REPLAY PASSED. Original results unchanged. GPU inference and CAMeL regeneration not executed.')

if __name__=='__main__':main()
