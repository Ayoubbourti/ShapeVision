"""Reconstruit tout : index → évaluation → comparaison prétraitements → notebooks → rapport.

Usage : python scripts/run_all.py [--skip-notebooks] [--skip-report]
Prérequis : pip install -r requirements-dev.txt
"""
import argparse
import subprocess
import sys
from pathlib import Path

S = Path(__file__).resolve().parent


def run(*args: str) -> None:
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-notebooks", action="store_true")
    ap.add_argument("--skip-report", action="store_true")
    a = ap.parse_args()
    run(str(S / "inspect_dataset.py"))
    run(str(S / "make_dataset_figures.py"))
    run(str(S / "build_index.py"))
    run(str(S / "evaluate.py"))
    run(str(S / "compare_preprocessing.py"))
    if not a.skip_notebooks:
        run(str(S / "make_notebooks.py"), "--execute")
    if not a.skip_report:
        run(str(S / "make_report.py"))


if __name__ == "__main__":
    main()
