"""
ICU Early Warning System - full pipeline runner.
Run from the project root:  python src/main.py
"""
import subprocess, sys, os

STEPS = [
    ("Data simulation",        "data_simulation.py"),
    ("Exploratory analysis",   "eda.py"),
    ("Clustering (Method 1)",  "clustering.py"),
    ("Classification (Method 2)", "classification.py"),
]

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    for title, script in STEPS:
        print("\n" + "="*70 + f"\n>>> {title}\n" + "="*70)
        subprocess.run([sys.executable, os.path.join(here, script)], check=True)
    print("\nPipeline complete. See results/figures and results/tables.")
