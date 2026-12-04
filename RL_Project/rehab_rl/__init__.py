"""Explainable RL for personalized rehabilitation (KIMORE-based simulation prototype)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
FEATURES_CSV = PROCESSED / "features.csv"
