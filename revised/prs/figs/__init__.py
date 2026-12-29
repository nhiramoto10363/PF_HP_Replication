"""Shared locations for analysis of a single set of runs."""
from pathlib import Path
from os import environ

ROOT = Path(__file__).resolve().parents[2]
RES = Path(environ.get("PRS_RESULTS", ROOT / "prs" / "results"))
OUT = ROOT / "output" / ("reference" if "PRS_RESULTS" in environ else "rerun")
