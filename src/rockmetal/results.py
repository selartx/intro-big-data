"""Saving results to disk: tables as CSV, key numbers in a single JSON summary.

outputs/
    figures/       PNG charts (written by plots.py)
    tables/        result tables (CSV)
    interactive/   dashboard and network HTML pages
    results.json   key numbers, section by section
"""
import datetime
import json

import numpy as np

from . import config as C

_summary = {}


def _clean(v):
    """Convert numpy numbers and similar values into JSON-serialisable ones."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), 6)
    return v


def save_table(df, name, index=False):
    """Save a table as outputs/tables/<name>.csv and return the same table."""
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLE_DIR / f"{name}.csv", index=index, encoding="utf-8")
    return df


def record(section, **values):
    """Add a section's key numbers to outputs/results.json (the file is rewritten on every call)."""
    _summary.setdefault(section, {}).update(_clean(values))
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {"updated": datetime.datetime.now().isoformat(timespec="seconds"), **_summary}
    with open(C.SUMMARY, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
