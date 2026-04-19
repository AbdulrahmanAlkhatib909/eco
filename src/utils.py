from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any
import numpy as np

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def save_json(path: str | Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def apply_capping(X,fences):
    X =X.copy()
    for col, (low,high) in fences.items():
        if col in X.columns:
            X[col] = np.clip(X[col], low, high)
    return X