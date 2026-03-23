from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np


def save_index(index_dir: Path, feature_matrix: np.ndarray, image_paths: List[str]) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "features.npy", feature_matrix)
    with (index_dir / "paths.json").open("w", encoding="utf-8") as f:
        json.dump(image_paths, f, ensure_ascii=False, indent=2)


def load_index(index_dir: Path) -> Tuple[np.ndarray, List[str]]:
    features_path = index_dir / "features.npy"
    paths_path = index_dir / "paths.json"
    if not features_path.exists() or not paths_path.exists():
        raise FileNotFoundError(
            "Index files not found. Run build_index.py first."
        )

    features = np.load(features_path).astype(np.float32)
    with paths_path.open("r", encoding="utf-8") as f:
        image_paths: List[str] = json.load(f)
    return features, image_paths
