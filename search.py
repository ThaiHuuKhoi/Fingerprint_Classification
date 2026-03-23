from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.fingerprint_features import FeatureConfig, extract_feature_vector
from src.index_storage import load_index


def retrieve_top_k(
    query_vector: np.ndarray,
    db_features: np.ndarray,
    db_paths: List[str],
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    sims = cosine_similarity(query_vector.reshape(1, -1), db_features).ravel()
    top_idx = np.argsort(-sims)[:top_k]
    return [(db_paths[i], float(sims[i])) for i in top_idx]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search top-k similar fingerprint images."
    )
    parser.add_argument("--query", type=Path, required=True, help="Query image path.")
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("index"),
        help="Folder that stores index files.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of results.")
    parser.add_argument(
        "--unknown-threshold",
        type=float,
        default=0.45,
        help="If top-1 score is below threshold, mark as unknown.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    db_features, db_paths = load_index(args.index_dir)
    query_image = cv2.imread(str(args.query), cv2.IMREAD_GRAYSCALE)
    if query_image is None:
        raise FileNotFoundError(f"Cannot read query image: {args.query}")

    cfg = FeatureConfig()
    query_vector = extract_feature_vector(query_image, cfg)
    results = retrieve_top_k(query_vector, db_features, db_paths, top_k=args.top_k)

    if results[0][1] < args.unknown_threshold:
        print(
            f"No strong match found. Top-1 similarity={results[0][1]:.4f} "
            f"(threshold={args.unknown_threshold:.4f})"
        )
    else:
        print(
            f"Likely known fingerprint. Top-1 similarity={results[0][1]:.4f} "
            f"(threshold={args.unknown_threshold:.4f})"
        )

    print("Top results:")
    for i, (path, score) in enumerate(results, start=1):
        print(f"{i}. {path} | similarity={score:.4f}")


if __name__ == "__main__":
    main()
