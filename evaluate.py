from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.fingerprint_features import FeatureConfig, extract_feature_vector, load_images_from_dir
from src.index_storage import load_index


def get_identity_from_filename(path: str) -> str:
    """Extract identity token from filenames like A_s0548_01.png -> s0548."""
    name = Path(path).stem
    parts = name.split("_")
    if len(parts) >= 2:
        return parts[1].lower()
    return name.lower()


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
        description="Evaluate fingerprint retrieval with Top-1/Top-5/Precision@5."
    )
    parser.add_argument(
        "--query-dir",
        type=Path,
        default=Path("Dataset/test"),
        help="Directory of query images.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("index"),
        help="Directory that stores retrieval index.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="K for retrieval metrics.",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=0,
        help="Limit number of query images (0 means use all).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = FeatureConfig()
    db_features, db_paths = load_index(args.index_dir)
    query_paths = load_images_from_dir(args.query_dir)

    if args.max_queries > 0:
        query_paths = query_paths[: args.max_queries]

    if not query_paths:
        raise RuntimeError(f"No query images found in: {args.query_dir}")

    top1_correct = 0
    topk_correct = 0
    precision_sum = 0.0
    skipped = 0

    for query_path in query_paths:
        query_img = cv2.imread(str(query_path), cv2.IMREAD_GRAYSCALE)
        if query_img is None:
            skipped += 1
            continue

        qvec = extract_feature_vector(query_img, cfg)
        results = retrieve_top_k(qvec, db_features, db_paths, top_k=args.top_k)

        q_id = get_identity_from_filename(str(query_path))
        r_ids = [get_identity_from_filename(path) for path, _ in results]

        if r_ids and r_ids[0] == q_id:
            top1_correct += 1
        if q_id in r_ids:
            topk_correct += 1

        relevant_count = sum(1 for rid in r_ids if rid == q_id)
        precision_sum += relevant_count / max(args.top_k, 1)

    total = len(query_paths) - skipped
    if total <= 0:
        raise RuntimeError("All query images were unreadable.")

    top1 = top1_correct / total
    topk = topk_correct / total
    p_at_k = precision_sum / total

    print("=== Retrieval Evaluation ===")
    print(f"Index dir      : {args.index_dir}")
    print(f"Query dir      : {args.query_dir}")
    print(f"Queries used   : {total} (skipped: {skipped})")
    print(f"Top-1 Accuracy : {top1:.4f}")
    print(f"Top-{args.top_k} Accuracy : {topk:.4f}")
    print(f"Precision@{args.top_k}: {p_at_k:.4f}")


if __name__ == "__main__":
    main()
