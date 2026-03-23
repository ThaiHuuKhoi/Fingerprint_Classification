from __future__ import annotations

import argparse
from pathlib import Path

from src.fingerprint_features import (
    FeatureConfig,
    build_feature_matrix,
    load_images_from_dir,
)
from src.index_storage import save_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build fingerprint feature index from image dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed"),
        help="Folder containing fingerprint images.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("index"),
        help="Folder to store index files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = FeatureConfig()
    image_paths = load_images_from_dir(args.data_dir)
    if len(image_paths) < 500:
        print(
            f"Warning: only {len(image_paths)} images found. "
            "The assignment requires at least 500 files."
        )
    matrix, valid_paths = build_feature_matrix(image_paths, cfg)
    save_index(args.index_dir, matrix, valid_paths)
    print(f"Indexed {len(valid_paths)} images.")
    print(f"Feature dimension: {matrix.shape[1]}")
    # Avoid UnicodeEncodeError on some Windows terminal code pages.
    print(f"Saved index to: {args.index_dir}")


if __name__ == "__main__":
    main()
