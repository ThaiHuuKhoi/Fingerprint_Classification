from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Protocol, Tuple

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern


@dataclass
class FeatureConfig:
    image_size: Tuple[int, int] = (256, 256)
    lbp_points: int = 8
    lbp_radius: int = 1
    lbp_bins: int = 10
    hog_orientations: int = 9
    hog_pixels_per_cell: Tuple[int, int] = (16, 16)
    hog_cells_per_block: Tuple[int, int] = (2, 2)


class ImagePreprocessor(Protocol):
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        ...


class FingerprintPreprocessor:
    """Handle only image normalization and enhancement."""

    def __init__(self, image_size: Tuple[int, int]) -> None:
        self.image_size = image_size

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        if image is None:
            raise ValueError("Input image is empty.")

        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        resized = cv2.resize(gray, self.image_size, interpolation=cv2.INTER_AREA)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(resized)
        denoised = cv2.GaussianBlur(enhanced, (3, 3), 0)
        return denoised


class FeatureExtractor(Protocol):
    def extract(self, image: np.ndarray) -> np.ndarray:
        ...


def _extract_lbp_hist(image: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    lbp = local_binary_pattern(
        image,
        P=cfg.lbp_points,
        R=cfg.lbp_radius,
        method="uniform",
    )
    hist, _ = np.histogram(
        lbp.ravel(),
        bins=cfg.lbp_bins,
        range=(0, cfg.lbp_bins),
    )
    hist = hist.astype(np.float32)
    hist /= (hist.sum() + 1e-8)
    return hist


def _extract_hog(image: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    hog_vector = hog(
        image,
        orientations=cfg.hog_orientations,
        pixels_per_cell=cfg.hog_pixels_per_cell,
        cells_per_block=cfg.hog_cells_per_block,
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True,
    )
    return hog_vector.astype(np.float32)


class LBPHOGFeatureExtractor:
    """Extract only fingerprint descriptors (LBP + HOG)."""

    def __init__(self, cfg: FeatureConfig, preprocessor: ImagePreprocessor | None = None) -> None:
        self.cfg = cfg
        self.preprocessor = preprocessor or FingerprintPreprocessor(cfg.image_size)

    def extract(self, image: np.ndarray) -> np.ndarray:
        prep = self.preprocessor.preprocess(image)
        lbp_hist = _extract_lbp_hist(prep, self.cfg)
        hog_vector = _extract_hog(prep, self.cfg)
        vector = np.concatenate([lbp_hist, hog_vector], axis=0)
        norm = np.linalg.norm(vector) + 1e-8
        return (vector / norm).astype(np.float32)


def preprocess_image(image: np.ndarray, image_size: Tuple[int, int]) -> np.ndarray:
    """Backward-compatible helper."""
    return FingerprintPreprocessor(image_size).preprocess(image)


def extract_feature_vector(image: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Backward-compatible helper."""
    return LBPHOGFeatureExtractor(cfg).extract(image)


def load_images_from_dir(data_dir: Path) -> List[Path]:
    patterns = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    all_paths: List[Path] = []
    for pattern in patterns:
        all_paths.extend(data_dir.rglob(pattern))
    all_paths = sorted(set(all_paths))
    return all_paths


def build_feature_matrix(image_paths: Iterable[Path], cfg: FeatureConfig) -> Tuple[np.ndarray, List[str]]:
    extractor = LBPHOGFeatureExtractor(cfg)
    vectors: List[np.ndarray] = []
    valid_paths: List[str] = []

    for path in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        vector = extractor.extract(image)
        vectors.append(vector)
        valid_paths.append(str(path))

    if not vectors:
        raise RuntimeError("No valid images found. Check dataset path and image formats.")

    matrix = np.vstack(vectors).astype(np.float32)
    return matrix, valid_paths
