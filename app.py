from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

from src.fingerprint_features import FeatureConfig, extract_feature_vector, preprocess_image
from src.index_storage import load_index


@st.cache_resource
def load_db(index_dir: Path) -> Tuple[np.ndarray, List[str]]:
    return load_index(index_dir)


def retrieve_top_k(
    query_vector: np.ndarray,
    db_features: np.ndarray,
    db_paths: List[str],
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    sims = cosine_similarity(query_vector.reshape(1, -1), db_features).ravel()
    top_idx = np.argsort(-sims)[:top_k]
    return [(db_paths[i], float(sims[i])) for i in top_idx]


st.set_page_config(page_title="Fingerprint Retrieval", layout="wide")
st.title("Fingerprint Image Retrieval (Top-5)")

index_dir = st.sidebar.text_input("Index directory", "index")
threshold = st.sidebar.slider("Unknown threshold", 0.0, 1.0, 0.45, 0.01)
top_k = st.sidebar.slider("Top K", 1, 10, 5, 1)

try:
    db_features, db_paths = load_db(Path(index_dir))
    st.sidebar.success(f"Loaded index with {len(db_paths)} images")
except Exception as exc:
    st.sidebar.error(f"Cannot load index: {exc}")
    st.stop()

uploaded = st.file_uploader("Upload query fingerprint image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
if uploaded is None:
    st.info("Please upload one fingerprint image to start retrieval.")
    st.stop()

file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
query_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
if query_bgr is None:
    st.error("Cannot decode uploaded image.")
    st.stop()

cfg = FeatureConfig()
query_gray = cv2.cvtColor(query_bgr, cv2.COLOR_BGR2GRAY)
query_prep = preprocess_image(query_gray, cfg.image_size)
query_vec = extract_feature_vector(query_gray, cfg)
results = retrieve_top_k(query_vec, db_features, db_paths, top_k=top_k)

col1, col2 = st.columns([1, 2])
with col1:
    st.subheader("Query")
    st.image(query_gray, clamp=True, channels="GRAY")
    st.subheader("Preprocessed")
    st.image(query_prep, clamp=True, channels="GRAY")

with col2:
    st.subheader("Top Matches")
    if results[0][1] < threshold:
        st.warning(
            f"No strong match (top-1 similarity {results[0][1]:.4f} < threshold {threshold:.2f})."
        )
    else:
        st.success(
            f"Likely known fingerprint (top-1 similarity {results[0][1]:.4f} >= threshold {threshold:.2f})."
        )

    for rank, (path, score) in enumerate(results, start=1):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        st.markdown(f"**#{rank}** - `{path}` - similarity: `{score:.4f}`")
        st.image(img, clamp=True, channels="GRAY", width=220)
