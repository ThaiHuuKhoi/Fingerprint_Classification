# Fingerprint Image Retrieval (Python)

Project scaffold for multimedia database assignment:
- Build index from fingerprint images (>=500 files)
- Retrieve top-5 most similar images for a new query image
- Demo with Streamlit

## 1) Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2) Prepare dataset

Your current dataset folders can be used directly:

- `Dataset/train` (recommended for indexing)
- `Dataset/test` (recommended for query/evaluation)
- `Dataset/enhace_train` (optional extra set)

Supported formats: png, jpg, jpeg, bmp, tif, tiff.

## 3) Build index

```bash
py -3 build_index.py --data-dir Dataset/train --index-dir index
```

Output:
- `index/features.npy`
- `index/paths.json`

## 4) CLI search (top-5)

```bash
py -3 search.py --query Dataset/test/A_f0005_03.png --index-dir index --top-k 5
```

## 5) Evaluate retrieval

Known-query scenario (person exists in database):

```bash
py -3 build_index.py --data-dir Dataset/enhace_train --index-dir index_enhace
py -3 evaluate.py --query-dir Dataset/train --index-dir index_enhace --top-k 5
```

Unknown-query scenario (person not in database):

```bash
py -3 build_index.py --data-dir Dataset/train --index-dir index
py -3 evaluate.py --query-dir Dataset/test --index-dir index --top-k 5
```

Reported metrics:
- Top-1 Accuracy
- Top-5 Accuracy
- Precision@5

Notes:
- `Dataset/train` and `Dataset/test` identities are disjoint in your dataset, so known-match metrics can be near zero in that pairing.
- Use similarity threshold in `search.py`/`app.py` to reject unknown fingerprints.

## 6) Streamlit demo

```bash
py -3 -m streamlit run app.py
```

Upload a query fingerprint and inspect:
- Query image
- Preprocessed image
- Top-k results with cosine similarity

## Notes for report

- Feature extraction currently combines LBP + HOG.
- Unknown identity handling uses a similarity threshold (`--unknown-threshold`).
- You can extend features with minutiae and ridge orientation in `src/fingerprint_features.py`.
- Ready-to-submit Vietnamese report with measured metrics: `REPORT_vi.md`.
