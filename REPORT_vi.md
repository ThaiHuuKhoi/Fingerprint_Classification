# BAO CAO DE TAI: HE CSDL LUU TRU VA TIM KIEM ANH VAN TAY

## 1) Bo du lieu anh van tay

- Thu muc du lieu:
  - `Dataset/train`
  - `Dataset/test`
  - `Dataset/enhace_train`
- Dinh dang anh ho tro: `png, jpg, jpeg, bmp, tif, tiff`.

Kiem tra nhanh bo `train`:
- So anh: `3500` (dat yeu cau >= 500).
- Kich thuoc: dong nhat `512x512`.
- Ti le khung hinh: dong nhat `1.0`.

Nhan xet:
- Bo du lieu dat dieu kien so luong va tinh dong nhat kich thuoc/ti le.
- Ten file theo mau `A_sxxxx_yy.png`, trong do `sxxxx` duoc su dung lam identity.

## 2) Bo thuoc tinh nhan dien anh van tay

He thong su dung dac trung ket hop:
- **LBP (Local Binary Pattern)**:
  - Cau hinh: `P=8, R=1, method=uniform`.
  - Tao histogram `10 bins` va chuan hoa.
  - Gia tri thong tin: texture vi mo cua ridge/valley.
- **HOG (Histogram of Oriented Gradients)**:
  - Cau hinh: `orientations=9`, `pixels_per_cell=(16,16)`, `cells_per_block=(2,2)`.
  - Gia tri thong tin: huong bien va hinh thai duong van.

Tien xu ly truoc trich rut:
- Chuyen anh xam.
- Resize ve `256x256`.
- Tang tuong phan CLAHE.
- Loc nhieu Gaussian blur.

Nguyen tac trich rut:
- Dac trung phai ben vung voi thay doi sang-toi va nhieu nhe.
- Ket hop texture cuc bo (LBP) + huong hinh dang (HOG).
- Chuan hoa L2 vector de so sanh bang cosine similarity.

## 3) He thong tim kiem top-5

### a) So do khoi va quy trinh

```mermaid
flowchart LR
    A[Dataset train] --> B[Tien xu ly + Trich dac trung]
    B --> C[Luu CSDL dac trung: features.npy + paths.json]
    D[Anh query moi] --> E[Tien xu ly + Trich vector query]
    C --> F[Tinh cosine similarity]
    E --> F
    F --> G[Sap xep giam dan]
    G --> H[Tra ve top-5 ket qua]
    H --> I[Ket luan known/unknown theo threshold]
```

Quy trinh:
1. Dung `build_index.py` de tao chi muc dac trung tu tap train.
2. Dung `search.py`/`app.py` de nhan anh query.
3. Trich vector query bang cung bo thuoc tinh.
4. Tinh do tuong dong voi toan bo CSDL, lay 5 anh cao diem nhat.
5. So top-1 voi nguong de phat hien van tay la/unknown.

### b) Trich rut, luu tru, su dung thuoc tinh va ket qua trung gian

- Trich rut: `src/fingerprint_features.py`.
- Luu tru:
  - `index/features.npy` (ma tran `N x D`).
  - `index/paths.json` (duong dan anh theo dong bo voi ma tran).
- Tim kiem:
  - Doc index.
  - Trich vector query.
  - Tinh cosine similarity.
  - Sap xep, lay top-k.

Ket qua trung gian co the trinh bay khi demo:
- Anh query goc.
- Anh query sau tien xu ly.
- Top-5 duong dan + diem similarity.
- Ket qua known/unknown theo threshold.

## 4) Demo va danh gia

Lenh da su dung:

```bash
py -3 build_index.py --data-dir Dataset/train --index-dir index
py -3 build_index.py --data-dir Dataset/enhace_train --index-dir index_enhace
py -3 evaluate.py --query-dir Dataset/test --index-dir index --top-k 5
py -3 evaluate.py --query-dir Dataset/train --index-dir index_enhace --top-k 5
```

Ket qua danh gia:

1) **Unknown-query scenario** (`Dataset/test` vs `index`):
- Queries used: `500`
- Top-1 Accuracy: `0.0000`
- Top-5 Accuracy: `0.0000`
- Precision@5: `0.0000`

2) **Known-query scenario** (`Dataset/train` vs `index_enhace`):
- Queries used: `3500`
- Top-1 Accuracy: `0.8846`
- Top-5 Accuracy: `0.9577`
- Precision@5: `0.1915`

Nhan xet:
- Bo test khong giao identity voi bo train nen chi so unknown bang 0 la hop ly.
- O kich ban known, he thong dat Top-5 cao (`95.77%`), phu hop muc tieu tim kiem top-5.
- Co the nang cao Precision@5 bang cach them dac trung minutiae va toi uu threshold.
