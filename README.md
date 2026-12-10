# CS336-AIC-2024 — Hệ thống truy vấn video tương tác HCMAI24

Hệ thống tìm kiếm cảnh trong kho ~225 giờ video (726 video `L01`–`L24`, **427.601 keyframe**) cho bài toán HCMAI24 / CS336: hỗ trợ mô tả tiếng Việt (tự động dịch Việt→Anh), mô tả tách ô thuộc tính, lọc chữ trên màn hình (OCR), tìm bằng ảnh hoặc clip video (VKIS có căn thời gian), cộng tác cả đội qua **Bảng nhóm dùng chung**, xem lại video đúng thời điểm và nộp trực tiếp lên **DRES**.

---

## Kiến trúc tổng thể

```
video .mp4 (Google Drive)
   │
   ▼  keyframe_extraction_colab.ipynb (Colab GPU: ffmpeg + lọc trùng ViT-B-32)
Batch1/, Batch2/
   ├── keyframes/<vid>.tar
   ├── map-keyframes/<vid>.csv
   └── features-vit-b-32/<vid>.npy
   │
   ├──────────────────────────► kaggle_embed_ocr.ipynb (Kaggle GPU T4×2)
   │                            (hoặc search_baseline/embed_keyframes.py + ocr_keyframes.py)
   │                               ├── features-siglip2*/*.npy  (SigLIP2-SO400M / SigLIP2-L16)
   │                               └── ocr/<vid>.jsonl          (EasyOCR tiếng Việt)
   ▼
search_baseline/build_index.py (+ tuỳ chọn build_caption_index.py)
   │
   ▼  index/, index_siglip2/, index_siglip2_l16/, ocr/
search_baseline/app.py (Multi-encoder SearchEngine + Web UI + Bảng nhóm + DRES)
search_baseline/capture.py (Tự bắt đề & clip đáp án từ DRES)
```

---

## Cấu trúc kho mã nguồn

| Thành phần | Mô tả |
|---|---|
| [`search_baseline/`](search_baseline/README.md) | Hệ thống tìm kiếm đa encoder, dựng index, Web UI nhóm, đánh giá, gom GT và nộp bài DRES. **Xem [`search_baseline/README.md`](search_baseline/README.md) để biết chi tiết lệnh chạy, API và cách dùng UI.** |
| [`keyframe_extraction_colab.ipynb`](keyframe_extraction_colab.ipynb) | Notebook Colab giải mã video (CPU/NVDEC), lọc trùng keyframe bằng `ViT-B-32` theo ngưỡng cosine + `MAX_GAP`, xuất `keyframes/*.tar`, `map-keyframes/*.csv`, `features-vit-b-32/*.npy` (có checkpoint theo từng video) |
| [`kaggle_embed_ocr.ipynb`](kaggle_embed_ocr.ipynb) | Notebook Kaggle (GPU T4×2) chạy trên keyframe đã trích sẵn để encode **SigLIP2** (`ViT-SO400M-16-SigLIP2-384` / `ViT-L-16-SigLIP2-384`) và **EasyOCR tiếng Việt**, hỗ trợ chia tải theo nhiều notebook × GPU × tiến trình, tự dừng trước giới hạn 12 giờ (`MAX_HOURS`) và chạy tiếp bằng `RESUME_*` |
| [`explore_zip_structure.ipynb`](explore_zip_structure.ipynb) | Khám phá cấu trúc, thống kê trùng lặp CRC32 và xem trước ảnh/metadata trong các file `.zip` dung lượng lớn trên Google Drive qua HTTP `Range` mà không cần tải hay giải nén toàn bộ |

> Dữ liệu nặng và dữ liệu vòng thi không commit lên git (xem `.gitignore`): `Data/` (video, keyframe `.tar`, đặc trưng `.npy`, OCR `.jsonl`, các thư mục `index*`), `gt_std/` (bộ GT chuẩn), `search_baseline/runs/` (đề thi bắt được, log nộp bài, file `board.json`, kết quả đánh giá), `search_baseline/queries/`.

---

## Các nâng cấp chính so với bản baseline ban đầu

- **Gộp nhiều encoder (Multi-encoder fusion)**: kết hợp `ViT-SO400M-16-SigLIP2-384`, `ViT-L-16-SigLIP2-384` và `ViT-B-32` bằng trung bình có trọng số của z-score (tự căn hàng theo `(video, frame_idx)`), đẩy Khung R@1 trên `gt_std` từ **0.450 → 0.650**.
- **Tìm kiếm nâng cao trong `engine.py`**:
  - Quy hoạch động chuỗi sự kiện (`chain_scores`) và trả về keyframe đại diện ở **sự kiện giữa** (`chain_rep`) thay vì sự kiện mở đầu để nộp DRES trúng đoạn đáp án hơn.
  - **Căn thời gian cho VKIS** (`clip_scores`): căn các khung mẫu của clip đề bài theo đúng độ lệch thời gian trong cùng video và tự hạ trọng số các khung chung chung (studio/MC).
  - **Lọc OCR không dấu** (`norm_ocr`, gộp lỗi `l`/`I`, hỗ trợ cụm `"..."`, AND, OR bằng `;`, nới cửa sổ `±window` giây).
  - **Phản hồi liên quan Rocchio** (`✓`/`✗`) và **Gom ảnh trùng cảnh liền kề** thành 1 thẻ `×N`.
  - *(Thử nghiệm, tắt mặc định)* Khớp ngữ nghĩa dòng tít bằng `BAAI/bge-m3` (`build_caption_index.py`, `diag_caption.py`).
- **Web UI tối ưu cho thi đấu theo nhóm (`static/index.html`)**:
  - **Bảng nhóm dùng chung** (đồng bộ ~1,5s, lưu `runs/board.json`): chia sẻ mô tả đề, danh sách **Đề cử**, và tự động cảnh báo các vị trí **Đã nộp sai** (`≤ 3s`) để cả đội không nộp trùng.
  - **Tự động dịch Việt→Anh luôn bật** + tự bỏ cụm dẫn đề khuôn mẫu (*"Mở đầu là hình ảnh…"*, *"Sau đó…"*).
  - **Mô tả theo ô** (`Ai/cái gì`, `Đang làm gì`, `Ở đâu`, `Vật thể`, `Màu chủ đạo`, `Loại trừ`) chấm độc lập từng câu ngắn để tránh vượt giới hạn token.
  - **Chip Top 20 video** (bấm để lọc nhanh theo video), **Xem cả video theo thời gian** (hỗ trợ chia sẻ link `#v=L24_V025&t=523`), **Gom ảnh trùng cảnh**.
- **Nộp DRES an toàn hơn (`dres.py`, `app.py`)**:
  - Hỗ trợ `DRES_EVAL` / `--dres-eval` để chọn đúng evaluation khi có nhiều evaluation `ACTIVE` cùng lúc (tránh nộp nhầm).
  - Tách riêng 2 nút **Nộp KIS** và **Nộp đáp án QA** (1 cú bấm, khoá `submit_lock` chống nộp đè song song, ghi log đầy đủ ra `runs/submissions.jsonl`).

---

## Bắt đầu nhanh

### 1. Cài đặt & dựng index (lần đầu)

```powershell
cd search_baseline
pip install -r requirements.txt

# Index ViT-B-32 (từ keyframe_extraction_colab.ipynb)
python build_index.py --data ../Data/Batch1 ../Data/Batch2 --out ../Data/index

# (Khuyến nghị) Sau khi chạy kaggle_embed_ocr.ipynb hoặc embed_keyframes.py để có đặc trưng SigLIP2:
# Lưu ý: nếu đặc trưng gộp chung 1 thư mục ngoài Batch1/Batch2 (--out), --feat-dir phải là đường dẫn tuyệt đối
python build_index.py --data ../Data/Batch1 ../Data/Batch2 --out ../Data/index_siglip2 `
                      --feat-dir D:/CS336-AIC-2024/Data/features-siglip2 `
                      --model ViT-SO400M-16-SigLIP2-384 --pretrained webli

python build_index.py --data ../Data/Batch1 ../Data/Batch2 --out ../Data/index_siglip2_l16 `
                      --feat-dir features-siglip2-l16-384 `
                      --model ViT-L-16-SigLIP2-384 --pretrained webli
```

### 2. Chạy trong buổi thi với DRES

Mở **hai** cửa sổ PowerShell và đặt biến môi trường trong **cả hai** cửa sổ (không truyền mật khẩu qua `--dres-pass` để tránh lưu vào lịch sử shell):

```powershell
$env:DRES_URL  = "https://aiclub.uit.edu.vn/dres"   # phần URL trước /evaluation/...
$env:DRES_USER = "team_cua_ban"
$env:DRES_PASS = "..."
$env:DRES_EVAL = "Đề thi"                           # bắt buộc nếu có >1 evaluation ACTIVE
```

**Cửa sổ 1 — Web UI + Bảng nhóm + Nộp DRES:**

```powershell
cd search_baseline
python app.py --index ../Data/index_siglip2 ../Data/index_siglip2_l16 ../Data/index `
              --weights 1.0 0.8 0.5 `
              --ocr ../Data/ocr `
              --videos ../Data `
              --host 0.0.0.0 --port 8123
```

Truy cập `http://localhost:8123` (hoặc `http://<IP-máy-chủ>:8123` cho cả nhóm dùng chung). Lúc khởi động cần thấy dòng `DRES: https://...` và `DRES evaluation: "..."`.

**Cửa sổ 2 — Tự bắt đề bài & clip đáp án:**

```powershell
cd search_baseline
python capture.py
```

`capture.py` hỏi DRES mỗi 5 giây và lưu task mới vào `search_baseline/runs/tasks/<tên task>/`:

| Loại task | File lưu ra | Cách dùng nhanh |
|---|---|---|
| `tkis` | `query.txt`, `hint.json` | Gõ/dán mô tả tiếng Việt vào Web UI (tự dịch Việt→Anh) hoặc đưa lên **Bảng nhóm** → **Nộp KIS** |
| `vkis` | `00.mp4` | Kéo thả thẳng `00.mp4` vào trang web (hoặc `Ctrl+V` ảnh chụp màn hình) → **Nộp KIS** |
| `qakis` | `query.txt` | Tìm cảnh như `tkis`, đọc đáp án trên video → trong drawer bấm **↺**, thay `<đáp án>` → **Nộp đáp án QA** |

---

## Kết quả đánh giá tóm tắt (`gt_std`, 427.601 keyframe / 726 video)

| Bộ câu hỏi & Cấu hình | Khung R@1 | Khung R@5 | Khung R@20 | Khung MRR | Video R@1 |
|---|---:|---:|---:|---:|---:|
| `tkis` (20 câu) · Baseline `ViT-B-32` | 0.450 | 0.650 | 0.800 | 0.544 | 0.700 |
| `tkis` (20 câu) · `ViT-SO400M-16-SigLIP2-384` | 0.600 | 0.700 | 0.750 | 0.649 | 0.700 |
| `tkis` (20 câu) · `ViT-L-16-SigLIP2-384` | 0.600 | 0.650 | 0.850 | 0.648 | 0.650 |
| `tkis` (20 câu) · **Gộp nhiều encoder + `rep='mid'`** | **0.650** | **0.700** | **0.800–0.850** | **0.686** | **0.700** |
| `vkis` (8 câu) · Truy vấn bằng clip (`ViT-B-32`) | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |

Chi tiết bảng đối chiếu, hướng dẫn tạo GT (`collect_gt.py`, `gt_std_to_jsonl.py`, `cut_clips.py`, `descriptions_to_gt.py`), cách chạy `evaluate.py` và các lệnh `--selftest` xem tại [`search_baseline/README.md`](search_baseline/README.md).
