# HCMAI24 Search (`search_baseline/`)

Hệ thống truy vấn video tương tác cho HCMAI24 (CS336), hoạt động trực tiếp trên keyframe đã trích xuất từ [`keyframe_extraction_colab.ipynb`](../keyframe_extraction_colab.ipynb) và các đặc trưng / OCR mở rộng từ [`kaggle_embed_ocr.ipynb`](../kaggle_embed_ocr.ipynb).

```
Mô tả tiếng Việt (tự dịch → EN) / Mô tả theo ô / Ảnh / Clip VKIS / Lọc OCR
        │
        ▼
  SearchEngine (engine.py)
  ├─ Multi-encoder fusion (z-score có trọng số): ViT-B-32 + SigLIP2-SO400M + SigLIP2-L16
  ├─ Lọc OCR không dấu (±window giây, AND / OR / cụm chính xác)
  ├─ Căn thời gian cho VKIS (clip_scores) & DP chuỗi sự kiện (chain_scores)
  ├─ Phản hồi liên quan Rocchio (✓ / ✗) & Gom ảnh trùng cảnh liền kề (shot_ids)
  └─ (Tuỳ chọn) Khớp nghĩa dòng tít BGE-M3 — mặc định tắt
        │
        ▼
  FastAPI + Web UI (app.py + static/index.html) ──► Bảng nhóm dùng chung + Nộp thẳng DRES
```

Engine tìm kiếm bằng phép nhân ma trận trực tiếp (brute-force cosine) trên GPU (FP16) hoặc CPU (FP32). Với 427.601 keyframe, mỗi truy vấn chỉ tốn vài chục ms nên không cần cơ sở dữ liệu vector ngoài như Milvus hay FAISS.

---

## Cấu trúc thư mục

| File | Vai trò |
|---|---|
| `build_index.py` | Gộp `features-*/*.npy` và `map-keyframes/*.csv` (1 hoặc nhiều batch) thành 1 index (`features.npy`, `meta.csv`, `info.json`), lưu kèm `offset`/`size` của từng ảnh `.jpg` trong file `.tar` để đọc trực tiếp không cần giải nén |
| `embed_keyframes.py` | Encode lại toàn bộ keyframe đã trích bằng model mạnh hơn (`ViT-SO400M-16-SigLIP2-384`, `ViT-L-16-SigLIP2-384`, …) trực tiếp từ `.tar` hoặc thư mục đã giải nén; hỗ trợ checkpoint, `--shard`, `--resume`, `--max-hours` |
| `ocr_keyframes.py` | Chạy EasyOCR tiếng Việt (hỗ trợ cả chữ Latin/Anh) trên keyframe, xuất `<vid>.jsonl` chứa `frame_idx`, `text` và từng dòng `lines` kèm bounding box + `conf`; hỗ trợ `--shard`, `--resume`, `--max-hours`, `--mag` |
| `build_caption_index.py` | Lọc dòng tít bản tin từ OCR (bỏ chữ chạy ở đáy màn hình, logo/đồng hồ góc phải trên), làm sạch lỗi OCR `l`/`I` & chữ in hoa, rồi mã hoá ngữ nghĩa bằng `BAAI/bge-m3` (hoặc `intfloat/multilingual-e5-*`) |
| `diag_caption.py` | Chẩn đoán nhanh tín hiệu cosine thô của index dòng tít trên bộ câu hỏi `tkis` (không cần nạp model hình ảnh) |
| `engine.py` | Lõi tìm kiếm `SearchEngine`: gộp nhiều encoder (tự căn hàng theo `(video, frame_idx)`), mô tả theo ô (`attr_parts`), chuỗi sự kiện quy hoạch động (`chain_scores` + chọn sự kiện giữa `chain_rep`), căn thời gian VKIS (`clip_scores`), lọc OCR không dấu (`norm_ocr`), phản hồi Rocchio (`feedback`), gom ảnh trùng cảnh (`shot_ids`), xem toàn bộ keyframe theo video (`video_frames`) |
| `app.py` | Server FastAPI cung cấp giao diện web, REST API, phục vụ ảnh trực tiếp từ `.tar`, stream video `.mp4`, quản lý Bảng nhóm (`Board` → `runs/board.json`), lưu GT, khoá chống nộp trùng (`submit_lock`) và ghi log nộp bài (`runs/submissions.jsonl`) |
| `static/index.html` | Giao diện web đầy đủ (single-file, tự hỗ trợ dark/light mode): Bảng nhóm, tự dịch Việt→Anh, mô tả theo ô, lọc OCR, chọn model, tải/kéo-thả/`Ctrl+V` ảnh & clip, chip Top 20 video, gom ảnh trùng cảnh, duyệt cả video, drawer chi tiết & nộp KIS/QA 1 bấm |
| `video.py` | Lấy mẫu khung hình cách đều kèm mốc thời gian (`sample_frames`: 2 khung/giây, tối thiểu 4, tối đa 30 khung) phục vụ truy vấn clip VKIS |
| `dres.py` | Client nộp bài lên DRES API v2 (`login` → chọn evaluation `ACTIVE` theo `DRES_EVAL` → `submit/{id}`), tự đổi `frame_idx` sang `ms` theo đúng `fps` của từng video |
| `capture.py` | Hỏi DRES mỗi 5 giây (chỉ gọi `GET`), phát hiện task mới thì tự lưu đề bài (`query.txt`, `hint.json`, `00.mp4`) và sau khi kết thúc task tự tải clip đáp án (`target_*.mp4`) vào `runs/tasks/<tên task>/` |
| `evaluate.py` | Đánh giá Recall@1/5/10/20/50/100 và MRR (cả mức đúng khung `±tol` giây lẫn đúng video), hỗ trợ 1 hoặc nhiều encoder, `--translate` (có cache `queries/translate_cache.json`), phân tách theo loại bài (`tkis`/`vkis`) và quét nhiều `--caption-weight` |
| `collect_gt.py` | Gom các task bắt được từ vòng thi thử (`runs/tasks/`, `runs/tasks_done/`), gộp trùng theo template `taskId`, giải clip đáp án `target_*.mp4` ra `video, start, end`, xuất `gt.jsonl`, `gt_vkis.jsonl`, `summary.csv`, ảnh `.jpg` và `gt.xlsx` (nhúng sẵn thumbnail để soát mắt) |
| `gt_std_to_jsonl.py` | Chuyển thư mục GT chuẩn (`gt_std/` gồm `index.csv`, `tkis/`, `vkis/`) sang `gt_tkis.jsonl` / `gt_tkis_vi.jsonl` và `gt_vkis.jsonl` cho `evaluate.py` |
| `cut_clips.py` | Cắt ngẫu nhiên 10 clip 30s (lọc bỏ cảnh studio/MC chung chung) kèm ảnh lưới 9 khung `*_sheet.jpg` và file đáp án riêng `answers.csv` để tạo thêm câu GT độc lập |
| `descriptions_to_gt.py` | Chuyển file mô tả tiếng Việt (do người hoặc NotebookLM viết từ clip của `cut_clips.py`) kết hợp `answers.csv` thành `gt_clips.jsonl` |
| `requirements.txt` | Danh sách thư viện cốt lõi để dựng index và chạy web app |
| `queries/sample_smoke.jsonl` | 10 câu hỏi kiểm tra khói trên 4 video `L01_V001`–`L01_V004` (không dùng làm bộ benchmark thật) |

---

## 1. Cài đặt

```powershell
cd search_baseline
pip install -r requirements.txt
```

Các gói bổ sung chỉ cần khi chạy các bước nâng cao:
- **Encode SigLIP2**: `pip install -U open_clip_torch timm`
- **Chạy OCR**: `pip install easyocr`
- **Xây dựng / dùng index dòng tít (BGE-M3 / E5)**: `pip install transformers`

---

## 2. Chuẩn bị Index & OCR

Giả sử dữ liệu đặt tại `../Data/` (gồm `Batch1/`, `Batch2/`, `features-siglip2/`, `ocr/`).

### 2.1. Dựng index ViT-B-32 (từ output của notebook trích keyframe)

```powershell
python build_index.py --data ../Data/Batch1 ../Data/Batch2 --out ../Data/index
```

- Nhiều batch truyền cùng lúc sẽ gộp thành **một** index duy nhất; nếu trùng tên video giữa các thư mục thì ưu tiên thư mục đứng trước và in cảnh báo.
- Có thể dùng `--only L01 L02` để dựng thử tập con.

### 2.2. Encode lại keyframe bằng SigLIP2 và dựng index bổ sung

Chạy trực tiếp trên máy có GPU (hoặc dùng [`../kaggle_embed_ocr.ipynb`](../kaggle_embed_ocr.ipynb) trên Kaggle GPU T4×2):

```powershell
# Encode ViT-SO400M-16-SigLIP2-384 (mặc định của embed_keyframes.py)
python embed_keyframes.py --data ../Data/Batch1 ../Data/Batch2 --out ../Data/features-siglip2

# Hoặc ViT-L-16-SigLIP2-384 (nhẹ hơn, lưu ngay trong từng batch)
python embed_keyframes.py --data ../Data/Batch1 ../Data/Batch2 --model ViT-L-16-SigLIP2-384 --pretrained webli
```

Sau đó dựng index riêng cho từng encoder (khi chạy `app.py` có thể nạp đồng thời nhiều index):

```powershell
# Lưu ý: khi đặc trưng nằm ở 1 thư mục gộp ngoài Batch1/Batch2 (dùng --out),
# --feat-dir phải là ĐƯỜNG DẪN TUYỆT ĐỐI
python build_index.py --data ../Data/Batch1 ../Data/Batch2 --out ../Data/index_siglip2 `
                      --feat-dir D:/CS336-AIC-2024/Data/features-siglip2 `
                      --model ViT-SO400M-16-SigLIP2-384 --pretrained webli

# Khi đặc trưng nằm bên trong từng batch (<Batch>/features-siglip2-l16-384/), truyền tên thư mục con:
python build_index.py --data ../Data/Batch1 ../Data/Batch2 --out ../Data/index_siglip2_l16 `
                      --feat-dir features-siglip2-l16-384 `
                      --model ViT-L-16-SigLIP2-384 --pretrained webli
```

### 2.3. Chạy OCR tiếng Việt

```powershell
python ocr_keyframes.py --data ../Data/Batch1 ../Data/Batch2 --out ../Data/ocr
# Bắt chữ nhỏ (ticker, biển hiệu) tốt hơn nhưng chậm ~2 lần: thêm --mag 1.5
```

- Khi đặt kết quả vào `<data>/ocr/<vid>.jsonl`, `SearchEngine` tự động tìm thấy; hoặc chỉ định rõ bằng `--ocr ../Data/ocr`.

### 2.4. (Tuỳ chọn) Dựng index dòng tít ngữ nghĩa (BGE-M3)

```powershell
python build_caption_index.py --ocr ../Data/ocr --out ../Data/index_caption_clean
# Chẩn đoán nhanh xem dòng tít có tín hiệu trên tập GT hay không:
python diag_caption.py --index ../Data/index --caption ../Data/index_caption_clean --queries ../gt_std/gt_tkis.jsonl
```

> **Lưu ý thực nghiệm:** Trên bộ chuẩn `gt_std` (20 câu `tkis`), cộng điểm dòng tít làm giảm Recall@1 và MRR (xem mục 6). Vì vậy tính năng này **tắt mặc định** — chỉ bật khi bạn truyền rõ `--caption` lúc chạy `app.py` hoặc `evaluate.py`.

---

## 3. Chạy Web UI & Nộp bài lên DRES

### 3.1. Chạy tìm kiếm local / mạng LAN

**Đơn encoder (nhẹ, nhanh):**
```powershell
python app.py --index ../Data/index --ocr ../Data/ocr --videos ../Data --port 8123
```

**Gộp nhiều encoder (khuyến nghị khi thi):**
```powershell
python app.py --index ../Data/index_siglip2 ../Data/index_siglip2_l16 ../Data/index `
              --weights 1.0 0.8 0.5 `
              --ocr ../Data/ocr `
              --videos ../Data `
              --host 0.0.0.0 --port 8123
```

- Thư mục `--index` **đầu tiên** là index chính (dùng cho `meta.csv`, đọc ảnh `.tar`, và tính độ giống giữa 2 keyframe liền kề cho chức năng *Gom ảnh trùng cảnh*). Các index phía sau tự động căn hàng theo `(video, frame_idx)`.
- `--videos` (tuỳ chọn): thư mục chứa file `.mp4` (tìm đệ quy) để phát video trong drawer chi tiết. Bỏ qua nếu máy không lưu video gốc.
- `--host 0.0.0.0`: mở cho cả nhóm truy cập qua `http://<IP-máy-chủ>:8123` và dùng chung **Bảng nhóm**.
- Trên máy không có GPU, app tự động chạy trên CPU.

### 3.2. Cấu hình DRES và bắt đề bài

Đặt thông tin đăng nhập trong **biến môi trường** (không truyền `--dres-pass` trên dòng lệnh để tránh lưu mật khẩu vào lịch sử shell):

```powershell
# PowerShell (chú ý: phải dùng $env:, lệnh `set` không tạo biến môi trường trong PowerShell)
$env:DRES_URL  = "https://aiclub.uit.edu.vn/dres"   # phần URL trước /evaluation/...
$env:DRES_USER = "team_cua_ban"
$env:DRES_PASS = "..."
$env:DRES_EVAL = "Đề thi"                           # bắt buộc nếu có >1 evaluation đang ACTIVE (id, tiền tố id, hoặc tên)
```

```bash
# Linux / macOS
export DRES_URL=https://aiclub.uit.edu.vn/dres
export DRES_USER=team_cua_ban
export DRES_PASS=...
export DRES_EVAL="Đề thi"
```

- **Kiểm tra khi khởi động:** `app.py` sẽ in `DRES: https://...` và `DRES evaluation: "<tên>" (<id>)`, đồng thời dòng trạng thái trên UI hiện *"DRES đã nối → ..."*. Nếu có nhiều evaluation `ACTIVE` mà chưa đặt `DRES_EVAL`, hệ thống **từ chối tự chọn** để tránh nộp nhầm evaluation.
- **Bắt đề bài tự động** (mở cửa sổ thứ hai với cùng các biến môi trường):

```powershell
python capture.py                 # hỏi DRES mỗi 5 giây (--interval, --out, --eval để tuỳ chỉnh)
```

`capture.py` chỉ gọi `GET` (dùng 2 endpoint nội bộ của viewer: `/api/v2/evaluation/{id}/state` và `/template/task/{tid}/hint`), lưu từng task mới vào `runs/tasks/<tên task>/`:

| Loại task | File lưu ra | Cách xử lý |
|---|---|---|
| `tkis` | `query.txt`, `hint.json` (+ `target_*.mp4` sau khi hết giờ) | Nhập mô tả tiếng Việt vào ô tìm kiếm (hoặc đưa lên Bảng nhóm) → bấm **Nộp KIS** |
| `vkis` | `00.mp4` (+ `target_*.mp4` sau khi hết giờ) | Kéo thả thẳng `00.mp4` vào trang web (hoặc `Ctrl+V` ảnh chụp màn hình) → bấm **Nộp KIS** |
| `qakis` | `query.txt` (kết thúc bằng câu hỏi đáp án) | Tìm đúng cảnh, đọc đáp án trên video → trong drawer bấm **↺**, thay `<đáp án>` → bấm **Nộp đáp án QA** |

### 3.3. Cơ chế nộp bài an toàn cho cả đội

- **Nộp 1 bấm** (không hộp thoại xác nhận) để tối ưu thời gian chấm điểm sớm; nút tự khoá trong lúc gửi request.
- **Khoá chống nộp chồng (`submit_lock`)**: tại một thời điểm server chỉ gửi 1 lượt nộp lên DRES; nếu 2 thành viên bấm gần như cùng lúc, người sau nhận HTTP `409` kèm thông báo đợi xem kết quả.
- **Tách riêng 2 nút nộp trong Drawer**:
  - **Nộp KIS (video + thời điểm)**: luôn gửi `mediaItemName` + `start`/`end` tính bằng milliseconds theo **đúng `fps` của video đó** (quan trọng vì Batch2 trộn 25 fps, 30 fps và 26.44 fps).
  - **Nộp đáp án QA**: chỉ dùng cho `qakis`, gửi `{"text": "..."}` theo mẫu `<đáp án>-<video>-<ms>` (cho sửa tự do vì hai tài liệu mẫu của BTC khác nhau ở tiền tố `QA-` — cần xác nhận trước vòng thi).
- **Ghi log & Cảnh báo nộp sai**: mọi lượt nộp được in ra console và lưu vào `runs/submissions.jsonl` (IP người nộp, video, frame, text, phản hồi DRES). Nếu DRES chấm `WRONG`, server tự động đưa keyframe đó vào mục **Đã nộp sai** trên Bảng nhóm; mọi thẻ và drawer nằm cách lượt nộp sai `≤ 3s` trong cùng video sẽ được viền đỏ / cảnh báo.
- Kết quả chấm hiển thị cố định cạnh nút nộp và trên thanh trạng thái (không tự ẩn): `✅ ĐÚNG`, `❌ SAI`, `⏳ CHƯA CHẤM` (HTTP 202), `⚠️ KHÔNG CHẤM ĐƯỢC`, `⚠️ BỊ TỪ CHỐI`.

---

## 4. Hướng dẫn sử dụng Web UI

Giao diện (`static/index.html`) được tối ưu cho thi đấu thực tế theo nhóm:

1. **Bảng nhóm (khung viền xanh trên cùng)**
   - Đồng bộ tự động mỗi ~1,5 giây giữa tất cả máy nối vào cùng server, lưu bền ra `runs/board.json`.
   - **Đưa mô tả của tôi lên bảng**: người đọc đề gõ câu mô tả + các ô thuộc tính rồi đẩy lên; các thành viên khác bấm **Tìm theo mô tả này** để lấy về tìm ngay.
   - **Đề cử**: từ drawer chi tiết, bấm **Đề cử** để ghim ứng viên `(video + thời điểm + thumbnail)` lên bảng cho cả đội kiểm tra.
   - **Đã nộp sai**: tự động cập nhật khi có lượt nộp bị DRES chấm `WRONG`; bấm chip để mở ngay video ở vị trí đó.
   - **Xoá bảng (câu mới)**: dọn sạch mô tả, đề cử và danh sách nộp sai khi sang câu tiếp theo.
2. **Mô tả tiếng Việt (tự dịch Việt→Anh luôn bật)**
   - Gõ trực tiếp bằng tiếng Việt rồi nhấn `Enter`. Trình duyệt tự loại bỏ các cụm dẫn khuôn mẫu (`Mở đầu là hình ảnh…`, `Sau đó…`, `Cuối cùng là…` — thử nghiệm cho thấy bỏ cụm dẫn giúp tăng đáng kể R@1) rồi dịch sang tiếng Anh qua Google Translate (có cache trên trình duyệt).
   - Ô tiếng Việt giữ nguyên để sửa tiếp; bản dịch tiếng Anh thực tế gửi cho model hiện ở ô chỉ đọc ngay bên dưới.
3. **Mô tả theo ô (tuỳ chọn)**
   - Gồm 6 ô: **Ai / cái gì** (`who`), **Đang làm gì** (`act`), **Ở đâu** (`where`, trọng số 0.7), **Vật thể nhiều nhất** (`objs`, 0.5), **Màu chủ đạo** (`color`, 0.3), và **Loại trừ** (`neg`, trọng số âm `-0.5`).
   - Mỗi ô được chuyển thành câu tiếng Anh ngắn riêng biệt và chấm điểm độc lập (tránh vượt giới hạn 64 token của SigLIP2 / 77 token của CLIP), rồi cộng z-score vào câu mô tả chính. Dòng *"Model nhận thêm"* cho thấy chính xác từng vế đã gửi.
4. **Lọc chữ trên màn hình (OCR) & Chọn Model**
   - Hỗ trợ tiếng Việt không dấu, tự gộp lỗi OCR `l`/`I`.
   - Cú pháp: nhiều từ cách nhau bằng khoảng trắng là **AND** (`giai phong hidro`), đặt trong ngoặc kép để tìm **cụm chính xác** (`"kim long"`), ngăn cách bằng `;` để **OR** (`"kim long"; bru`).
   - Có thể để trống ô mô tả và chỉ nhập ô OCR để tìm thuần theo chữ trên màn hình.
   - Dropdown **Model** (hiện khi nạp ≥ 2 encoder) cho phép chọn *tất cả (gộp)* hoặc xem riêng từng model.
5. **Tìm bằng ảnh / clip video (VKIS)**
   - Hỗ trợ nút **Tải ảnh/video…**, **kéo thả** file ảnh/video (`00.mp4`) vào bất kỳ đâu trên trang, hoặc **`Ctrl+V`** ảnh chụp màn hình (`Win+Shift+S`).
   - Khi tải video, hệ thống trích tối đa 30 khung (2 khung/giây) và mặc định bật **Căn thời gian (vkis)**: căn các khung của clip theo đúng độ lệch thời gian trong cùng video và tự giảm trọng số những khung chung chung (cảnh studio/MC). Tắt checkbox này để quay về lấy `MAX` đơn giản.
6. **Phản hồi liên quan — Rocchio (`✓` / `✗`)**
   - Bấm `✓` (đúng cảnh) hoặc `✗` (sai) ngay trên góc thẻ kết quả, rồi bấm **Tìm lại theo ✓✗** để dịch chuyển vector truy vấn theo công thức Rocchio (`q' = α·q_text + β·mean(pos) - γ·mean(neg)`) trên từng encoder.
7. **Chip Top 20 video**
   - Ngay dưới thanh công cụ hiện các video xuất hiện nhiều nhất trong 20 kết quả đầu kèm số lượng ảnh. Bấm vào một chip để lọc nhanh lưới kết quả chỉ giữ video đó (bấm lại để bỏ lọc).
8. **Gom ảnh trùng cảnh (`×N`)**
   - Bật mặc định ở ngưỡng cosine `≥ 0.95` (tuỳ chọn `0.90`, `0.92`, `0.95`, `0.97`, lưu trong `localStorage`).
   - Các keyframe **liền nhau** cùng video và gần như giống hệt nhau (cùng một cú máy tĩnh) được gom thành 1 thẻ có huy hiệu `×N`, hiển thị ảnh có điểm cao nhất. Các góc máy xen kẽ khác nhau không bị gom nhầm.
9. **Xem cả video theo thời gian & Chia sẻ link**
   - Ô **Mã video** nhận nhiều định dạng linh hoạt: `L24_V025`, `l24 v25`, `L24_V025 5:30`, `L24_V025 330` (giây), `L24_V025,15690` (`frame_idx`).
   - Khi có thời điểm/frame, UI cuộn và mở thẳng drawer ở keyframe gần nhất, đồng thời cập nhật URL hash `#v=L24_V025&t=523.0` để gửi link cho đồng đội.
10. **Drawer chi tiết & Xuất CSV**
    - Bấm vào bất kỳ thẻ nào để xem ảnh lớn, thông tin `video`, `frame_idx`, `pts_time`, `score`, `OCR`, `tít`, dải keyframe lân cận (`±8` keyframe), phát video (tự tua trước 2 giây), **Tìm cảnh tương tự**, **Xem cả video**, **Copy mã + thời điểm**, **Đề cử**, **Lưu làm GT**, và nộp DRES.
    - Phím tắt trong drawer: `←` / `→` để duyệt kết quả đang hiển thị, `Esc` để đóng.
    - **Xuất CSV**: tải về top 100 kết quả dạng `video,frame_idx`.

---

## 5. Xây dựng bộ Ground Truth (GT)

### 5.1. Từ vòng thi thử (`collect_gt.py`)

`capture.py` tự lưu clip đáp án `target_*.mp4` sau mỗi task. Dùng `collect_gt.py` để khớp clip đáp án với index:

```powershell
python collect_gt.py --index ../Data/index
# Chỉ gom từ một thư mục cụ thể:
python collect_gt.py --index ../Data/index --tasks runs/tasks --out runs/gt_new
```

- Tự động gom các lần chạy lặp cùng đề dựa trên `taskId` trong `hint.json`, ưu tiên bản có clip đáp án và nhiều câu hint hơn.
- Xuất ra `runs/gt/`: `gt.jsonl` (văn bản tiếng Việt), `gt_vkis.jsonl` (clip `00.mp4`), `summary.csv`, ảnh keyframe `.jpg` và `gt.xlsx` (nhúng sẵn thumbnail + cột `SAI?`).
- **Luôn soát mắt qua ảnh / `gt.xlsx`**: cảnh studio/MC đầu bản tin có thể khớp `≥ 0.95` với nhiều bản tin khác. Ghi `taskId` (cột `tid` trong `summary.csv`) của các câu sai vào `runs/gt/skip.txt` rồi chạy lại.

### 5.2. Từ bộ GT chuẩn (`gt_std_to_jsonl.py`)

Chuyển thư mục `gt_std/` (`index.csv`, `tkis/tNN/query*.txt`, `vkis/vNN/query.mp4`) sang `.jsonl`:

```powershell
python gt_std_to_jsonl.py --gt-dir ../gt_std            # dùng query_en.txt -> gt_tkis.jsonl, gt_vkis.jsonl
python gt_std_to_jsonl.py --gt-dir ../gt_std --lang vi  # dùng query.txt -> gt_tkis_vi.jsonl
```

### 5.3. Tạo thêm GT từ clip cắt ngẫu nhiên (`cut_clips.py` + `descriptions_to_gt.py`)

Chỉnh lại các hằng đường dẫn đầu file `cut_clips.py` cho khớp máy của bạn, sau đó:

```powershell
python cut_clips.py                                         # cắt 10 clip 30s + sheet 9 khung + answers.csv
# Đưa clipNN.mp4 (hoặc clipNN_sheet.jpg) cho người/NotebookLM viết mô tả 3 câu -> lưu vào runs/gt_clips/mota.txt
python descriptions_to_gt.py --text runs/gt_clips/mota.txt  # xuất runs/gt_clips/gt_clips.jsonl
```

### 5.4. Lưu nhanh từ Web UI

Khi mở drawer chi tiết một kết quả tìm bằng văn bản, bấm **Lưu làm GT cho câu truy vấn** để ghi thêm 1 dòng vào `queries/gt_ui.jsonl` (hoặc file cấu hình qua `--gt`).

Định dạng chuẩn mỗi dòng `.jsonl` cho `evaluate.py`:

```json
{"id": "q1", "query": "...", "video": "L01_V001", "start": 1200, "end": 1500}
{"id": "q2", "query": "...", "query_b": "...", "query_c": "...", "window": 60, "video": "L01_V003", "start": 900, "end": 1400}
```

---

## 6. Đánh giá & Kết quả đo thực tế (`evaluate.py`)

```powershell
# Đánh giá 1 encoder
python evaluate.py --index ../Data/index --queries ../gt_std/gt_tkis.jsonl --out runs/std_b32_tkis.csv

# Đánh giá gộp nhiều encoder (nhớ thêm --translate nếu câu hỏi là tiếng Việt)
python evaluate.py --index ../Data/index_siglip2 ../Data/index_siglip2_l16 ../Data/index `
                   --weights 1.0 0.8 0.5 `
                   --queries ../gt_std/gt_tkis.jsonl --out runs/std_3model_tkis.csv

# Đánh giá VKIS (truy vấn bằng clip)
python evaluate.py --index ../Data/index --queries ../gt_std/gt_vkis.jsonl --tol 3 --out runs/std_b32_vkis.csv

# Thử nghiệm nhiều trọng số dòng tít trong 1 lần chạy
python evaluate.py --index ../Data/index_siglip2 ../Data/index --weights 1 0.5 `
                   --caption ../Data/index_caption_clean --caption-weight 0 0.3 0.6 1 `
                   --queries ../gt_std/gt_tkis.jsonl --out runs/std_cap_tkis.csv
```

### Kết quả đo trên bộ chuẩn `gt_std` (427.601 keyframe / 726 video)

**`tkis` (20 câu, tiếng Anh, chuỗi sự kiện A → B → C bằng DP):**

| Cấu hình | Khung R@1 | Khung R@5 | Khung R@10 | Khung R@20 | Khung MRR | Video R@1 | Video MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline `ViT-B-32` | 0.450 | 0.650 | 0.650 | 0.800 | 0.544 | 0.700 | 0.707 |
| `ViT-SO400M-16-SigLIP2-384` | 0.600 | 0.700 | 0.700 | 0.750 | 0.649 | 0.700 | 0.725 |
| `ViT-L-16-SigLIP2-384` | 0.600 | 0.650 | 0.750 | 0.850 | 0.648 | 0.650 | 0.695 |
| Gộp `B/32 + SigLIP2-L16` | 0.650 | 0.700 | 0.800 | 0.800 | 0.684 | 0.650 | 0.685 |
| Gộp 3 model (`SO400M + L16 + B/32`) | 0.650 | 0.700 | 0.750 | **0.850** | 0.677 | 0.650 | 0.692 |
| Gộp (`rep='first'`, trả sự kiện A) | 0.600 | 0.700 | 0.700 | 0.800 | 0.652 | 0.700 | 0.726 |
| **Gộp (`rep='mid'`, trả sự kiện giữa B)** | **0.650** | **0.700** | **0.800** | 0.800 | **0.686** | **0.700** | **0.735** |
| + Dòng tít BGE-M3 (`w = 0.3`) | 0.600 | 0.650 | 0.800 | 0.800 | 0.646 | 0.600 | 0.653 |
| + Dòng tít BGE-M3 (`w = 0.6`) | 0.400 | 0.500 | 0.550 | 0.600 | 0.438 | 0.400 | 0.439 |
| + Dòng tít BGE-M3 (`w = 1.0`) | 0.200 | 0.350 | 0.350 | 0.400 | 0.262 | 0.200 | 0.262 |

**`vkis` (8 câu, truy vấn bằng clip `query.mp4`):**

| Cấu hình | Khung R@1 | Khung MRR | Video R@1 | Video MRR |
|---|---:|---:|---:|---:|
| `ViT-B-32` | **1.000** | **1.000** | **1.000** | **1.000** |

**Nhận xét chính:**
- Chuyển từ `ViT-B-32` sang SigLIP2 và gộp nhiều encoder đẩy Khung R@1 từ **0.450 → 0.650** (+20 điểm %) và Khung MRR từ **0.544 → 0.686**.
- Chọn keyframe đại diện ở sự kiện giữa (`rep='mid'`) giúp nộp trúng đoạn đáp án chắc hơn sự kiện mở đầu (`rep='first'`), tăng R@1 từ 0.600 → 0.650.
- Cộng điểm khớp nghĩa dòng tít (BGE-M3) kéo tụt kết quả khi tăng trọng số, nên mặc định tắt; thay vào đó dùng **lọc OCR trực tiếp** khi đề bài có chữ rõ trên màn hình.

---

## 7. API tham khảo nhanh (`app.py`)

| Method & Endpoint | Chức năng |
|---|---|
| `GET /` | Trang Web UI (`static/index.html`) |
| `GET /api/info` | Thông tin index, các encoder, OCR, caption, số video xem được, trạng thái DRES |
| `GET /api/search` | Tìm theo văn bản `q`, mô tả theo ô `attrs` (JSON), lọc `ocr`, chọn `enc`, bật/tắt `cap` |
| `GET /api/temporal` | Tìm chuỗi sự kiện `a`, `b`, `c` trong cửa sổ `window` giây (DP) |
| `POST /api/search_image` | Tìm bằng byte ảnh hoặc video clip (`align=1` bật căn thời gian VKIS, `tol` giây) |
| `GET /api/similar/{kf_id}` | Tìm cảnh tương tự keyframe `kf_id` |
| `POST /api/feedback` | Tìm lại theo phản hồi Rocchio (`pos`, `neg`, `text`, `ocr`, `enc`) |
| `POST /api/shots` | Trả về mã cảnh (`shot_ids`) với ngưỡng `thr` để UI gom keyframe liền kề trùng cảnh |
| `GET /api/video_frames` | Lấy toàn bộ keyframe của 1 video theo thứ tự thời gian (`?video=L24_V025`) |
| `GET /api/neighbors/{kf_id}` | Lấy `±r` keyframe lân cận trong cùng video |
| `GET /img/{kf_id}` · `GET /video/{vid}` | Đọc ảnh `.jpg` trực tiếp từ `.tar` · Stream file `.mp4` |
| `POST /api/gt` · `POST /api/submit` | Lưu GT vào `--gt` · Nộp bài lên DRES (KIS hoặc QA) |
| `GET /api/board` · `POST /api/board/{desc,cand,cand/remove,clear}` | Đọc và cập nhật Bảng nhóm dùng chung |

---

## 8. Tự kiểm tra nhanh (không cần mạng / GPU)

Hầu hết script đều có sẵn bộ self-test độc lập:

```powershell
python engine.py
python video.py
python dres.py
python capture.py --selftest
python embed_keyframes.py --selftest
python ocr_keyframes.py --selftest
python build_caption_index.py --selftest
python gt_std_to_jsonl.py --selftest
python descriptions_to_gt.py --selftest
```
