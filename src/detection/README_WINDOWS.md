# Hướng dẫn cài đặt & sử dụng Module 1 trên Windows (`src/detection/`)

Tài liệu riêng dành cho **Windows 10/11 (PowerShell)** — giúp cài đặt, chạy kiểm thử và huấn luyện lại `YOLO26` cho **Module 1 (Phát hiện & theo dõi phương tiện)** mà không làm ảnh hưởng các module khác.

---

## 1. Yêu cầu hệ thống
- **Git for Windows** (`git --version`)
- **Python 3.11 / 3.12 / 3.13** (64-bit) — kiểm tra bằng `python --version`
  > **Lưu ý:** Nếu máy cài Python từ Microsoft Store và không có lệnh `py -3.12`, hãy dùng trực tiếp `python` thay vì `py -3.12`.

---

## 2. Clone repo & tạo môi trường ảo `.venv` riêng trong Module 1

Mở **PowerShell** tại thư mục bạn muốn lưu code:

```powershell
git clone https://github.com/huyho255/red-light-detection.git
cd red-light-detection
git switch feat/module-1
```

Tạo môi trường ảo cô lập bên trong `src/detection/.local/` (đã được `.gitignore` bỏ qua, không làm bẩn Git):

```powershell
New-Item -ItemType Directory -Force -Path "src\detection\.local" | Out-Null
python -m venv "src\detection\.local\venv"
.\src\detection\.local\venv\Scripts\python.exe -m pip install --upgrade pip
.\src\detection\.local\venv\Scripts\pip.exe install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision -r requirements.txt
```

---

## 3. Chạy kiểm thử (Unit Tests) trên Windows

Kiểm thử riêng toàn bộ **54 bài test của Module 1** (chạy 100% offline, không cần GPU hay file `.pt`):

```powershell
.\src\detection\.local\venv\Scripts\python.exe -B -m unittest discover -s src/detection/tests -t . -v
```

Chạy kiểm thử toàn bộ repository (Module 1, Module 2, Module 3 và pipeline):

```powershell
.\src\detection\.local\venv\Scripts\python.exe -B -m unittest discover -s tests -t . -v
```

---

## 4. Huấn luyện (Fine-tune) YOLO26 trên dữ liệu xe giao thông Việt Nam

Dữ liệu trích xuất, ảnh tăng cường và trọng số `.pt` đều lưu gọn trong `src/detection/.local/` (**Zero Data Leakage**: tự động chặn `KT01`, `KT02` và các khoảng chấm trong `data/windows.json`). Mỗi lần tạo dataset cần dùng thư mục `--out-dir` mới hoặc rỗng để không giữ lại ảnh/nhãn từ lần chạy trước.

### Cách A — Chạy trực tiếp trên CPU Windows (nhanh gọn để test)
```powershell
.\src\detection\.local\venv\Scripts\python.exe -B -m src.detection.train_vn `
  --video-dir "<DUONG_DAN_THU_MUC_VIDEO_MP4>" `
  --windows "data\windows.json" `
  --teacher "models\yolo26s.pt" `
  --base "models\yolo26s.pt" `
  --out-dir "src\detection\.local\vn_dataset" `
  --out-weights "src\detection\.local\weights\yolo26s_vn.pt" `
  --max-frames 3 --epochs 2 --imgsz 480 --batch 4 --freeze 20 --lr0 0.0003 --workers 0
```

### Cách B — Train trên GPU Google Colab ngay trong VS Code (khuyên dùng cho nhiều epoch)
1. Cài 2 extension trong VS Code: **Jupyter** (Microsoft) và **Google Colab** (`Google.colab`).
2. Mở file `src/detection/train_yolo_colab.ipynb`.
3. Chọn **Select Kernel → Colab → GPU T4 / L4**, đăng nhập Google và chạy các cell theo hướng dẫn (mặc định `epochs=35, imgsz=768, device=0`). Mỗi lần chạy lại cell tạo dataset, notebook dùng một thư mục `.local/vn_dataset_*` mới và truyền đường dẫn YAML này cho cell huấn luyện.

---

## 5. Các tùy chọn cấu hình mới của `Detector(config)`

Toàn bộ tùy chọn mặc định là `False` để đảm bảo **tương thích ngược 100%** với cấu hình chuẩn:

| Cờ cấu hình | Kiểu | Tác dụng |
| :--- | :---: | :--- |
| `prefer_finetuned` | `bool` | Tự động ưu tiên nạp `<stem>_vn.pt` trong `src/detection/.local/weights/` (fallback về `weights` gốc nếu chưa có). |
| `adaptive_clahe` | `bool` | Cân bằng sáng cục bộ CLAHE kênh L (LAB) khi ảnh tối hoặc chói sáng, **không sửa `frame.image` gốc**. |
| `roi_boost` | `bool` | Quét bổ sung dải băng quanh `stop_line` để bắt xe máy nhỏ / chở hàng sát vạch. |
| `hsv_reid` | `bool` | Nối lại `track_id` sau mất dấu ngắn hạn bằng vận tốc EMA + biểu đồ màu lõi 60% HSV (chặn nhảy hộp sang xe khác màu). |
| `occlusion_flow` | `bool` | Bám dòng quang học Lucas–Kanade 2 chiều + RANSAC khi xe máy bị che khuất, tách mặt nạ xe che (`occluder_boxes`). |
| `approach_mode` | `bool` | Chế độ phóng vùng tiếp cận vạch dừng (`ShortFlow`, `distinct`, `CabFilter` lọc cabin đầu kéo xe tải). |
| `side_view` / `merge_classes` | `bool` | Bật `CabFilter` cho góc quay xiên và gộp hộp trùng nhãn `truck`/`bus` trên cùng một thân xe. |

---

## 6. Xử lý các lỗi thường gặp trên Windows

1. **Lỗi `'py' is not recognized` hoặc không có Python 3.12**
   - Nguyên nhân: Máy cài Python từ Microsoft Store (không kèm `py.exe`).
   - Cách xử lý: Dùng `python` hoặc đường dẫn đầy đủ tới `.\src\detection\.local\venv\Scripts\python.exe`.
2. **Lỗi `Mo_T06.bat` báo không khởi động được (nếu dùng gói mã nguồn không kèm `runtime\`)**
   - Nguyên nhân: Bản mã nguồn không đính kèm thư mục `runtime\` (~1.2 GB).
   - Cách xử lý: Tạo `.venv` ở thư mục gốc dự án rồi cài `requirements.txt`, `Mo_T06.bat` sẽ tự nhận `.venv\Scripts\python.exe`.
3. **Lỗi chậm hoặc crash DataLoader khi train trên Windows CPU**
   - Luôn truyền `--workers 0` khi gọi `src.detection.train_vn`.
4. **Quy tắc Git cho SV1**
   - Push bằng **tài khoản GitHub chính của bạn** (không dùng PAT chung) lên đúng nhánh `feat/module-1`.
   - Kiểm tra trước khi push: `git diff --quiet origin/main...HEAD -- . ":(exclude)src/detection/"`
