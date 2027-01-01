# Red Light Detection • T06

Phát hiện các trường hợp nghi vượt đèn đỏ từ video camera giao thông cố định.
Để chạy thử với video, dùng `detect.py` theo hướng dẫn bên dưới.

## Cấu trúc dự án

Nhánh `main` tổng hợp các module dùng chung kiểu dữ liệu trong
`src/contracts.py` và cấu hình mẫu `configs/config.json`.

| Thư mục | Chức năng | Trạng thái trên `main` |
| --- | --- | --- |
| `src/detection/` | Phát hiện và theo dõi phương tiện | Chờ ghép từ `feat/module-1` |
| `src/violation/` | Đọc màu đèn và xác định xe qua vạch | Đã tích hợp |
| `src/reasoning/` | Đánh giá sự kiện bằng quy tắc và Gemma | Chờ ghép từ `feat/module-3` |
| `src/integration/` | Chuyển dữ liệu giữa các module | Đã có luồng xử lý khung hình |

## Kiểm thử

Sau khi cài `requirements.txt`, chạy `bash scripts/check.sh` từ thư mục gốc.
Khi đã ghép đủ ba module, chạy `bash scripts/check.sh full` để kiểm tra thêm
luồng xử lý từ phát hiện xe đến kết luận sự kiện. Bài kiểm tra này mô phỏng
đầu ra YOLO. Các thư viện để chạy Gemma qua Transformers nằm trong
`requirements-gemma.txt`.

## Bản thử nghiệm độc lập với Ollama

`detect.py` dùng `camera.example.json` và chạy độc lập với khung T06.

- **YOLO26 Nano + ByteTrack** phát hiện và theo dõi ô tô, xe máy, xe buýt và xe tải theo ID.
- Chương trình lấy điểm giữa cạnh dưới của khung xe, kiểm tra xe cắt qua đoạn vạch dừng theo hướng đã cấu hình và chọn hai khung hình kẹp thời điểm cắt vạch.
- **Gemma 4 Vision** đọc màu đèn trong hai ảnh cắt qua Ollama. Sự kiện được đánh dấu nghi vượt đèn đỏ khi cả hai ảnh đều được đọc là đèn đỏ.

### Cài đặt

Cần Python 3.11 hoặc 3.12 và [Ollama](https://ollama.com/download). YOLO tải trọng số mặc định ở lần chạy đầu. Có thể dùng trọng số YOLO cục bộ qua `--weights`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull gemma4:e2b
```

Nếu Ollama chưa chạy nền, mở terminal riêng và chạy `ollama serve`.

### Hiệu chỉnh camera

Mỗi cấu hình áp dụng cho một hướng xe chạy và cụm đèn điều khiển hướng đó. Tọa độ nằm trong khoảng 0–1 tính theo chiều rộng và chiều cao ảnh, với gốc ở góc trên bên trái.

```bash
cp camera.example.json camera.json
python detect.py traffic.mp4 --camera camera.json --preview preview.png
```

| Trường | Cách đặt |
| --- | --- |
| `stop_line` | Đặt hai đầu đoạn vạch dừng màu vàng trên ảnh xem trước. |
| `approach_point` | Đặt chấm xanh ở phía xe tiến đến vạch. |
| `signal_roi` | Nhập `[x_min, y_min, x_max, y_max]` để khung tím chỉ chứa cụm đèn điều khiển làn cần theo dõi. |
| `line_margin` | Khoảng cách chuẩn hóa tối thiểu ở hai phía vạch để giảm nhiễu do khung xe rung. |
| `max_gap_seconds` | Khoảng thời gian tối đa giữa hai lần thấy xe ở hai phía vạch. |

Chỉnh `camera.json` rồi tạo lại ảnh xem trước cho tới khi các dấu khớp với camera của bạn.

### Phân tích video

```bash
python detect.py traffic.mp4 --camera camera.json --output runs/intersection-01
```

Thư mục đầu ra phải là một đường dẫn mới. Có thể dùng `--device cpu` hoặc `--device 0` và đổi mẫu Gemma bằng `--gemma-model`. Ollama mặc định nhận ảnh cắt qua địa chỉ cục bộ `127.0.0.1:11434`.

Mỗi dòng trong `events.jsonl` có ID xe, loại xe, thời điểm cắt vạch tính theo video và đường dẫn tương đối tới ảnh xe cùng hai ảnh đèn. Thời điểm được nội suy giữa hai khung hình và giả định video có tốc độ khung hình cố định.

| Trạng thái | Ý nghĩa |
| --- | --- |
| `red_light_candidate` | Gemma đọc cả hai ảnh là đèn đỏ. |
| `non_red` | Hai ảnh cùng cho thấy đèn xanh hoặc cùng cho thấy đèn vàng. |
| `uncertain` | Ảnh mờ, đèn đổi màu hoặc kết quả giữa hai ảnh không nhất quán. |
| `inference_error` | Ollama hoặc kết quả trả về gặp lỗi. Ảnh vẫn được lưu. CLI trả mã 2 nếu có sự kiện loại này. |

Đèn quá nhỏ, xe bị che, ID bị đổi và xe đi sát mép vạch có thể ảnh hưởng tới kết quả. Xem lại ảnh và video gốc khi đánh giá sự kiện được đánh dấu.

[Tài liệu YOLO Tracking](https://docs.ultralytics.com/modes/track) · [Gemma 4 trên Ollama](https://ollama.com/library/gemma4) · [Ollama Vision](https://docs.ollama.com/capabilities/vision)
