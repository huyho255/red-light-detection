# T06 • Hướng dẫn chung cho nhánh main

Nhánh `main` tổng hợp mã nguồn, cấu hình camera, hợp đồng dữ liệu và kiểm thử của dự án.
Áp dụng hướng dẫn này cho mọi thay đổi trên nhánh tổng hợp.

## Phần 1 — Môi trường làm việc

- Dùng Python 3.11 hoặc 3.12 và Bash. Tạo môi trường ảo và cài thư viện theo `README.md`.
- Dùng danh tính Git của người thực hiện. Giữ thông tin xác thực ngoài mã nguồn, URL remote, log và notebook.
- Kiểm tra `git status -sb` và `git remote -v` trước khi đồng bộ. Giữ lại các thay đổi đang làm trên máy.

## Phần 2 — Tích hợp và kiểm thử

`src/detection/` tạo danh sách xe, `src/violation/` xác định sự kiện qua vạch,
`src/reasoning/` đánh giá bằng chứng và `src/integration/` kết nối các bước.
Thống nhất với nhóm trước khi sửa hợp đồng dữ liệu dùng chung.

### Hợp đồng v1 dùng chung
- [ ] Đọc src/contracts.py và configs/config.json. Import trực tiếp các dataclass này. Config là dict đọc từ JSON. Mỗi video dùng các instance mới. Không thay đổi ảnh gốc hoặc đối tượng đầu vào.
- [ ] Frame(video_id, index, time_ms, image) gồm ID video duy nhất, chỉ số nguyên từ 0 tăng dần, mili giây nguyên không âm theo video và ảnh BGR uint8 H×W×3. Track(track_id, category, bbox, score) gồm ID nguyên không âm ổn định trong video, nhãn car/motorcycle/bus/truck, tuple pixel (left, top, right, bottom) theo ảnh gốc, 0 ≤ left < right ≤ W, 0 ≤ top < bottom ≤ H và xác suất hữu hạn [0,1].
- [ ] Detector(config).detect(frame) → list[Track]. Monitor(config).observe(frame, tracks) → list[Crossing]. Crossing(event_id, video_id, index, time_ms, track, signal) lấy frame đầu tiên xác nhận qua vạch. event_id = f"{video_id}:{track_id}:{index}". signal thuộc red/green/yellow/unknown. Không bỏ lượt xanh.
- [ ] Reviewer(config).evaluate(Evidence(crossing, images)) → Decision(event_id, verdict, reason, used_model). images là tuple đường dẫn ảnh theo thứ tự thời gian, mặc định (). verdict thuộc candidate/clear/review. reason là chuỗi giải thích, used_model là bool. candidate là cảnh báo theo bài tập, không tự kết luận xử phạt.
- [ ] Mock chỉ để test phần mềm. Tuyệt đối không dùng làm số liệu thực nghiệm, ground truth hay minh chứng hiệu năng. Chạy unittest độc lập, không cần mạng, GPU, weights hoặc code của bạn khác. Không bỏ qua, đánh dấu expected failure hay sửa test chung để lấy kết quả xanh.

### Yêu cầu cho ứng dụng video và đánh giá

- [ ] Viết main.py với --video, --config, --output, --use-gemma. Đọc MP4 OpenCV, kiểm tra mở file, FPS hữu hạn dương, ghi theo thời gian video, reset module mỗi clip. Hiệu chỉnh ROI và vạch theo từng camera. Bổ sung bước lưu ảnh có hộp xe trước, tại và sau sự kiện trong pipeline rồi truyền Evidence có đường dẫn. Xử lý clip kết thúc sớm. Vẽ ID, vạch, đèn, timestamp, trạng thái lên MP4. Ghi CSV UTF-8 gồm event_id,video_id,index,time_ms,track_id,category,signal,verdict,reason,used_model,evidence_path. Đóng tài nguyên kể cả khi lỗi. Viết README cài đặt, lệnh demo, mô tả cấu trúc.
- [ ] Viết test riêng cho FPS=0, file lỗi, mất frame, không sự kiện, nhiều xe, không lặp cùng ID, khớp CSV/ảnh/video, reset video, biên timestamp, thiếu evidence, Gemma tắt và bật giả lập. Sau khi ghép chạy tests.system_check qua script full. Test này dùng Detector thật với infer giả, Monitor và Reviewer thật, một lượt đỏ và một lượt xanh. Không tính đây là test weights.
- [ ] Đánh giá ít nhất 2 MP4 tổng ≥3 phút với ≥10 lượt có cả đỏ và xanh. Tách video đánh giá chưa tinh chỉnh. Gán nhãn thủ công video, thời điểm, xe, tín hiệu. Ghép một-một theo video, cùng xe qua đối chiếu vị trí và thời điểm gần nhất trong dung sai cấu hình. Báo TP/FP/FN, Precision, Recall, F1, sai số thời điểm, cảnh báo sai, tỷ lệ review và FPS kèm phần cứng, cách đo. Quy ước chỉ candidate là dương, giữ review trong mẫu số. So sánh bật/tắt Gemma cùng dữ liệu, phân tích ≥5 lỗi hoặc toàn bộ nếu ít hơn, minh chứng Git từng người và báo cáo Word. Không công bố kết quả chưa đo.

## Phần 3 — Bộ quy tắc Clean Code & Chống sinh code rác

### 1. Quy tắc đặt tên (Naming)
- [ ] Tên biến, hàm, class, file phải phản ánh đúng nghiệp vụ và kiểu dữ liệu (danh từ cho biến/class, động từ cho hàm/method; biến boolean bắt đầu bằng `is_`, `has_`, `can_`, `should_`).
- [ ] Cấm đặt tên vô nghĩa hoặc viết tắt tùy tiện (`a`, `b`, `x`, `tmp`, `data1`, `res2`, `func`, `handle`, `process_data` chung chung).
- [ ] Không dùng Magic Numbers hay Magic Strings nằm rải rác trong logic; mọi hằng số cấu hình, ngưỡng (threshold), mã lỗi hoặc đường dẫn mặc định phải gom lên đầu file hoặc file `constants` dưới dạng `UPPER_SNAKE_CASE`.

### 2. Quy tắc thiết kế hàm (Functions)
- [ ] **Đơn nhiệm (Single Responsibility):** Mỗi hàm chỉ làm duy nhất một việc. Nếu phải dùng chữ *"và"* để mô tả chức năng của hàm thì phải tách thành 2 hàm.
- [ ] **Giới hạn kích thước:** Mỗi hàm tối đa 25–30 dòng code (không tính docstring). Tối đa 3 tham số đầu vào; nếu cần nhiều hơn thì gom thành một object/dataclass/dict cấu hình.
- [ ] **Chống lồng ghép sâu (No Deep Nesting):** Cấm lồng `if/else` hoặc vòng lặp quá 2 cấp. Bắt buộc dùng kỹ thuật **Early Return (Guard Clauses)** để kiểm tra và thoát sớm các trường hợp lỗi/biên ngay đầu hàm.
- [ ] **Tách biệt Side-effect:** Hàm xử lý logic thuần túy không được tự ý ghi file, in log bừa bãi hay sửa biến toàn cục (global state).

### 3. Quản lý lỗi & Dữ liệu biên (Error Handling)
- [ ] Cấm tuyệt đối khối `try...except` / `try...catch` rỗng hoặc bắt lỗi chung chung kiểu `except Exception: pass` để giấu lỗi.
- [ ] Bắt buộc kiểm tra dữ liệu đầu vào (null, rỗng, sai kiểu dữ liệu, chia cho 0, file không tồn tại) ở ranh giới của module và ném ra thông báo lỗi rõ ràng (ghi rõ hàm nào lỗi, giá trị nhận được là gì).
- [ ] Dùng cơ chế `logging` chuẩn của ngôn ngữ thay vì rải `print()` / `console.log()` khắp nơi để debug.

### 4. Chống vẽ vời & Over-engineering (KISS & YAGNI)
- [ ] Chỉ viết đúng những gì nằm trong yêu cầu của module. Cấm tự ý đoán trước tương lai để tạo sẵn các `Interface`, `AbstractClass`, `Factory`, `Strategy` hoặc các lớp wrapper trung gian khi chỉ có 1 implementation duy nhất.
- [ ] Không lặp code (DRY): Nếu một đoạn logic lặp lại từ 3 lần trở lên thì tách thành hàm tiện ích (helper) dùng chung, nhưng không ép gộp 2 đoạn code chỉ hơi giống nhau về mặt hình thức.
- [ ] Không tự ý cài thêm thư viện/package bên ngoài danh sách đã chốt của dự án nếu thư viện chuẩn đã giải quyết được.

### 5. Vệ sinh codebase & Tài liệu (Cleanliness & Comments)
- [ ] **Code tự giải thích:** Chỉ viết comment/docstring để giải thích **TẠI SAO (Why)** chọn thuật toán/xử lý đặc biệt này, cấm viết comment giải thích **CÁI GÌ (What)** cho những dòng code hiển nhiên.
- [ ] **Quét sạch rác trước khi commit:** Cấm để lại code cũ bị comment out, biến/import không sử dụng (unused imports/variables), hàm chết (dead code), file nháp (`test_tmp.*`, `draft.*`, `*.bak`), hoặc thư mục cache/rác (`__pycache__`, `.DS_Store`, `node_modules`) trong commit.
- [ ] Toàn bộ code phải tuân thủ chuẩn format và type hints/type annotations của ngôn ngữ đang dùng (ví dụ: PEP 8 + Type Hints cho Python).

## Phần 4 — Kiểm tra và ghép nhánh

- Chạy `bash scripts/check.sh` và `git diff --check` trước khi commit. Kiểm tra các file đã stage bằng `git diff --cached`.
- Khi ghép các nhánh module bằng `bash scripts/merge.sh`, bắt đầu từ `main` sạch đã đồng bộ. Người review đọc từng diff, gồm test, thư viện, thao tác ghi file và thông tin nhạy cảm, rồi tự xác nhận từng SHA.
- Script ghép các SHA vào nhánh review tạm và chạy `bash scripts/check.sh full`. Chỉ cập nhật `main` khi kiểm thử thành công. Giữ nhánh review để xử lý xung đột nếu cần.
- Trước khi phát hành bản tích hợp, thử với MP4 thật và kiểm tra `git log --oneline origin/main..main`, `git diff --check origin/main..main` và `git status -sb`. Báo SHA, kết quả kiểm thử và giới hạn còn lại.
