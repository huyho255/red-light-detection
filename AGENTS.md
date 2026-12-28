# T06 • SV4 • Chủ main và tích hợp

Chỉ áp dụng khi mở gói main với vai trò chủ repo. Thành viên feat/module-* chỉ thực hiện hướng dẫn gói riêng của mình. Hai giai đoạn riêng biệt. Lần đầu chỉ publish skeleton, không chờ ba người, không tự làm thay ba module. Lần sau triển khai SV4 và ghép nhánh theo yêu cầu của chủ repo.

## Phần 1 — Thiết lập môi trường & Git từ số 0

- [ ] Đọc hết bốn phần trước khi chạy. Dùng Bash (Git Bash trên Windows). Kiểm tra `git --version`, `python --version`. Dùng Python 3.11 hoặc 3.12. Nếu máy chỉ có python3, dùng python3 cho bước tạo venv.
- [ ] Cài công cụ còn thiếu. Trên Ubuntu/Debian dùng `sudo apt update && sudo apt install git python3 python3-venv`, macOS có Homebrew dùng `brew install git python@3.12`, Windows dùng lần lượt `winget install Git.Git`, `winget install Python.Python.3.12`. Mở lại shell và kiểm tra phiên bản. Nếu cần quyền quản trị, báo chủ máy.
- [ ] Dùng PAT của chủ repo (hoặc PAT riêng có quyền truy cập repo), không cần đăng nhập GitHub CLI. Chủ repo nên cấp fine-grained PAT chỉ cho `huyho255/red-light-detection`, quyền Contents: Read and write, thời hạn ngắn. PAT của chính chủ có thể clone/push mà không cần mời tổ viên làm collaborator, nhưng mọi lượt push xác thực bằng PAT đó thuộc tài khoản chủ repo. Commit vẫn dùng danh tính thực của từng người. Không chia sẻ PAT qua commit, log, chat hay notebook. Không nhúng giá trị thật vào ZIP; nhận PAT mới qua kênh riêng.
- [ ] Chủ máy mở terminal Bash, chạy khối dưới rồi chạy các lệnh Git trong cùng phiên Bash (hoặc khởi chạy agent từ đó để kế thừa môi trường). Nếu agent dùng shell riêng, thiết lập biến bí mật bằng cơ chế secrets của agent hoặc yêu cầu chủ máy nhập trực tiếp trong terminal; không yêu cầu dán vào chat. Nếu biến đã được cấp an toàn thì không hỏi lại. Không dùng set -x/echo token.
```bash
set +x
if [[ -z ${REDLIGHT_PAT:-} ]]; then
  read -rsp "GitHub PAT: " REDLIGHT_PAT
  printf '\n'
fi
test -n "$REDLIGHT_PAT"
export REDLIGHT_PAT
export GIT_TERMINAL_PROMPT=0
export GIT_CONFIG_COUNT=3
export GIT_CONFIG_KEY_0=credential.helper
export GIT_CONFIG_VALUE_0=''
export GIT_CONFIG_KEY_1=credential.useHttpPath
export GIT_CONFIG_VALUE_1=true
export GIT_CONFIG_KEY_2=credential.https://github.com/huyho255/red-light-detection.git.helper
export GIT_CONFIG_VALUE_2='!f() { [ "$1" = get ] || return 0; printf "username=huyho255\npassword=%s\n" "$REDLIGHT_PAT"; }; f'
```
- [ ] Credential helper chỉ cấp PAT cho URL repository trên trong phiên làm việc và không lưu PAT vào remote hoặc Git config trên đĩa. Sau push, chạy `unset REDLIGHT_PAT GIT_CONFIG_COUNT GIT_CONFIG_KEY_0 GIT_CONFIG_VALUE_0 GIT_CONFIG_KEY_1 GIT_CONFIG_VALUE_1 GIT_CONFIG_KEY_2 GIT_CONFIG_VALUE_2 GIT_TERMINAL_PROMPT` rồi đóng phiên shell. Nếu PAT hết hạn hoặc bị từ chối, báo chủ repo cấp PAT phù hợp, không thử credential khác.
- [ ] Kiểm tra `git config user.name` và `git config user.email` trong clone. Nếu thiếu, dùng `git config --local user.name "Tên thật"` và `git config --local user.email "Email GitHub"` với thông tin thật của thành viên. Không mạo danh.

- [ ] Dùng thư mục đã giải nén làm root. Kiểm tra git rev-parse --show-toplevel, tránh khởi tạo trong repo khác. Kiểm tra trước bằng git ls-remote https://github.com/huyho255/red-light-detection.git. Nếu lỗi quyền thì dừng. Chỉ khi remote trống và không có .git mới chạy khối sau.
```bash
git init -b main
git remote add origin https://github.com/huyho255/red-light-detection.git
git remote set-url origin https://github.com/huyho255/red-light-detection.git
```
- [ ] Nếu có lịch sử, clone bằng git clone https://github.com/huyho255/red-light-detection.git vào thư mục riêng, git switch main, git pull --ff-only origin main rồi so sánh và chép từng file skeleton vào clone, giữ .git và nội dung hiện có. Dừng khi xung đột chưa rõ cách xử lý. Nếu clone đã tồn tại thì kiểm tra origin và dùng lại. Không force. Kiểm tra PAT có quyền Contents: Read and write trên repo. Nếu dùng chung PAT chủ repo thì không cần mời collaborator. Bảo vệ main nếu phù hợp.
- [ ] Tạo python -m venv .venv, source .venv/bin/activate (Git Bash dùng source .venv/Scripts/activate), python -m pip install -r requirements.txt. Chỉ cài thêm requirements-gemma.txt khi thử model. Không commit dữ liệu nhạy cảm.

## Phần 2 — Khung, trách nhiệm SV4 và kiểm thử

### Hợp đồng v1 dùng chung
- [ ] Đọc src/contracts.py và configs/config.json. Import trực tiếp các dataclass này. Config là dict đọc từ JSON. Mỗi video dùng các instance mới. Không thay đổi ảnh gốc hoặc đối tượng đầu vào.
- [ ] Frame(video_id, index, time_ms, image) gồm ID video duy nhất, chỉ số nguyên từ 0 tăng dần, mili giây nguyên không âm theo video và ảnh BGR uint8 H×W×3. Track(track_id, category, bbox, score) gồm ID nguyên không âm ổn định trong video, nhãn car/motorcycle/bus/truck, tuple pixel (left, top, right, bottom) theo ảnh gốc, 0 ≤ left < right ≤ W, 0 ≤ top < bottom ≤ H và xác suất hữu hạn [0,1].
- [ ] Detector(config).detect(frame) → list[Track]. Monitor(config).observe(frame, tracks) → list[Crossing]. Crossing(event_id, video_id, index, time_ms, track, signal) lấy frame đầu tiên xác nhận qua vạch. event_id = f"{video_id}:{track_id}:{index}". signal thuộc red/green/yellow/unknown. Không bỏ lượt xanh.
- [ ] Reviewer(config).evaluate(Evidence(crossing, images)) → Decision(event_id, verdict, reason, used_model). images là tuple đường dẫn ảnh theo thứ tự thời gian, mặc định (). verdict thuộc candidate/clear/review. reason là chuỗi giải thích, used_model là bool. candidate là cảnh báo theo bài tập, không tự kết luận xử phạt.
- [ ] Mock chỉ để test phần mềm. Tuyệt đối không dùng làm số liệu thực nghiệm, ground truth hay minh chứng hiệu năng. Chạy unittest độc lập, không cần mạng, GPU, weights hoặc code của bạn khác. Không bỏ qua, đánh dấu expected failure hay sửa test chung để lấy kết quả xanh.

- [ ] Sơ đồ gồm src/detection/ (SV1), src/violation/ (SV2), src/reasoning/ (SV3), src/integration/ (SV4). Chủ main quản lý src/contracts.py, configs/, scripts/, tests/, requirements*.txt, README.md, .gitignore, main.py và src/integration/. Các package SV1–3 chỉ có __init__.py trống trước ghép. Không sửa chức năng của người khác. Thống nhất thay đổi contract với cả nhóm trước khi cập nhật.
- [ ] Giai đoạn đầu chỉ chạy test_pipeline và phần 4A. Bộ test mock kiểm tra không frame, không sự kiện, truyền đúng dữ liệu và sai ID. Config mẫu chỉ cho ảnh test. Sau khi publish, gửi từng ZIP cho đúng người. Họ tự clone từ main.
- [ ] Giai đoạn SV4 sau publish có thể phát triển độc lập bằng mock. Viết main.py với --video, --config, --output, --use-gemma. Đọc MP4 OpenCV, kiểm tra mở file, FPS hữu hạn dương, ghi theo thời gian video, reset module mỗi clip. Hiệu chỉnh ROI và vạch theo từng camera. Bổ sung bước lưu ảnh có hộp xe trước, tại và sau sự kiện trong pipeline rồi truyền Evidence có đường dẫn. Xử lý clip kết thúc sớm. Vẽ ID, vạch, đèn, timestamp, trạng thái lên MP4. Ghi CSV UTF-8 gồm event_id,video_id,index,time_ms,track_id,category,signal,verdict,reason,used_model,evidence_path. Đóng tài nguyên kể cả khi lỗi. Viết README cài đặt, lệnh demo, mô tả cấu trúc.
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

## Phần 4 — Kiểm tra, đóng gói & push

### A. Publish skeleton lần đầu
- [ ] Kiểm tra danh tính, .gitignore, dọn rác mình tạo. Chạy từ gốc. Chỉ tiếp tục nếu test pass 100%, staged diff đúng skeleton, không có secret. Nếu main bảo vệ thì dùng nhánh riêng và PR theo chính sách repo.
```bash
set -euo pipefail
test "$(git branch --show-current)" = main
test "$(git remote get-url --push origin)" = "https://github.com/huyho255/red-light-detection.git"
git status -sb
bash scripts/check.sh
git add .gitignore AGENTS.md CLAUDE.md README.md requirements*.txt configs src scripts tests
git diff --cached --check
git diff --cached --stat
git diff --cached
```
- [ ] Sau review, chỉ chủ main chạy bước publish này rồi báo SHA và dừng giai đoạn đầu.
```bash
git commit -m "chore: bootstrap T06 contracts and integration tests" && git push -u origin main
```

### B. Sau khi ba nhánh sẵn sàng
- [ ] Giữ việc SV4 đang làm trên nhánh riêng feat/integration, commit sau test, không để thay đổi chưa commit. Về main sạch, git pull --ff-only origin main. Chạy bash scripts/merge.sh. Script fetch, kiểm tra phạm vi diff, hiển thị từng SHA. Chỉ người review gõ yes sau khi đọc diff, xem cả test, dependency, lệnh ghi file và secret. Không tự trả lời thay người review.
- [ ] Script merge ba SHA vào nhánh review tạm, chạy bash scripts/check.sh full và chỉ fast-forward main cục bộ khi thành công. Nếu xung đột, git status, dùng git merge --abort khi merge đang dở, giữ nhánh review, yêu cầu sửa đúng nhánh rồi về main sạch chạy lại. Khi test lỗi không push. Không dùng reset --hard.
- [ ] Nếu có nhánh feat/integration, tạo nhánh review mới từ main đã ghép, kiểm tra diff SV4, merge feat/integration vào đó, chạy full và demo MP4 thật, sau đó fast-forward main nếu pass. Kiểm tra git log --oneline origin/main..main, git diff --check origin/main..main, git status -sb. Chỉ chủ repo publish bằng git push origin main hoặc PR nếu có bảo vệ. Báo SHA, test, hạn chế và kết quả thật.
