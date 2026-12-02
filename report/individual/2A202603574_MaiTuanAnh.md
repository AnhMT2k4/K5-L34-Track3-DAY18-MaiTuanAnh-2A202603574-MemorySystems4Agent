# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Mai Tuấn Anh
- MSSV: 2A202603574
- Link repo và commit code đã chạy: `https://github.com/AnhMT2k4/K5-L34-Track3-DAY18-MaiTuanAnh-2A202603574-MemorySystems4Agent.git` (base commit `fab9df1`, kèm thay đổi local chưa commit)
- Môi trường: Python 3.12.4, Windows (PowerShell)
- Lệnh cài đặt và chạy kiểm chứng từ root repo:

```powershell
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | Tee-Object lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | Tee-Object lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | Tee-Object lab/results/benchmark.txt
python lab/tools/test_lab.py -q
```

## Thiết kế CP1–CP3

Hệ thống memory của `AdvancedAgent` (`lab/src/agent_advanced.py`) tách rõ ba lớp:

1. **Short-term recent memory & Compact memory (`CompactMemoryManager` trong `lab/src/memory_store.py`)**:
   - Mỗi `thread_id` có state riêng gồm `messages`, `summary`, `compactions`. Hai thread khác nhau không dùng chung lịch sử hay bộ đếm.
   - `estimate_tokens(text)` trả `0` cho chuỗi rỗng/chỉ có khoảng trắng và `max(1, (len(cleaned) + 3) // 4)` cho chuỗi có nội dung; cùng một hàm được dùng thống nhất cho cả `BaselineAgent` và `AdvancedAgent`.
   - Khi `append()` làm tổng token của `summary + messages` vượt `threshold_tokens` và `len(messages) > keep_messages`, phần tin nhắn cũ được tóm tắt qua `summarize_messages()`, gộp với `summary` cũ bằng `_merge_summaries()` (ưu tiên giữ lại các dòng chứa fact ổn định để không rơi tên/nghề/nơi ở khi nén nhiều lần), giữ nguyên `keep_messages` tin nhắn gần nhất và tăng `compactions` lên 1.
2. **Persistent memory (`UserProfileStore` trong `lab/src/memory_store.py`)**:
   - `path_for(user_id)` kiểm tra `user_id` bằng regex `^[A-Za-z0-9_.-]+$`, từ chối `.` / `..` / dấu phân cách đường dẫn bằng `ValueError`, và kiểm tra `candidate.resolve().is_relative_to(root_resolved)` để đảm bảo không ghi thoát khỏi thư mục `profiles/`. Mỗi user ánh xạ tới `state/profiles/<user_id>/User.md`.
   - Hỗ trợ `read_text()`, `write_text()`, `edit_text()` (thay đúng 1 lần xuất hiện, trả `bool`), `file_size()`, cùng `read_facts()` / `upsert_facts()` lưu dạng Markdown `- **key**: value`.
3. **Extraction, Correction và lọc nhiễu (`extract_profile_updates`)**:
   - Dùng `split_sentences()`, `normalize_text()`, `find_known_locations()` từ `lab/src/vi_text.py`.
   - Bỏ qua câu hỏi (`_is_question`) và câu giả định/đùa (`"câu đùa"`, `"nếu sau này"`, `"ví dụ cũ"`).
   - Tách câu thành mệnh đề bằng `_split_clauses()` và loại bỏ mệnh đề chứa phủ định/nhiễu (`_has_noise_or_negation`: `"không còn"`, `"không phải"`, `"không sống"`, `"chỉ là"`, `"đi họp"`, `"lúc đầu"`, `"trước đây"`, v.v.). Nhờ vậy fact mới trong câu đính chính ghi đè đúng field trong `User.md`, còn nhiễu không ghi đè fact thật.
4. **BaselineAgent (`lab/src/agent_baseline.py`)**:
   - Chỉ lưu `SessionState` theo `thread_id` trên RAM, không tạo `User.md`, `memory_file_size()` và `compaction_count()` luôn trả `0`.

## Hai bảng benchmark CP4

Số liệu chạy thật từ `lab/results/benchmark.txt`:

### Standard Benchmark (10 conversations, 101 turns, 14 recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2916 | 13002 | 0.0000 | 1.04 | 0 | 0 |
| Advanced | 2913 | 22843 | 1.0000 | 5.00 | 450 | 0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2650 | 21912 | 0.0000 | 1.00 | 0 | 0 |
| Advanced | 2786 | 8567 | 1.0000 | 5.00 | 297 | 12 |

- **Chuẩn hóa recall (`recall_points`)**: Chuẩn hóa NFC và `casefold()` trước khi so khớp `expected_contains`. Đủ tất cả chuỗi kỳ vọng = `1.0`, có ít nhất một chuỗi = `0.5`, không có hoặc `expected` rỗng = `0.0`.
- **Công thức heuristic quality (`heuristic_quality`, thang 0–5)**:
  - Chuỗi rỗng = `0.0`.
  - Ngược lại: `score = 3.5 * recall_points(answer, expected) + (0.5 nếu len >= 8) + (0.5 nếu len <= 400) + (0.5 nếu không chứa "chưa có thông tin")`, kẹp trong `[0.0, 5.0]`.
  - *Giới hạn*: đây chỉ là heuristic định lượng độ phủ từ khóa và độ gọn của câu trả lời offline, không phải đánh giá ngữ nghĩa tự nhiên của LLM thật.
- **Phạm vi phép đo & state sạch**: `run_agent_benchmark()` cộng `token_usage`, `prompt_token_usage` và `compaction_count` của **tất cả** training threads lẫn từng recall thread mới (mỗi câu recall dùng một `thread_id` mới riêng ngay sau conversation tương ứng). Trong `main()`, mỗi suite và mỗi agent dùng `tempfile.TemporaryDirectory()` riêng qua `dataclasses.replace(config, state_dir=...)`. Chạy `python lab/src/benchmark.py` hai lần liên tiếp cho kết quả giống hệt nhau ở mọi chỉ số.

## Phân tích và test CP5

- **Recall qua instance mới**: Vì `AdvancedAgent` ghi fact vào `state/profiles/<user_id>/User.md` trên đĩa, khi khởi tạo một instance `AdvancedAgent` mới từ cùng `state_dir` và hỏi ở thread mới, agent đọc lại được hồ sơ của đúng `user_id` đó (Standard recall `1.0000`, Stress recall `1.0000`), trong khi `BaselineAgent` quên hoàn toàn (`0.0000`).
- **Tại sao Advanced tốn prompt token hơn ở hội thoại ngắn (Standard)**: Ở bộ Standard (10 hội thoại, mỗi hội thoại 10–11 lượt ngắn), context mỗi lượt chưa vượt `compact_threshold_tokens = 600` nên `Compactions = 0`. `AdvancedAgent` phải nạp thêm toàn bộ nội dung `User.md` vào prompt ở mọi lượt (kể cả 14 lượt recall), khiến `Prompt tokens processed` tăng từ `13002` lên `22843`.
- **Compact thay đổi prompt load ở thread dài (Stress)**: Ở bộ Stress (16 lượt rất dài), `BaselineAgent` giữ toàn bộ lịch sử tăng dần tới `21912` prompt tokens. `AdvancedAgent` kích hoạt compact `12` lần, chỉ giữ `4` tin nhắn gần nhất kèm `summary` cô đọng và `User.md`, giảm `Prompt tokens processed` xuống còn `8567` (giảm ~60.9%).
- **Memory growth, rủi ro fact sai và giới hạn**:
  - `Memory growth` là chi phí lưu trữ thực tế (`450` bytes ở Standard, `297` bytes ở Stress).
  - Nếu extractor nhận nhầm một câu đùa hoặc bối cảnh tạm thời thành fact, `User.md` sẽ giữ thông tin sai qua nhiều phiên; tương tự, `summarize_messages()` chỉ lấy câu đầu/fact chính nên có thể mất chi tiết phụ hoặc sắc thái ở các đoạn dài.
  - So khớp chuỗi `expected_contains` không tự phát hiện nếu câu trả lời lỡ chứa cả fact cũ lẫn fact mới nếu không có kiểm tra phủ định kèm theo (như trong test `cp3`).
- **Test cá nhân (`lab/tests/student/test_agents.py`)**:
  - 4 test cốt lõi: `test_user_markdown_read_write_edit`, `test_compact_trigger`, `test_cross_session_recall`, `test_compact_reduces_prompt_load_on_long_thread`.
  - 1 test bổ sung ngoài dataset: `test_outside_dataset_correction_and_user_isolation` (kiểm tra user `u1`, `u2` với tên và địa danh ngoài dataset như Cần Thơ, Đà Lạt, Tokyo, Vinh).
  - Log chạy thật: `lab/results/pytest-core.txt` (`27 passed`), `lab/results/pytest-student.txt` (`5 passed`), `lab/tools/check_frozen.py` (`FROZEN OK: 39/39 protected files match`).
- **Một lỗi đã tìm được và cách sửa**:
  - *Lỗi*: Khi chạy thử nghiệm Standard benchmark lần đầu, `conv-03` chỉ đạt recall `0.0` (vẫn trả về `Đà Nẵng` thay vì `Huế`) với câu `"À, mình đính chính một chút: giờ mình đang ở Huế chứ không còn ở Đà Nẵng mỗi ngày nữa."`.
  - *Nguyên nhân*: (1) `_QUESTION_MARKERS` chứa `"còn ở"` nên câu có `"không còn ở"` bị nhận nhầm là câu hỏi và bị bỏ qua; (2) `_split_clauses` tách theo `chứ\s+không` nên làm mất từ `"không"` ở mệnh đề sau, khiến `"còn ở Đà Nẵng"` không bị nhận diện là phủ định và ghi đè ngược lại `Huế`.
  - *Cách sửa & kiểm chứng*: Bỏ `"còn ở"` khỏi `_QUESTION_MARKERS` không có dấu `?` và đổi regex tách mệnh đề thành `\bchứ\b` để giữ nguyên `"không còn"` trong mệnh đề sau. Sau khi sửa, toàn bộ 27/27 test `autograder` pass và recall Standard tăng từ `0.8929` lên `1.0000`.

## Bonus và tự đánh giá

- **Bonus (B1–B3)**: Không thực hiện phần bonus.
- **Tự đánh giá**:
  - Điểm bắt buộc (C1–C10): 100 / 100 (đã hoàn thành đủ code CP1–CP4, 27/27 core tests, 5/5 student tests, `check_frozen.py` OK, 2 lần chạy benchmark nhất quán, đầy đủ báo cáo và log).
  - Điểm bonus (B1–B3): 0 / 10.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI hỗ trợ**: Sử dụng Antigravity hỗ trợ rà soát hợp đồng bài lab, triển khai code các module `memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`, viết test và tổng hợp báo cáo; toàn bộ kết quả đều được tự kiểm chứng bằng `pytest`, `check_frozen.py` và chạy trực tiếp `benchmark.py`.
- **Nguồn tham khảo**: Tài liệu nội bộ của đề bài (`docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RULES.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`).
- **Khó khăn và quyết định thiết kế**: Khó khăn chính là cân bằng giữa việc giữ đủ fact cho câu hỏi recall tiếng Việt đa dạng mà không làm `User.md` phình to hay lưu nhầm câu hỏi/nhiễu; giải pháp là tách mệnh đề rõ ràng, lọc phủ định/nhiễu trước khi cập nhật `User.md` theo từng field và ưu tiên dòng chứa fact khi nén `summary`.
