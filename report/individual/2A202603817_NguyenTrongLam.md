# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Trọng Lâm
- MSSV: 2A202603817
- Link repo: https://github.com/NTLam108/K5-L3B-Track3-Day18-NguyenTrongLam-2A202603817-MemorySystems4Agent
- Commit code đã chạy: [điền hash commit nộp bài, lấy bằng `git rev-parse --short HEAD` sau khi commit]. Code chạy trên nhánh `main`, ngay sau commit `fab9df1`.
- Môi trường: Windows 11, Python 3.12.6, venv chỉ cài `lab/config/requirements.txt` (pytest, python-dotenv, tabulate). Không dùng API key, không gọi mạng.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r lab/config/requirements.txt
.venv\Scripts\python.exe lab/tools/check_frozen.py                      # FROZEN OK: 39/39
.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/autograder -q  # 27 passed
.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/student -q     # 7 passed
.venv\Scripts\python.exe lab/src/benchmark.py
.venv\Scripts\python.exe lab/tools/test_lab.py -q                       # 54 passed
```

## Thiết kế CP1–CP3

Bài dùng ba lớp memory, mỗi lớp có phạm vi riêng:

| Lớp                 | Nơi lưu                         | Phạm vi                  | Code                                                  |
| ------------------- | ------------------------------- | ------------------------ | ----------------------------------------------------- |
| Short-term (recent) | RAM, theo khoá `(user, thread)` | một thread               | `CompactMemoryManager.append/context`                 |
| Persistent profile  | `state/profiles/<user>/User.md` | mọi thread, mọi instance | `UserProfileStore`                                    |
| Compact summary     | RAM, theo thread                | một thread dài           | `CompactMemoryManager._compact`, `summarize_messages` |

**Estimator** (`estimate_tokens`): `ceil(len(text.strip()) / 4)`, trả 0 cho chuỗi rỗng. Hàm xác định, được dùng chung cho cả Baseline, Advanced, compact và benchmark, nên hai agent đếm theo cùng một cách.

**User.md và đường dẫn** (`UserProfileStore.path_for`): user ID được chuẩn hoá NFC. Ký tự ngoài `[A-Za-z0-9_-]` được thay bằng `_`. Nếu ID phải sửa thì thêm hậu tố `.<sha256[:12]>`, để `a.b`, `a/b` và `a_b` ra ba file khác nhau. Dấu `.` không có trong slug hợp lệ nên hậu tố không trùng với ID khác. Sau đó đường dẫn được `resolve()` và kiểm tra `is_relative_to(root)`; nếu không thoả thì ném `ValueError`. Hàm đọc và ghi dùng bytes UTF-8 để Windows không đổi `\n` thành `\r\n`, nhờ vậy `file_size` khớp với độ dài UTF-8. `edit_text` thay đúng một lần xuất hiện và trả `False` khi không tìm thấy chuỗi hoặc chuỗi tìm rỗng.

**Định dạng hồ sơ**: markdown, mỗi fact một dòng `- key: value` dưới `## Facts`, với key theo `PROFILE_FIELDS`. `upsert_facts` gộp fact mới. Khi có correction, nó gọi `edit_text` để thay đúng dòng cũ, nên hồ sơ chỉ giữ giá trị hiện hành. Field danh sách được gộp thay vì ghi đè: `interests` lấy hợp không trùng và giữ tối đa 8 mục; `response_style` gộp theo nhóm (độ dài / định dạng bullet / ví dụ / trade-off / cấu trúc). Một câu chỉ nói về trade-off vì vậy không xoá preference "ngắn gọn" đã có.

**Trích fact, correction và nhiễu** (`extract_profile_facts`) chạy theo từng câu (`split_sentences`):

- Câu hỏi bị bỏ qua (`is_question`): câu kết thúc bằng `?`, câu chứa "là gì", câu có trợ từ hỏi ở cuối, hoặc yêu cầu nhắc lại kiểu "nhắc lại giúp mình…".
- Câu được tách thành mệnh đề theo `, ; :` và các liên từ "chứ / nhưng / dù". Một địa danh chỉ thành nơi ở khi nó đứng ngay sau "ở / tại / sang / về / đến / nơi ở hiện tại là". Nó bị bỏ khi 4 từ đứng trước có phủ định ("không còn ở Đà Nẵng"), khi đứng sau "từ" ("từ Huế sang Đà Nẵng"), khi mệnh đề có dấu hiệu nhiễu ("họp", "công tác", "du lịch", "đùa") hoặc dấu hiệu quá khứ ("lúc đầu", "trước đó"). Câu giả định bắt đầu bằng "Nếu…" bị bỏ. Trong một câu, giá trị khẳng định cuối cùng thắng.
- Nghề nghiệp dùng cùng logic: tên nghề phải đứng ngay sau "làm / là / nghề / chuyển sang". Mệnh đề có "đùa" hoặc phủ định bị bỏ, nên "Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer" chỉ cho ra `backend engineer`.
- Fact trong câu rào đón ("hình như", "có lẽ", "dự định"…) có độ tin cậy 0.5. Các fact khác có 0.9. Agent chỉ ghi fact có độ tin cậy ≥ `config.confidence_threshold` (mặc định 0.7). Xem phần Bonus.

**Compact** (`CompactMemoryManager`): sau mỗi `append`, nếu `tokens(summary) + Σ tokens(messages) > threshold` và có nhiều hơn `keep_messages` message thì phần cũ được nén. Summary có tính tích luỹ: các fact của lần nén trước được giữ và cập nhật (correction vẫn thắng), cùng tối đa 6 "ý chính" (8 từ đầu của mỗi message user cũ). Nhờ vậy summary có kích thước gần như cố định dù lịch sử dài thêm. `compactions` chỉ tăng khi thực sự có message bị nén. `keep_messages` message cuối được giữ nguyên nội dung và thứ tự.

**Tách user/thread**: Baseline giữ lịch sử theo `thread_id`, nên sang thread mới là quên. Advanced dùng khoá compact nội bộ `user\x1fthread`, để hai user dùng trùng tên thread không thấy lịch sử của nhau. Hồ sơ nằm ở file riêng của từng user.

**Luồng một lượt của Advanced** (`AdvancedAgent._reply_offline`): trích fact → `upsert_facts` vào User.md → append message user → đo prompt (`system + User.md + summary + recent`, trong đó message hiện tại đã nằm trong recent nên chỉ được tính một lần) → sinh response từ `profile_store.facts(user)` đọc từ đĩa → append câu trả lời → cộng counter. Response offline (`compose_recall_answer`) chỉ in giá trị **hiện hành** của các field mà câu hỏi nhắc tới. Câu trả lời vì vậy không liệt kê cả nơi ở cũ lẫn mới.

## Hai bảng benchmark CP4

Log đầy đủ ở [lab/results/benchmark.txt](../../lab/results/benchmark.txt). Cấu hình mặc định: compact threshold = 600 token, keep = 4 message.

**Standard (10 conversation / 101 lượt / 14 câu recall)**

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| -------- | ----------------: | ----------------------: | -------------------: | ---------------: | --------------------: | ----------: |
| Baseline |              2714 |                   14228 |                    0 |                1 |                     0 |           0 |
| Advanced |              2403 |                   20742 |                    1 |                5 |                   344 |           0 |

**Long-Context Stress (1 conversation / 16 lượt / 3 câu recall)**

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| -------- | ----------------: | ----------------------: | -------------------: | ---------------: | --------------------: | ----------: |
| Baseline |              2595 |                   21983 |                    0 |                1 |                     0 |           0 |
| Advanced |              2584 |                    8491 |                    1 |                5 |                   249 |           7 |

**Công thức quality** (`heuristic_quality`, thang 0–5): `3 × coverage + 1 × concise + 1 × informative`.

- `coverage` là tỉ lệ chuỗi kỳ vọng xuất hiện trong câu trả lời.
- `concise = 1` nếu câu trả lời ≤ 80 token ước lượng, vì người dùng trong dataset yêu cầu trả lời ngắn.
- `informative = 1` nếu coverage > 0 và câu trả lời không chứa "chưa có thông tin / không biết / không nhớ".
- Câu trả lời rỗng được 0.

Đây là heuristic so khớp chuỗi, **không phải** đánh giá ngữ nghĩa của một model thật. Baseline được 1 điểm vì câu "chưa có thông tin" của nó ngắn, nhưng không có coverage.

**Recall** (`recall_points`): cả câu trả lời và chuỗi kỳ vọng đều được chuẩn hoá `unicodedata.normalize("NFC")` và `casefold()`. Đủ mọi chuỗi được 1, có một phần được 0.5, không có chuỗi nào được 0, và expected rỗng tính là 0. Cột recall là trung bình trên các câu recall.

**Phạm vi đếm**:

- _Agent tokens only_: tổng `tokens(user) + tokens(assistant)` của mọi lượt, gồm cả lượt recall.
- _Prompt tokens processed_: tổng context thực sự mang vào ở mỗi lượt. Với Baseline là system cộng toàn bộ lịch sử thread. Với Advanced là system + User.md + summary + recent.
- _Compactions_: cộng trên mọi training thread và recall thread.
- _Memory growth_: tổng (kích thước User.md sau − trước) của mọi user trong suite. Baseline luôn là 0.

**State sạch**: `run_suite` tạo một `tempfile.TemporaryDirectory` mới cho từng agent trong từng suite và dùng `dataclasses.replace(config, state_dir=...)`, nên không đọc lại thư mục `state/` thật. Mỗi conversation có một training thread riêng. Ngay sau conversation đó, mỗi câu recall chạy trong một thread mới `…:recall-<i>`. `expected_contains` chỉ đi vào hàm chấm; test spy `test_benchmark_protocol_uses_fresh_recall_and_counts_all_threads` xác nhận điều này.

**Đối chiếu hai lần chạy**: chạy `benchmark.py` lần thứ hai và so nguyên văn output với `lab/results/benchmark.txt`: kết quả `identical runs: True`. Offline là xác định và state không bị rò giữa các lần chạy.

## Phân tích và test CP5

**Recall qua instance mới.** Hồ sơ nằm trên đĩa và mỗi lượt Advanced đều đọc lại `User.md` bằng `profile_store.facts()`, nên tạo `AdvancedAgent` mới từ cùng `state_dir` vẫn trả lời được ở thread mới. Đây là kịch bản của `test_advanced_recalls_after_instance_restart` và `test_cross_session_recall`. Baseline chỉ có RAM theo thread, nên recall ở thread mới luôn là 0, đúng vai trò đối chứng.

**Vì sao Advanced tốn prompt hơn ở hội thoại ngắn (Standard: 20742 so với 14228, +46%).** Mỗi conversation Standard chỉ có 10–11 lượt ngắn, tổng chưa tới 600 token, nên compact không kích hoạt (0 compaction). Advanced vẫn phải mang `User.md` (khoảng 60–90 token) vào **mọi** lượt, kể cả 14 lượt recall. Ở quy mô này, chi phí cố định của profile lớn hơn phần lịch sử mà Baseline phải lặp lại. Đổi lại, recall tăng từ 0 lên 1. "Agent tokens only" của Advanced thấp hơn (2403 so với 2714) chỉ vì câu xác nhận ngắn hơn ("Đã ghi nhận." so với "Đã ghi nhận trong phiên này.") và câu "chưa có thông tin" của Baseline dài hơn; cột này không phản ánh chi phí lịch sử.

**Compact ở thread dài (Stress: 8491 so với 21983, giảm 61%).** 16 lượt rất dài: Baseline xử lý lại toàn bộ lịch sử ở mỗi lượt, nên prompt tăng theo bình phương số lượt. Advanced nén 7 lần. Context mỗi lượt gần như bị chặn ở mức `profile + summary (~150 token) + 4 recent`, nên prompt tăng gần tuyến tính. `test_compact_reduces_prompt_load_on_long_thread` (autograder và bản cá nhân) kiểm tra rằng có compact và prompt của Advanced nhỏ hơn 50% Baseline.

**Memory growth.** User.md tăng 344 byte (Standard) và 249 byte (Stress). Hồ sơ không phình theo số lượt vì correction _thay_ dòng cũ thay vì thêm dòng mới, và `interests` có giới hạn 8 mục. Hồ sơ vẫn là chi phí thật: mỗi byte được nạp vào mọi lượt của user đó.

**Rủi ro và giới hạn của mô phỏng:**

- _Fact sai_: extraction là rule-based tiếng Việt và được viết khi đã nhìn thấy dataset. Recall 1.0 vì vậy là con số **lạc quan**: cách diễn đạt khác (ví dụ "nhà mình giờ ở …", địa danh ngoài danh sách `KNOWN_LOCATIONS`) có thể bị bỏ sót hoặc hiểu sai. Fact sai đã ghi vào User.md sẽ tồn tại qua mọi phiên cho đến khi có correction.
- _Summary mất thông tin_: summary chỉ giữ fact có cấu trúc và 6 đoạn 8 từ. Các ý trừu tượng của stress test (readiness / externality / uncertainty / efficiency) **không** được giữ có chủ đích. Prompt giảm 61% có nghĩa là context nhỏ hơn, không chứng minh summary đủ thông tin.
- _So khớp chuỗi_: recall chỉ kiểm tra chuỗi con. Một câu trả lời chứa cả fact cũ lẫn mới vẫn có thể đạt điểm; vì vậy các test correction kiểm tra thêm rằng giá trị cũ **không** xuất hiện.
- Token ở đây là ước lượng `chars/4`, không phải tokenizer hay hoá đơn API. Response offline chỉ là template, không phải LLM.

**Bốn test cá nhân** ([lab/tests/student/test_agents.py](../../lab/tests/student/test_agents.py), log ở [pytest-student.txt](../../lab/results/pytest-student.txt), log core ở [pytest-core.txt](../../lab/results/pytest-core.txt)):

1. `test_user_markdown_read_write_edit`: đọc user chưa có file; ghi, đọc lại từ instance mới; `edit_text` chỉ thay lần đầu (lần thứ hai còn nguyên); chuỗi không có hoặc rỗng trả False; hai user không lẫn nhau; `a.b`, `a/b`, `a_b` ra ba file khác nhau; `../../etc`, `C:\Windows`, `/abs/path` vẫn nằm trong root.
2. `test_compact_trigger`: có ít nhất 2 lần compact; 2 message recent còn đúng nội dung và thứ tự; fact "Hoàng Yến / Hải Phòng" từ lần nén đầu vẫn còn trong summary; summary ngắn hơn phần lịch sử bị thay; thread ngắn không bị nén.
3. `test_cross_session_recall`: Baseline nhớ trong `s1` nhưng quên ở `s2`; Advanced sau khi khởi động lại instance trả lời đủ tên, nơi ở, nghề trong thread mới. Tên và địa danh ở đây khác dataset.
4. `test_compact_reduces_prompt_load_on_long_thread`: 30 lượt dài; Advanced có compact và prompt nhỏ hơn 50% Baseline.

Thêm hai test ngoài dataset: `test_correction_noise_and_isolation_outside_dataset` (Cần Thơ → Đà Lạt, chuyến công tác Tokyo, câu đùa "data scientist", user thứ hai trùng tên thread) và `test_confidence_threshold_controls_hedged_facts` (bonus B1).

**Kiểm tra test có bắt lỗi (mutation check)**: lần lượt cố ý làm sai bốn điểm (Baseline dùng chung một thread; Advanced bỏ qua User.md; compact làm mất summary cũ; tắt compact). Cả bốn biến thể đều bị test cá nhân tương ứng đánh fail.

**Lỗi đã tìm và sửa** (phát hiện bằng script dò extraction trên toàn bộ dataset trước khi chạy benchmark):

- "giờ chuyển sang **MLOps** engineer" bị nhận nhầm là _nơi ở_ = "MLOps", do regex fallback tìm địa danh viết hoa sau "chuyển sang". Cách sửa: fallback chỉ áp dụng cho "sống ở / sống tại / chuyển về/đến/ra sống"; nghề phải đứng _ngay sau_ "làm / là / nghề / sang".
- "Mình nghĩ đây là phần **sinh viên** học được…" bị nhận thành nghề. Cách sửa: thêm luật đứng-ngay-sau và loại "đây/đó/này là".
- "giải **thích** benchmark" bị coi là sở thích. Cách sửa: thêm lookbehind `(?<!giải )`.
- "**Món** ăn yêu thích là mì Quảng" không được nhận vì regex phân biệt hoa/thường. Cách sửa: thêm `re.I`.

Sau khi sửa, profile cuối của cả hai dataset khớp với fact hiện hành, và chạy lại toàn bộ test đều pass.

## Bonus và tự đánh giá

- **B1: Confidence threshold (có làm).** `extract_profile_facts` gán 0.9 cho câu khẳng định và 0.5 cho câu rào đón. Agent lọc theo `config.confidence_threshold`. Đối chứng trong `test_confidence_threshold_controls_hedged_facts`: sau "Mình đang sống ở Huế." rồi "Hình như mình sẽ chuyển ra Hà Nội.", với ngưỡng 0.7 thì vẫn trả lời Huế; hạ ngưỡng xuống 0.4 thì trả lời Hà Nội. Lợi ích: tin đồn hoặc dự định không ghi đè fact thật. Rủi ro: fact đúng nhưng nói với giọng rào đón sẽ bị bỏ lỡ, và danh sách từ rào đón là heuristic.
- **B2: Memory decay**: không thực hiện.
- **B3: Live mode**: không thực hiện; `_maybe_build_langchain_agent` vẫn ném `NotImplementedError`, và core chỉ chạy offline.

**Tự chấm** (điểm chính thức do TA quyết định):

| Mã       |                 Điểm tự chấm | Ghi chú                                                                       |
| -------- | ---------------------------: | ----------------------------------------------------------------------------- |
| C1       |                          5/5 | estimator dùng chung, test cp1 pass                                           |
| C2       |                        10/10 | CRUD, edit một lần, path containment, chống trùng ID                          |
| C3       |                        15/15 | summary tích luỹ, recent chính xác, giảm 61% prompt ở stress                  |
| C4       |                        10/10 | nhớ cùng thread, quên thread mới, không tạo User.md                           |
| C5       |                        15/15 | đọc lại sau khi khởi động lại instance; prompt gồm profile + summary + recent |
| C6       |                        10/10 | correction thay dòng; câu hỏi, nơi đi họp, câu đùa không ghi đè               |
| C7       |                        10/10 | recall 0/0.5/1, quality 0–5 có công thức, 6 cột                               |
| C8       |                        10/10 | thread recall mới cho từng câu, state tạm, hai lần chạy giống nhau            |
| C9       |                          5/5 | 4 test có assertion thật và qua mutation check, cộng 2 test thêm              |
| C10      |                         9/10 | đủ mục; thiếu hash commit cuối (điền sau khi commit)                          |
| **Tổng** |                   **99/100** |                                                                               |
| Bonus    | B1 +3, B2 0, B3 0 → **3/10** |                                                                               |

Phần còn thiếu: extraction chưa tổng quát cho mọi cách nói; summary không giữ ý trừu tượng; chưa có live mode và decay.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: Claude Code (Anthropic) đọc đề, viết phần lớn code ở `lab/src/`, các test cá nhân, script dò extraction và mutation check, và soạn bản nháp báo cáo này. Mọi số liệu trong báo cáo lấy từ log chạy thật trong `lab/results/`, không có số nào được điền tay.
- **Cách tự kiểm chứng**: chạy `check_frozen` (39/39 OK), autograder 27/27, test cá nhân 7/7, toàn bộ 54/54; chạy benchmark hai lần và so nguyên văn; mutation check bốn biến thể sai; đọc profile cuối của hai dataset để xác nhận fact hiện hành (Huế / MLOps engineer; Đà Nẵng / MLOps engineer).
- **Nguồn tham khảo**: tài liệu trong repo (`docs/contracts.md`, `docs/student_guide.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`) và helper `lab/src/vi_text.py`. Không dùng dịch vụ ngoài hay các demo Mem0/LangGraph.
- **Khó khăn và quyết định thiết kế**: (1) phân biệt nơi ở với địa danh xuất hiện trong correction hoặc nhiễu; giải pháp là luật vị trí ("đứng ngay sau ở/tại/sang") kèm phủ định trong cửa sổ 4 từ và từ khoá nhiễu theo mệnh đề. (2) style trả lời không được bị một câu sau ghi đè hoàn toàn; giải pháp là gộp theo nhóm đặc trưng. (3) Summary phải giữ fact qua nhiều lần nén mà vẫn có kích thước cố định; giải pháp là tách fact có cấu trúc (được cập nhật) khỏi các đoạn ý chính (cửa sổ trượt 6 mục).
