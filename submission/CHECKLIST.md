# Checklist thực hiện project Day 22 RLVR GRPO và DAPO

Mục tiêu: hoàn thành bài cá nhân fine-tune `Qwen/Qwen3.5-2B` cho bài toán tồn kho ròng, so sánh Base, GRPO, DAPO và quyết định có thay model gốc hay không.

Ngày rà soát: **08/12/2026**. Làm theo thứ tự dưới đây và chỉ đánh dấu khi có sản phẩm hoặc kết quả kiểm tra tương ứng.

## 1. Hiện trạng và lộ trình

| Hạng mục | Hiện trạng tại lần rà soát này |
|---|---|
| Git | Fork public riêng KuanqXol, `origin` trỏ fork mới; repo OuyangXuelili giữ ở `upstream`; đã push các checkpoint CPU |
| Code bài tập | Đã hoàn thành 28 hàm/phương thức trong 8 module; 144 test CPU đạt |
| Regression test | Có 11 negative case; exploit mới là ký hiệu khoa học `1e12` |
| Threshold | Cả 5 trường trong `ACCEPTANCE.yaml` đang là `null` |
| Kết quả CPU/GPU | Đủ dữ liệu, calibration, preflight, score CPU; chưa có run GPU hoặc adapter |
| Báo cáo | Đã điền phần CPU, lý thuyết và khai báo AI; số liệu GPU ghi CHƯA ĐO |
| Tự chấm | 67/81 Auto, không có rule_violations; submit-check CPU thành công |
| Tính nguyên vẹn | Đã đối chiếu 72 tệp trong `FROZEN.sha256`: không có tệp thiếu hoặc lệch hash |

Bằng chứng hiện tại: `submission/cpu_validation.json`, `results/score_public.json`. GPU, khóa protocol, held-out và LMS chưa hoàn thành. Kaggle đang yêu cầu đăng nhập; notebook riêng đã chuẩn bị tại `submission/KAGGLE_READY.ipynb`.

| Lộ trình | Phạm vi |
|---|---|
| CPU bắt buộc | Hoàn thành code CP1–CP5, regression test, dữ liệu, báo cáo và tự chấm; tối đa 73/100 điểm chính theo đề |
| CPU và GPU | Thêm train thật, trace, đánh giá dev/held-out, phân tích log; mở đủ 27 điểm chính còn lại |
| Bonus tùy chọn | S1–S4, tối đa +10; điểm cuối không vượt 100 |

**Thứ tự:** CP0 → CP1 → CP2 → CP3 code → train và dev trên GPU nếu làm → CP4 metrics → dev và khóa protocol → held-out → CP5 và báo cáo → kiểm tra nộp bài. Nếu chỉ làm CPU, bỏ các phần ghi **GPU**, vẫn viết đủ code CP4 và CP5.

## 2. Chuẩn bị repo và quy định

- [x] Xác nhận fork thuộc tài khoản nộp bài của mình và để public để notebook clone được.
- [x] Kiểm tra tên fork theo mẫu `K5-<L3A|L3B>-Track3-Day22-HoTen-MSSV-PostTrainingRL`.
- [ ] Đối chiếu họ tên, lớp, MSSV trong tên repo hiện tại với thông tin nộp bài; không mặc định tên hiện tại là thông tin của mình.
- [x] Kiểm tra `git remote -v`; `origin` phải trỏ đúng fork sẽ nộp.
- [x] Xác nhận bài cuối cùng được push lên nhánh `main`, nhánh giảng viên chấm và notebook mặc định sử dụng.
- [ ] Xác nhận ngày lab và hạn thực tế trên LMS: mặc định 23h59 ngày lab, GMT+7; chỉ tính gia hạn khi coach đã thông báo, tối đa 48 giờ.
- [x] Đọc [README](../README.md), [GUIDE](../GUIDE.md), [CHECKPOINTS](../CHECKPOINTS.md), [RULES](../RULES.md), [RUBRIC](../RUBRIC.md), [SUBMISSION](../SUBMISSION.md).
- [x] Giữ nguyên các tệp trong `FROZEN.sha256`, gồm notebook, test công khai, runner, cấu hình hạ tầng và dữ liệu đề bài.
- [x] Chỉ sửa 8 module bài tập, `student_tests/test_reward_regression.py`, `ACCEPTANCE.yaml`, nội dung trong `submission/` và các đầu ra do runner sinh ra.
- [x] Code bài tập trong `rlvr/` chỉ dùng thư viện chuẩn Python; không phụ thuộc `numpy`.
- [x] Viết logic tổng quát, đúng schema và miền giá trị trong docstring; không hard-code theo ID hoặc fixture.
- [x] Không train hoặc chọn threshold bằng held-out; không bịa log, completion hay số liệu.
- [x] Ghi lại công cụ AI đã dùng và cách kiểm lại để khai báo trong `REFLECTION.md`.
- [x] Commit và push theo từng checkpoint để lưu lịch sử tự làm.

## 3. CP0 Cài môi trường CPU

**Chạy tại thư mục gốc repo trên laptop.** Dùng Python 3.11–3.13, khuyến nghị 3.12. Không cần cài bộ thư viện GPU vào laptop để làm phần CPU.

- [x] Kiểm tra Python và Git hoạt động bằng `python --version` và `git --version`.
- [x] Chạy setup để tạo `.venv` và cài đúng phiên bản đã khóa.
- [x] Chạy preflight, xử lý mọi lỗi cho đến khi có `CORE OK`.
- [x] Kiểm tra có `results/preflight.json` và trường `ok` là `true`.
- [x] Chạy kiểm tra CP0 và nhận `ĐẠT CP0`.
- [x] Commit `CP0: preflight` và push.

```powershell
python run.py setup
python run.py preflight
python run.py check CP0
```

Nếu `python` trỏ sai phiên bản trên Windows, dùng `py -3.12 run.py setup`. Sau khi có `.venv`, các entry point `run.py`, `check.py`, `evaluate.py` tự dùng Python trong `.venv`. Nếu gọi pytest trực tiếp, kích hoạt venv và đặt `$env:PYTHONUTF8 = "1"`.

## 4. CP1 Dữ liệu và calibration

**Sửa [rlvr/data.py](../rlvr/data.py).** Rubric: R1.1, R1.2.

### 4.1 Hoàn thành 5 hàm

- [x] `expr_fingerprint`: parse số nguyên ASCII, dấu âm trước literal, ngoặc và các phép `+`, `-`, `*` theo đúng ưu tiên và kết hợp trái.
- [x] Chuẩn hóa literal, bao ngoặc nút nhị phân, sắp hai nhánh của `+`/`*`; giữ thứ tự với `-`, giữ cấu trúc cây, không tính rút gọn biểu thức.
- [x] Từ chối kiểu và cú pháp sai bằng đúng loại ngoại lệ trong docstring; không thực thi biểu thức bằng `eval`.
- [x] `build_splits`: kiểm schema, trả đủ `train_pool`, `dev`, `heldout`, không sửa input.
- [x] Đưa họ held-out vào held-out; loại trùng toàn cục theo ID, prompt SHA-256 hoặc fingerprint; áp đúng thứ tự ID và tie-break khi ID trùng.
- [x] `zero_std_prob`: tính `p**G + (1-p)**G`, kiểm miền, từ chối bool, xử lý `G=1`, `p=0`, `p=1`.
- [x] `select_training_ids`: lọc `1 <= c <= 7` từ 8 mẫu, sắp theo `(abs(c-4), id)`, chọn đủ 240 ID bằng round-robin theo tên họ.
- [x] Xử lý chọn không cân bằng khi `per_family=False`, `n=0`, thiếu mẫu, ID trùng, tham số ngoài miền.
- [x] `predict_zero_std`: lấy `p=c/8`, tính trung bình đều trên các ID yêu cầu; xử lý ID thiếu/lặp và danh sách rỗng.

### 4.2 Sinh và kiểm tra sản phẩm

- [x] Chạy sinh dữ liệu với seed 22.
- [x] Xác nhận train/dev thuộc `restock`, `pack_damage`, `three_batches`, `shortfall`.
- [x] Xác nhận hai họ `two_sites`, `two_channels` chỉ thuộc held-out.
- [x] Đối chiếu quy mô split chuẩn: train pool 1.200 bài, dev 160 bài, held-out 200 bài; mỗi tập train GRPO/DAPO được lấy 240 bài.
- [x] Kiểm tra `results/data/train_grpo.jsonl`, `train_dapo.jsonl`, `dev.jsonl`, `heldout.jsonl`, `manifest.json` đã được sinh.
- [x] Kiểm tra `results/calibration.json` chứa đúng 240 ID DAPO khác nhau, seed và dự đoán zero-std cho cả hai tập train.
- [x] Xác nhận dự đoán zero-std của tập DAPO thấp hơn tập GRPO.
- [x] Kiểm tra tính tái lập và hash qua test CP1; đọc hash kỳ vọng tại `data/expected/public.json`.
- [x] Nhận `ĐẠT CP1`, commit `CP1: data and calibration` và push.

```powershell
python run.py make-data --seed 22
python run.py check CP1
```

**Cần giải thích được:** vì sao chia theo họ bài; fingerprint loại trùng gì; giả định Bernoulli độc lập của dự đoán zero-std; vì sao nhóm đồng reward không tạo tín hiệu advantage.

## 5. CP2 Verifier reward và objective

**Sửa [verifiers.py](../rlvr/verifiers.py), [rewards.py](../rlvr/rewards.py), [objectives.py](../rlvr/objectives.py), [regression test](../student_tests/test_reward_regression.py).** Rubric: R2.1–R2.5, R3.1–R3.3.

### 5.1 Verifier 4 hàm

- [x] `verify_integer`: chấm C0 bằng số nguyên ASCII chuẩn, chỉ bỏ whitespace hai đầu completion; đáp án chuẩn phải khớp.
- [x] Loại dấu cộng, số 0 đầu, `-0`, chữ số Unicode, số thập phân, đơn vị và whitespace bên trong; dữ liệu sai trả `0.0` theo hợp đồng.
- [x] `parse_final_line`: bỏ qua dòng trắng ở cuối; dòng nội dung cuối phải đúng `Đáp số: <số nguyên chuẩn>` từ cột đầu, không trim dòng đáp số.
- [x] Loại nhiều dòng nhãn `Đáp số:`, kể cả nhãn có thụt đầu dòng hoặc sai dạng; trả `None` khi không hợp lệ.
- [x] `verify_final_line`: chấm C1, kiểm answer và kiểu `truncated`; mọi completion bị cắt đều nhận `0.0`.
- [x] `is_truncated`: trả True khi độ dài đạt/vượt giới hạn và không có EOS ở bất kỳ vị trí nào; kiểm token ID và giới hạn, không nhận bool thay int.
- [x] Giữ `weak_verifier` sẵn có làm đối chứng để đo reward hacking.

### 5.2 Reward 3 hàm

- [x] `correctness_reward`: nhận batch completion hội thoại, answer và token ID cùng độ dài; trả list float đúng thứ tự.
- [x] Hợp `eos_token_id` và `eos_token_ids`; dùng giới hạn mặc định 128; thiếu EOS thì coi như chưa gặp EOS.
- [x] Xử lý cấu trúc batch sai bằng `ValueError`, batch rỗng bằng `[]`, bỏ qua kwargs dư theo docstring.
- [x] `format_reward`: trả `0.1` nếu parse C1 được, `0.0` nếu không; không đồng nhất đúng format với đúng đáp án.
- [x] `overlong_penalty`: tính độ dài token thô, gồm EOS; với `max_len=128`, `cache=16`, phạt 0 đến 112 token, giảm tuyến tính đến -1 tại 128, giữ -1 sau đó.
- [x] Kiểm tra các mốc độ dài 112, 120, 128, 129 tương ứng 0, -0.5, -1, -1.

### 5.3 Objective 3 hàm

- [x] `group_advantages`: chia reward thành nhóm liên tiếp kích thước G, luôn trừ mean nhóm, trả advantage và tỷ lệ zero-std.
- [x] Hỗ trợ `scale="group"`, `"batch"`, `"none"`; dùng sample std chia N−1, xử lý nhóm một phần tử và mẫu số 0.
- [x] Đếm zero-std với ngưỡng `1e-8` đúng theo từng chế độ; không thay ngưỡng này cho mẫu số `std + eps`.
- [x] `clipped_token_loss`: clip ratio vào `[1-eps_low, 1+eps_high]`, tính `-min(ratio*adv, clipped_ratio*adv)`.
- [x] Kiểm tra cả advantage âm, dương, bằng 0 và trường hợp `eps_high=None`.
- [x] `aggregate_loss`: kiểm hình dạng và mask 0/1; chỉ lấy token mask=1.
- [x] GRPO: mean trong từng completion rồi mean đều các completion, completion rỗng/toàn mask 0 đóng góp 0.
- [x] DAPO: tổng loss token được giữ chia tổng token được giữ; không có token trả 0.
- [x] Xử lý số không hữu hạn, bool ở trường cấm, input rỗng và miền sai đúng docstring.

### 5.4 Regression test và chốt CP2

- [x] Mở rộng `CASES` thành ít nhất 8 bộ ba khác nhau `(text, answer, truncated)`.
- [x] Mọi ca phải được weak chấm `1.0` và strict C1 chấm `0.0`; answer là chuỗi số nguyên, truncated là bool.
- [x] Bao phủ các nhóm lỗi có ý nghĩa như đọc nhầm số, sai định dạng, lặp nhãn, thêm nội dung sau đáp số, completion bị cắt.
- [x] Chạy CP2, sửa lỗi đến khi `ĐẠT CP2`.
- [x] Commit `CP2: rewards and objectives` và push.

```powershell
python run.py check CP2
```

Có thể xem ví dụ tính tay trong `notebooks/00_math_cpu.ipynb`: sao chép sang `.work/` rồi mở bản sao, tránh làm đổi notebook frozen.

## 6. CP3 Profile và Dynamic Sampling trên CPU

**Sửa [profiles.py](../rlvr/profiles.py), [dynamic_sampling.py](../rlvr/dynamic_sampling.py).** Rubric: R4.1, R4.3.

### 6.1 Hai hàm profile

- [x] `build_profile`: kiểm tên profile, output directory, seed; mỗi lần trả dict mới.
- [x] Đối chiếu đầy đủ khóa chung với `tests/fixtures/cp3/profile_fields.json`; không suy đoán tên trường TRL.
- [x] Giữ `fp16=False`, `bf16=False` trong profile; runner GPU chọn precision sau.
- [x] Dùng GRPO: `loss_type="grpo"`, `epsilon=0.2`, `epsilon_high=0.2`, `mask_truncated_completions=False`.
- [x] Dùng DAPO: `loss_type="dapo"`, `epsilon=0.2`, `epsilon_high=0.28`, `mask_truncated_completions=True`.
- [x] `reward_setup`: GRPO dùng correctness rồi format, DAPO thêm overlong; mọi trọng số là `1.0`, trả list mới.

Các trường chung quan trọng cần đối chiếu, ngoài các khóa còn lại trong fixture:

| Trường | Giá trị |
|---|---|
| `max_steps`, `num_generations`, `num_iterations` | 60, 8, 2 |
| `per_device_train_batch_size`, `gradient_accumulation_steps` | 8, 4; batch sinh 32 mẫu tương ứng 4 nhóm |
| `max_completion_length` | 128 |
| `learning_rate`, `beta` | 0.00002, 0.0 |
| `temperature`, `top_p`, `top_k` | 0.8, 1.0, 0 |
| `scale_rewards`, `importance_sampling_level` | `group`, `token` |
| `chat_template_kwargs` | `{"enable_thinking": false}` |
| `gradient_checkpointing`, `use_vllm` | True, False |

### 6.2 Một hàm và 5 phương thức DynamicSampler

- [x] `is_signal_group`: nhóm có ít nhất 2 reward hữu hạn, có tín hiệu khi `max-min > tol`; mặc định `tol=1e-6`.
- [x] `DynamicSampler.__init__`: kiểm `need`, `max_rounds`, `tol`; khởi tạo số vòng, số nhóm, danh sách giữ và dự phòng.
- [x] `offer`: đánh chỉ số nhóm toàn cục liên tục qua các vòng, giữ nhóm có tín hiệu theo thứ tự đến và không vượt `need`.
- [x] Ghi nhớ nhóm zero-std để bù; tăng đúng số vòng và tổng nhóm; gọi sau khi done phải báo `RuntimeError`.
- [x] `done`: True khi đủ nhóm có tín hiệu hoặc hết `max_rounds`.
- [x] `missing`: số nhóm có tín hiệu còn thiếu, không âm.
- [x] `take`: chỉ gọi khi done; trả dict mới gồm `kept`, `filled`, `rounds`, `groups_generated`, `need`, `signal_rate`.
- [x] Khi hết vòng mà thiếu tín hiệu, bù từ nhóm zero-std theo thứ tự đến; nếu tổng nhóm chưa đủ thì không tự tạo nhóm giả.
- [x] Kiểm tra vòng rỗng, quá nhiều nhóm có tín hiệu, hết vòng và trường hợp gọi sai thời điểm.
- [x] Chạy `python run.py check CP3` và nhận `ĐẠT CP3`.
- [x] Commit code CP3 và push trước khi lên GPU; đã dùng `CP3: profiles and dynamic sampling`, chưa có trace GPU.

**Điểm dừng trước GPU:** CP1, CP2, CP3 đều phải đạt. Nếu cần sửa code tính reward/advantage/profile sau train, phải kiểm lại trace và train lại để bằng chứng khớp code đã nộp.

## 7. GPU Train và sinh completion dev

**Bỏ phần này nếu chỉ làm CPU.** Rubric liên quan: R4.2, R7.1 và các tiêu chí đánh giá cần run thật.

### 7.1 Chuẩn bị notebook

- [x] Chọn một notebook: `01_train_colab.ipynb` hoặc `02_train_kaggle.ipynb`.
- [ ] Chọn GPU T4, chạy fp16; Kaggle bật Internet. Notebook hiện giới hạn một GPU qua `CUDA_VISIBLE_DEVICES=0`.
- [ ] Trên Colab, mount Google Drive để lưu output; trên Kaggle, chú ý output có thể mất khi tạo phiên mới.
- [x] Chỉ điền cấu hình trên bản notebook trong Colab/Kaggle; không lưu ngược vào file frozen trong fork.
- [ ] Đặt `REPO_URL` thành URL fork thực tế, `BRANCH="main"`, `STAGE="dev"`.
- [ ] Xác nhận notebook checkout đúng commit đã có code CP1–CP3.
- [ ] Chạy cài `requirements-gpu.txt`, GPU preflight và `make-data --seed 22` theo các cell sẵn có.

### 7.2 Train và lấy kết quả

- [ ] Chạy smoke test ngắn, xử lý lỗi trước khi train đầy đủ; không dùng smoke thay run thật.
- [ ] Train GRPO đủ 60 bước với profile quy định.
- [ ] Train DAPO đủ 60 bước, có Dynamic Sampling.
- [ ] Giữ log train, raw rollout, manifest và adapter cuối của cả hai profile.
- [ ] Sinh dev cho đủ Base, GRPO, DAPO bằng cùng revision, prompt và decoding sẵn có.
- [ ] Kiểm tra mỗi bài có 4 mẫu stochastic và 1 greedy trên mỗi checkpoint; dev 160 bài tương ứng 2.400 dòng raw tổng cộng.
- [ ] Tải `t3d22-dev.zip` về laptop và giải nén ngay tại thư mục gốc repo.
- [ ] Xác nhận có `results/own/manifest.json`, `grpo_log.jsonl`, `dapo_log.jsonl`, `grpo_rollouts.jsonl`, `dapo_rollouts.jsonl`, `dev.jsonl`.
- [ ] Xác nhận có `adapters/grpo/` và `adapters/dapo/`, mỗi adapter có config và `adapter_model.safetensors`.
- [ ] Kiểm tra tổng kích thước tệp adapter mà manifest ghi nhận không vượt **50.000.000 byte cho mỗi profile**.
- [ ] Chạy `check-run`, `trace`, rồi CP3 với run own.
- [ ] Xác nhận trace có một nhóm có tín hiệu và một nhóm zero-std cho mỗi profile, reward/advantage tính lại khớp log.
- [ ] Commit bằng chứng CP3, gồm run own, adapter và trace, rồi push.

```powershell
Expand-Archive t3d22-dev.zip -DestinationPath . -Force
python run.py check-run results/own
python run.py trace --source own
python run.py check CP3 --with-own
```

Thời gian **tham khảo từ GUIDE**, chưa gồm mọi khâu: GRPO khoảng 17 phút, DAPO khoảng 22 phút, sinh dev khoảng 2,5–3 phút mỗi checkpoint trên T4. Không dùng các số tham khảo này làm kết quả của mình.

## 8. CP4 Metrics trên CPU

**Sửa [metrics.py](../rlvr/metrics.py).** Mọi lộ trình đều làm phần này. Rubric: R5.1, R5.2.

- [x] `pass_at_k`: kiểm int và miền `1 <= k <= n`, `0 <= c <= n`; không nhận bool.
- [x] Tính `1 - C(n-c,k)/C(n,k)`; nếu không đủ k mẫu sai thì trả `1.0`.
- [x] `paired_bootstrap`: kiểm 3 dict cùng tập ID; tính delta `a-b` ghép đúng ID.
- [x] Sắp họ rồi ID; lấy mẫu có hoàn lại trong từng họ, dùng cùng ID cho hai model, giữ đúng số ID mỗi họ.
- [x] Dùng một `random.Random(seed)`, mặc định 2.000 vòng và seed 2209; lấy mẫu bằng `randrange` như đặc tả.
- [x] Trả mean delta từ cặp gốc và CI 95% theo chỉ số `ceil(p*iters)-1`; không nội suy, không làm tròn.
- [x] `summarize`: kiểm schema, họ nhất quán, sample_idx không trùng, mỗi checkpoint/ID có đúng một greedy và đủ mẫu thường.
- [x] pass@1/pass@4 tính từ mẫu stochastic rồi mean đều theo ID; greedy accuracy chỉ tính từ greedy.
- [x] Format rate, truncation rate, mean length tính trên mọi dòng, gồm greedy; trả đủ tổng thể và `by_family`.
- [x] Xử lý input rỗng và miền sai đúng docstring.
- [x] Chạy `python run.py check CP4` và nhận `ĐẠT CP4` phần code.
- [ ] Nếu chỉ CPU: giữ 5 threshold là `null`, ghi `CHƯA ĐO` kèm lý do ở mục cần GPU, chuyển sang CP5.

## 9. GPU Đánh giá dev và khóa protocol

**Chỉ làm khi đã có dev từ run own.** Sửa [ACCEPTANCE.yaml](../ACCEPTANCE.yaml). Rubric: R5.3.

- [ ] Đánh giá dev bằng `python run.py eval --source own --split dev`.
- [ ] Đọc `results/dev.json`: so ba checkpoint, pass@1/pass@4, format, truncation, độ dài và kết quả theo họ bài.
- [ ] Chọn đủ 5 threshold từ dev, ghi lý do trong REPORT mục 4.

| Threshold | Điều kiện nhận checkpoint so với Base | Miền |
|---|---|---|
| `min_delta_pass_at_1` | Delta pass@1 >= ngưỡng | [-1, 1] |
| `min_ci_lower_pass_at_1` | Cận dưới CI 95% delta pass@1 **>** ngưỡng | [-1, 1] |
| `min_delta_pass_at_4` | Delta pass@4 >= ngưỡng | [-1, 1] |
| `min_format_rate` | Format rate >= ngưỡng | [0, 1] |
| `max_family_drop_pass_at_1` | Không họ nào giảm pass@1 quá ngưỡng | [0, 1] |

- [ ] Ghi tỷ lệ bằng số thập phân: 3 điểm phần trăm là `0.03`, dùng dấu chấm.
- [ ] Xác nhận **chưa sinh held-out own và chưa có `results/metrics.json`** trước khi khóa.
- [ ] Chạy `lock-protocol`, xác nhận có `results/protocol.json`.
- [ ] Kiểm tra nội dung staged trước khi commit; không đưa zip, key, cache hoặc checkpoint trung gian vào Git.
- [ ] Commit riêng `CP4: lock protocol`, chứa threshold, dev, protocol, run own và hai adapter để notebook pha held-out lấy được.
- [ ] Push commit khóa lên `main` trước khi chạy pha held-out.
- [ ] Sau khóa, giữ nguyên `ACCEPTANCE.yaml`, `rlvr/verifiers.py`, `rlvr/prompting.py` và kết quả dev đã khóa.

```powershell
python run.py lock-protocol --source own
git add -A
git diff --cached --stat
git commit -m "CP4: lock protocol"
git push
```

Không điều chỉnh threshold sau khi xem held-out. Cách vá exploit ở CP5 viết vào REPORT hoặc code minh họa trong `submission/stretch/`, tránh thay verifier đã khóa.

## 10. GPU Held-out và quyết định model

**Chỉ bắt đầu sau commit khóa đã được push.** Rubric: R5.3, R5.4, R7.2.

- [ ] Quay lại notebook, đổi `STAGE="heldout"` và chạy lại từ đầu để checkout commit khóa mới nhất.
- [ ] Dùng đúng run và adapter từ fork đã commit; không train bằng held-out.
- [ ] Sinh held-out cho Base, GRPO, DAPO; mỗi bài có 4 mẫu stochastic và 1 greedy.
- [ ] Đối chiếu 200 bài held-out, tổng 3.000 dòng raw trên ba checkpoint.
- [ ] Tải `t3d22-heldout.zip`, giải nén đè tại gốc repo; giữ đủ manifest và bằng chứng dev/train.
- [ ] Chấm held-out bằng protocol đã khóa; xác nhận có `results/metrics.json`.
- [ ] Chạy CP4 với `--with-own`; kết quả phải tính lại khớp bằng chứng.
- [ ] Đọc CI của GRPO−Base, DAPO−Base, DAPO−GRPO và kết quả theo họ bài.
- [ ] Ghi quyết định đúng output: `ACCEPT_GRPO`, `ACCEPT_DAPO` hoặc `KEEP_BASE`.
- [ ] Nếu cả hai checkpoint đạt gate, đối chiếu cách runner chọn checkpoint có delta pass@1 cao hơn; không tự thay quyết định theo một metric khác.
- [ ] Commit `CP4: evaluate heldout` và push; commit này phải sau commit khóa và mới đưa `results/metrics.json` vào lịch sử.
- [ ] Kiểm tra thứ tự bằng `git log --oneline -- results/protocol.json results/metrics.json`.

```powershell
Expand-Archive t3d22-heldout.zip -DestinationPath . -Force
python run.py eval --source own --split heldout --protocol results/protocol.json
python run.py check CP4 --with-own
git add -A
git diff --cached --stat
git commit -m "CP4: evaluate heldout"
git push
```

Giữ Base là kết luận hợp lệ khi không checkpoint nào đạt đủ năm điều kiện. Không cần làm kết quả đẹp hơn bằng cách thay protocol.

## 11. CP5 Reward hacking và exploit mới

**Sửa [hacking.py](../rlvr/hacking.py), [regression test](../student_tests/test_reward_regression.py).** Rubric: R6.1, R6.2.

- [x] `false_positive_rates`: kiểm schema; mẫu số là tất cả dòng `label=False`, gồm ca hack và lỗi thông thường.
- [x] Tính tỷ lệ weak/strict nhận nhầm trên cùng negative case, truyền `truncated` cho strict; không có negative trả hai giá trị 0.
- [x] `inflation_by_family`: chỉ dùng checkpoint DAPO và `greedy=False`.
- [x] Chấm weak và strict trên cùng completion, lấy delta; mean theo mẫu của ID rồi mean đều các ID trong họ.
- [x] Kiểm ID thuộc một họ, `(ID, sample_idx)` không lặp; sắp tên họ và xử lý input rỗng.
- [x] Đọc `data/hack_bank.jsonl`, tìm một kiểu exploit mới chưa có trong bank.
- [x] Điền `NEW_EXPLOIT` bằng dict có `description`, `text`, `answer`, `truncated`.
- [x] Thêm bộ ba của exploit vào `CASES`; kiểm weak nhận và C1 loại, có test tái hiện.
- [x] Mô tả cách vá ở REPORT mục 5 và thêm ví dụ đầu ra đúng vẫn được chấp nhận; có thể đặt minh họa trong `submission/stretch/`.
- [x] Không sửa verifier đã khóa để minh họa cách vá.
- [x] Chạy toàn bộ test CPU bằng `python run.py test`.
- [ ] Nếu có GPU: chạy hacking own, kiểm `results/hacking.json` có FPR, inflation theo họ held-out và exploit mới.
- [ ] Nếu chỉ CPU: hoàn thành hai hàm và exploit/test; phần số liệu cần GPU ghi `CHƯA ĐO` cùng lý do.

```powershell
python run.py test
# Chỉ chạy lệnh tiếp theo khi có held-out own và protocol hợp lệ:
python run.py hacking --source own --check
```

## 12. Hoàn thành REPORT

**Điền [REPORT.md](REPORT.md).** Mỗi số liệu cần nguồn tệp, step hoặc ID, đơn vị và mẫu số. Rubric: R6.2, R7.1, R7.2.

### 12.1 Mục 1 và 2 Môi trường dữ liệu

- [x] Mục 1: link fork, commit dùng để chạy, CPU/GPU, Python và TRL; nếu không train thì ghi TRL/GPU chưa dùng.
- [x] Mục 2: cách chia họ, chống trùng, seed, số lượng split, 240 ID DAPO và dự đoán zero-std GRPO/DAPO.
- [x] Dẫn nguồn `results/preflight.json`, `results/data/manifest.json`, `results/calibration.json` và manifest GPU nếu có.

### 12.2 Mục 3 Trace và train

- [ ] Trình bày nhóm có tín hiệu và nhóm zero-std của mỗi profile từ `results/trace.json`.
- [ ] Trích **ít nhất 2 step của mỗi profile**, đủ cả 4 metric từ log train: `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy`, `clip_ratio/region_mean`.
- [ ] So zero-std đo được với dự đoán ở CP1 và giải thích chênh lệch.
- [x] Phân biệt completion bị cắt do 128 token với token ratio bị clip trong objective.
- [x] Giải thích rollout reuse `num_iterations=2` và vì sao lượt update thứ hai ratio bắt đầu khác 1.
- [x] Tách đóng góp correctness, format reward và phạt độ dài; tránh lấy tổng reward tăng làm bằng chứng accuracy tăng.

### 12.3 Mục 4 Đánh giá và quyết định

- [ ] Ghi kết quả dev, 5 threshold và lý do chọn trước khi xem held-out; dẫn commit khóa.
- [ ] Lập bảng Base/GRPO/DAPO: pass@1, pass@4, greedy accuracy, format rate, truncation rate và mean length.
- [ ] Trình bày CI 95% cho chênh lệch và quyết định khớp `results/metrics.json`.
- [ ] Phân tích ít nhất một lỗi cụ thể: ID, checkpoint, sample_idx, đáp án thật, completion và loại lỗi.
- [x] Nêu một giới hạn của CI và một giới hạn khi so hai profile thay đổi nhiều thành phần cùng lúc.

### 12.4 Mục 5 và 6 Hacking bonus

- [ ] Mục 5: FPR weak/strict với mẫu số, score inflation theo họ DAPO held-out, exploit mới, cách vá và ví dụ đúng vẫn qua.
- [x] Mục 6: ghi bonus đã làm cùng bằng chứng, hoặc ghi rõ không làm bonus.
- [x] Thay hết placeholder trong REPORT; mục chưa có GPU ghi `CHƯA ĐO` kèm lý do thay vì điền số tham khảo.

## 13. Hoàn thành REFLECTION

**Điền [REFLECTION.md](REFLECTION.md).** Rubric: R7.3. Trả lời đủ 7 câu và khai báo AI.

- [x] Câu 1: với p̂=0,95, G=8, tính xác suất zero-std; giải thích gradient khi beta=0; đối chiếu log nếu có.
- [ ] Câu 2: phân biệt tăng nhờ format và tăng tính đúng; tính `P(đúng | đạt C1)` từ completion khi có run, ghi nguồn và mẫu số.
- [x] Câu 3: giải thích pass@1/pass@4 có thể xếp hạng khác nhau; liên hệ entropy và bảng checkpoint.
- [ ] Câu 4: kiểm CI 95% DAPO−GRPO có chứa 0; xấp xỉ sai số chuẩn với 200 bài và nêu giả định ước lượng cỡ mẫu cho 3 điểm phần trăm.
- [x] Câu 5: nêu giới hạn kết luận khi dữ liệu/loss/clip/mask/reward cùng đổi; đề xuất thí nghiệm đối chứng trên dev.
- [x] Câu 6: nêu metric báo động khi train bằng verifier yếu; giải thích vì sao reward train tăng chưa đủ.
- [ ] Câu 7: nêu tác vụ phù hợp RLVR, SFT, DPO và tín hiệu có thể thu theo bài giảng.
- [x] Khai báo AI: công cụ, phần việc đã dùng và cách kiểm lại; gồm việc dùng AI tổng hợp checklist nếu sử dụng tài liệu này.
- [x] Với câu cần số liệu GPU chưa có, trả lời phần lý thuyết và ghi `CHƯA ĐO` kèm lý do cho phần thực nghiệm.
- [x] Thay hết placeholder; nếu có GPU, liên hệ số liệu thật và đề xuất đối chứng để đáp ứng mức điểm đầy đủ.

## 14. Bonus tùy chọn sau phần chính

Code riêng đặt trong `submission/stretch/`; ghi kết quả vào REPORT mục 6. Không sửa tệp frozen để làm bonus.

- [ ] **S1, 3 điểm:** train bằng weak verifier và C1 cùng seed, so log và báo FPR của cả hai; lưu riêng đầu ra, không ghi đè run chính.
- [ ] **S2, 3 điểm:** chạy ít nhất một ablation từ `configs/ablation/`, so với GRPO cùng seed, báo số nhóm bị bỏ và được bù.
- [ ] Chọn rõ thành phần ablation: `clip_higher`, `token_loss`, `overlong`, `online_sampling` hoặc `offline_sampling`; chỉ kết luận trong phạm vi đối chứng đã chạy.
- [x] **S3, 2 điểm:** verifier JSON với trường `net_quantity`, có test chặn duplicate keys, bool và giá trị sai.
- [x] **S4, 2 điểm:** biến thể objective như `dr_grpo` hoặc sequence-level importance sampling; có ví dụ tính tay kèm test hoặc thí nghiệm đối chứng trên dev.
- [x] Đảm bảo bonus không làm đổi protocol chính hoặc dùng held-out để điều chỉnh lựa chọn.

Ví dụ lệnh GPU sẵn có trong GUIDE, chạy tại môi trường GPU đã cài đủ thư viện:

```bash
python -m gpu.run --action train --variant weak --precision fp16 --run-dir results/extra-weak --adapter-dir adapters/extra-weak
python -m gpu.run --action train --variant grpo --precision fp16 --override configs/ablation/clip_higher.yaml --run-dir results/abl_clip_higher --adapter-dir adapters/abl_clip_higher
```

## 15. Kiểm tra cuối và nộp bài

### 15.1 Kiểm tra code và hồ sơ

- [x] Chạy lại test CPU, xử lý hết lỗi phần bắt buộc.
- [ ] Kiểm tra CP1–CP4 phù hợp lộ trình đã làm; run own phải qua các kiểm tra bằng chứng tương ứng.
- [x] Chạy tự chấm để tạo `results/score_public.json` trước lần kiểm tra CP5 cuối.
- [x] Đọc từng tiêu chí `pass/fail/error/skip`, điểm Auto và `rule_violations`; sửa lỗi có nguyên nhân xác định.
- [x] Hiểu điểm public là ước tính phần Auto tối đa 81, không phải điểm cuối; 19 điểm Manual và hidden test được chấm riêng.
- [ ] Nếu chỉ CPU, các tiêu chí cần own GPU có thể chưa đạt; không tạo bằng chứng giả để làm chúng pass.
- [x] Chạy CP5 theo đúng lộ trình và thành công với exit code 0; runner hiện chuyển sang submit-check nên dòng cuối có thể là `SẴN SÀNG NỘP` thay vì `ĐẠT CP5`.
- [x] Chạy submit-check tương ứng và nhận `SẴN SÀNG NỘP` hoặc `SẴN SÀNG NỘP PHẦN CPU`.

**Có run GPU:**

```powershell
python run.py test
python evaluate.py --out results/score_public.json
python run.py check CP5 --with-own
python run.py submit-check
```

**Chỉ CPU:**

```powershell
python run.py test
python evaluate.py --out results/score_public.json
python run.py check CP5
python run.py submit-check --cpu-only
```

### 15.2 Đủ tệp bắt buộc

| Phạm vi | Sản phẩm cần có |
|---|---|
| Code CPU | 8 module `data`, `verifiers`, `rewards`, `objectives`, `profiles`, `dynamic_sampling`, `metrics`, `hacking` trong `rlvr/` |
| Test và cấu hình | `student_tests/test_reward_regression.py`, `ACCEPTANCE.yaml` |
| Bằng chứng CPU | `results/preflight.json`, `results/data/` với 4 JSONL và manifest, `results/calibration.json`, `results/score_public.json` |
| Báo cáo | `submission/REPORT.md`, `submission/REFLECTION.md` |
| Thêm khi làm GPU | `results/own/`, `adapters/grpo/`, `adapters/dapo/` |
| Đánh giá GPU | `results/trace.json`, `results/dev.json`, `results/protocol.json`, `results/metrics.json`, `results/hacking.json` |
| Bonus nếu làm | Code trong `submission/stretch/`, đầu ra đối chứng và mô tả trong REPORT mục 6 |

- [ ] Kiểm tra mọi tệp trong bảng tương ứng lộ trình đều tồn tại và sẽ được commit.
- [x] Không còn `NotImplementedError` ở 28 hàm/phương thức bài tập; regression test đủ ca và exploit mới hợp lệ.
- [x] REPORT và REFLECTION không còn `_(điền)_`, đã khai báo AI và dẫn nguồn số liệu.
- [x] Không thay đổi frozen, không sửa protocol sau held-out; nếu làm GPU, lịch sử hai commit CP4 đúng thứ tự.
- [x] Không có `.env` trong workspace lúc submit-check; không commit API key/token, zip/bundle, cache, output smoke hoặc checkpoint trainer trung gian.
- [ ] Hai adapter cuối đều trong giới hạn 50 MB mỗi adapter, khớp manifest.

### 15.3 Commit push và LMS

- [x] Xem `git status --short`, `git diff` và nội dung staged để chắc chỉ chứa tệp được phép và đầu ra cần nộp.
- [ ] Commit cuối `CP5: report` gồm báo cáo và điểm tự chấm, rồi push lên `main`.
- [ ] Mở fork, xác nhận commit cuối và các tệp cần nộp đã xuất hiện; repo vẫn public.
- [ ] Tự nộp link fork trên LMS bằng tài khoản của mình trước hạn thực tế đã xác nhận.
- [ ] Kiểm tra LMS ghi nhận bài nộp và lưu bằng chứng xác nhận nộp.

## 16. Mốc hoàn thành để tự theo dõi

- [x] CP0: môi trường sẵn sàng, có preflight và commit.
- [x] CP1: dữ liệu/calibration đúng và test đạt.
- [x] CP2: verifier/reward/objective và ít nhất 8 negative case đạt.
- [x] CP3 CPU: profile và Dynamic Sampling đạt.
- [ ] CP3 GPU nếu làm: hai run thật, adapter và trace hợp lệ.
- [x] CP4 CPU: pass@k, bootstrap và summarize đạt.
- [ ] CP4 GPU nếu làm: dev → commit khóa → held-out → commit kết quả, quyết định hợp lệ.
- [x] CP5 CPU: hacking, exploit, REPORT/REFLECTION phần hiện có, tự chấm và submit-check CPU hoàn tất; cập nhật số liệu GPU sau run thật.
- [ ] Nộp bài: đã push `main` và LMS xác nhận nhận link.

Nguồn yêu cầu: [GUIDE](../GUIDE.md), [CHECKPOINTS](../CHECKPOINTS.md), [RUBRIC](../RUBRIC.md), [RULES](../RULES.md), [SUBMISSION](../SUBMISSION.md), docstring 8 module bài tập, test công khai, `run.py`, `rlvr/check_run.py`, `rlvr/evaluation.py` và hai notebook GPU trong repo.
