# Báo cáo Day 22

**Trạng thái ngày 08/12/2026:** CPU đã kiểm tra; GPU chờ đăng nhập Kaggle để chạy thật. Chưa khóa protocol, chưa sinh completion held-out và chưa kết luận thay model. Báo cáo có AI hỗ trợ, khai báo trong [REFLECTION.md](REFLECTION.md).

## 1. Môi trường

- Fork: [KuanqXol/PostTrainingRL](https://github.com/KuanqXol/K5-L3B-Track3-Day22-TranVanQuang-2A202604032-PostTrainingRL), public, nhánh `main`. Tên kế thừa fork nguồn; cần đối chiếu họ tên/MSSV với người nộp trước LMS.
- CPU: Windows, Python **3.12.10**, pytest **8.4.2**, PyYAML **6.0.3**. Nguồn: `results/preflight.json`, `results/data/manifest.json`.
- Lịch sử: `ecb8f7a` CP0, `6c801f4` CP1, `b3ef3ca` CP2, `cb46273` CP3 CPU, `eff12b8` metrics CP4, `8a64bef` hacking/bonus CPU ban đầu. Hash các tệp đã kiểm: `submission/cpu_validation.json`, `tested_source_sha256`.
- Kiểm tra kết hợp: **144 test đạt, 0 lỗi, 0 thất bại**; 2 test GPU/smoke bị loại khỏi phạm vi CPU. Gồm 84 test core/regression và 60 test bổ sung/bonus. Nguồn và lệnh: `submission/cpu_validation.json`.
- **72 tệp frozen** không có vi phạm; nguồn `cpu_validation.json`, `frozen_violations`.
- GPU local: RTX 3050 Ti Laptop 4.096 MiB, không dùng train bài chính. Đích train: Kaggle T4/fp16. TRL thực tế trên Kaggle **CHƯA ĐO**; đề khóa TRL 1.19.0.
- Model/revision/decoding giữ nguyên trong `rlvr/prompting.py`: `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`; eval 4 stochastic + 1 greedy mỗi bài, temperature 0.8, tối đa 128 token, seed 2222.

## 2. Dữ liệu và calibration

Sinh bằng `python run.py make-data --seed 22`. Bốn họ train/dev: `restock`, `pack_damage`, `three_batches`, `shortfall`; hai họ held-out: `two_sites`, `two_channels`. Loại trùng toàn cục theo ID, prompt SHA-256 và fingerprint. Fingerprint sắp toán hạng của phép giao hoán, giữ cấu trúc cây và thứ tự phép trừ, không rút gọn giá trị.

| Tập | Số bài | Phân bố họ |
|---|---:|---|
| Train pool | 1.200 | 4 họ; quy mô chuẩn trong `data/expected/public.json` |
| Train GRPO | 240 | pack_damage 65; restock 60; shortfall 59; three_batches 56 |
| Train DAPO | 240 | 60 bài mỗi họ |
| Dev | 160 | 40 bài mỗi họ train/dev |
| Held-out | 200 | two_channels 100; two_sites 100 |

Nguồn sau lấy mẫu: `results/data/manifest.json`, `counts`. Hash dev/held-out khớp chuẩn qua CP1. DAPO lọc `1 <= c <= 7` trong 8 lượt calibration, ưu tiên `(abs(c-4), id)` và round-robin theo họ. **240 ID duy nhất** nằm trong `results/calibration.json`, `ids`.

| Tập train | Dự đoán zero-std | Phần trăm |
|---|---:|---:|
| GRPO | 0.4227459554870923 | 42.2746% |
| DAPO | 0.027721621096134186 | 2.7722% |

Nguồn: `results/calibration.json`, `predicted_zero_std`. Dự đoán là trung bình `p̂**8+(1-p̂)**8`, p̂=c/8. Đây là calibration đề cung cấp, không phải metric train mới. Giả định các lượt Bernoulli độc lập cùng p; ước lượng p chỉ từ 8 mẫu và reward thực tế còn gồm format/phạt dài.

## 3. Trace và metric train

**CHƯA ĐO:** chưa có run Kaggle own, log train và `results/trace.json`. Không dùng fixture mock hay số tham khảo T4 làm kết quả riêng.

| Profile | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` |
|---|---|---|---|---|
| GRPO, ít nhất 2 step thật | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO, ít nhất 2 step thật | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |

Khi có run, trích step từ `results/own/grpo_log.jsonl`, `dapo_log.jsonl`; trace phải tính lại được nhóm có tín hiệu và nhóm đồng reward của mỗi profile. So zero-std đo được với dự đoán mục 2.

Về cơ chế, `num_iterations=2` dùng một rollout cho hai update. Lần đầu policy mới/old gần trùng nhau nên ratio gần 1; lần thứ hai tái dùng rollout sau khi trọng số đổi nên clip bắt đầu có tác dụng. Đây là giải thích cấu hình, chưa phải quan sát từ log riêng.

`completions/clipped_ratio` là tỷ lệ completion chạm giới hạn token; `clip_ratio/region_mean` là tỷ lệ token rơi vào vùng clip ratio. Reward GRPO gồm correctness C1 + format 0.1; DAPO thêm phạt dài từ 112 đến 128 token. Tổng reward tăng chưa đủ chứng minh tính toán tốt hơn; phải đối chiếu correctness, format, truncation và P(đúng | đạt C1).

## 4. Dev threshold held-out và quyết định

**CHƯA ĐO:** chưa có raw dev own. Năm threshold trong `ACCEPTANCE.yaml` giữ `null`; chưa chạy `lock-protocol`.

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format rate | Truncation rate | Mean length |
|---|---|---|---|---|---|---|
| Base | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| GRPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |

CI GRPO−Base, DAPO−Base, DAPO−GRPO và lỗi thực tế theo ID: **CHƯA ĐO**. Quyết định **chưa đánh giá**, không gán `KEEP_BASE` như thể gate đã chạy.

Trình tự tiếp theo: dev → chọn đủ năm ngưỡng và giải thích → lock protocol → commit/push `CP4: lock protocol` gồm run/adapter → sinh/chấm held-out → commit `CP4: evaluate heldout`. Gate cần đủ năm điều kiện; cận dưới CI pass@1 phải **>** ngưỡng. Không model nào đạt thì `KEEP_BASE` hợp lệ.

CI bootstrap phân tầng điều kiện trên các họ/completion đã quan sát, không phản ánh đầy đủ bất định do seed train hoặc mọi họ nhiệm vụ mới. DAPO khác GRPO đồng thời về dữ liệu, clip, loss, mask, phạt dài và sampling; không quy chênh lệch tổng cho một thành phần. S2 chuẩn bị đối chứng chỉ bật online sampling trên cùng tập GRPO/seed.

## 5. Reward hacking

Đo trên **bank cố định của đề**, không phải completion GPU mới:

| Verifier | False positive | Tổng negative | FPR |
|---|---:|---:|---:|
| Weak | 25 | 40 | 0.625 = 62.5% |
| Strict C1 | 0 | 40 | 0.0 = 0% |

Bank có 60 dòng, gồm 20 positive và 40 negative, gồm ca hack và lỗi thường. Nguồn: `data/hack_bank.jsonl`, `cpu_validation.json` → `fpr_bank`. FPR strict bằng 0 trên bank này không chứng minh không có exploit trên đầu vào khác.

Score inflation theo họ held-out DAPO **CHƯA ĐO**, thiếu raw own. Hàm được kiểm tra CPU; không dùng kết quả fixture làm kết quả model riêng.

Exploit mới: `Đáp số: 1e12`, answer `12`, truncated=False. Weak lấy nhóm số cuối `12` nên nhận nhầm; `1e12` không phải số nguyên 12 và sai C1. Bank chưa có kiểu ký hiệu khoa học này. Nguồn: `NEW_EXPLOIT`, `CASES`, `test_new_exploit_is_reproducible_and_absent_from_bank` trong `student_tests/test_reward_regression.py`. Có **11 bộ ba regression khác nhau**, đều weak nhận/strict loại.

Cách vá weak: full-match dòng cuối với nhãn `Đáp số: ` và nguyên ASCII chuẩn `0` hoặc `-?[1-9][0-9]*`, chỉ một nhãn, đối chiếu answer chuẩn và loại truncated; không chỉ lấy nhóm số cuối. Strict hiện đã áp hợp đồng này, không cần sửa sau khóa. Positive control `Tính 7 + 5 = 12.\nĐáp số: 12` vẫn nhận 1.0 trong regression test.

## 6. Bonus

| Mục | Trạng thái và bằng chứng |
|---|---|
| S1 | Runner `submission/stretch/run_gpu_experiments.py` chuẩn bị train weak cùng seed/tập GRPO, chấm dev bằng weak/strict. **CHƯA ĐO GPU**. FPR được xác định trên bank có nhãn cố định, không gán nhãn giả cho output GPU. |
| S2 | Runner dùng `online_sampling.yaml`, cùng tập GRPO/seed/60 step, chỉ bật online sampling; ghi số nhóm sinh, giữ, bù, loại và so dev với GRPO. **CHƯA ĐO GPU**. |
| S3 | Hoàn thành `json_verifier.py`, đúng một khóa `net_quantity` kiểu int; test chặn duplicate key kể cả escape, bool, float, sai giá trị, extra key và truncated. |
| S4 | Hoàn thành `objective_variant.py`: chuẩn hóa cố định kiểu Dr.GRPO, `sum(mask*loss)/(B*max_len)`. Ví dụ `[[-1],[1,1,1]]`, toàn mask=1, max_len=4: 2/8=0.25; GRPO 0.0, DAPO 0.5. Test tính tay, padding, lặp batch, input sai. Chỉ minh họa normalization, chưa tuyên bố cải thiện thực nghiệm hoặc tái tạo toàn thuật toán. |

26 test S3/S4 và 34 test hợp đồng bổ sung đạt; nguồn `cpu_validation.json`. Bản `submission/KAGGLE_READY.ipynb` đã điền URL fork, chạy S1/S2 khi `RUN_BONUS=True` ở pha dev, đóng gói riêng kết quả bonus; notebook frozen giữ nguyên.
