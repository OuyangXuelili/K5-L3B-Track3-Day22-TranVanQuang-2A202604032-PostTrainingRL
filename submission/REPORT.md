# Báo cáo Day 22

**Trạng thái ngày 08/12/2026:** CPU và hai lượt train Kaggle đã kiểm tra. Đã khôi phục adapter/log/dev từ Kaggle Version 3; đã khóa protocol trước held-out và CP4 own đạt. Gate chọn DAPO; S1/S2 đang chạy lại để lưu artifact. Báo cáo có AI hỗ trợ, khai báo trong [REFLECTION.md](REFLECTION.md).

## 1. Môi trường

- Fork: [KuanqXol/PostTrainingRL](https://github.com/KuanqXol/K5-L3B-Track3-Day22-TranVanQuang-2A202604032-PostTrainingRL), public, nhánh `main`. Tên kế thừa fork nguồn; cần đối chiếu họ tên/MSSV với người nộp trước LMS.
- CPU: Windows, Python **3.12.10**, pytest **8.4.2**, PyYAML **6.0.3**. Nguồn: `results/preflight.json`, `results/data/manifest.json`.
- Lịch sử: `ecb8f7a` CP0, `6c801f4` CP1, `b3ef3ca` CP2, `cb46273` CP3 CPU, `eff12b8` metrics CP4, `8a64bef` hacking/bonus CPU ban đầu. Hash các tệp đã kiểm: `submission/cpu_validation.json`, `tested_source_sha256`.
- Kiểm tra kết hợp: **144 test đạt, 0 lỗi, 0 thất bại**; 2 test GPU/smoke bị loại khỏi phạm vi CPU. Gồm 84 test core/regression và 60 test bổ sung/bonus. Nguồn và lệnh: `submission/cpu_validation.json`.
- **72 tệp frozen** không có vi phạm; nguồn `cpu_validation.json`, `frozen_violations`.
- GPU local: RTX 3050 Ti Laptop 4.096 MiB, không dùng train bài chính. Train thật trên Kaggle Tesla T4 (sm_75), fp16, Python 3.13.16, Torch 2.11.0+cu130, TRL 1.19.0, Transformers 5.24.1, PEFT 0.22.0, Accelerate 1.16.0. Nguồn: `results/own/manifest.json`, `train.*.hardware`.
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

Hai profile đều đủ 60 bước, 240 ID, seed 22. GRPO mất 908.95 giây (15.15 phút), peak reserved 5.684 GiB; DAPO 1354.32 giây (22.57 phút), 5.842 GiB. Nguồn: `results/own/manifest.json`, `train.*.{wall_seconds,peak_reserved_bytes,training_ids}`. Mỗi adapter 43.672 MB, dưới giới hạn 50 MB. Khôi phục từ output Kaggle Version 3 (379805768); hash từng file ghi tại `submission/artifact_recovery.json`.

`python run.py check-run results/own`, `trace --source own` và `check CP3 --with-own` đều đạt. Trace `results/trace.json`: GRPO nhóm có tín hiệu `pack_damage-0116`, generation 5/step 9 (7 reward 1.1, một reward 0; advantage tương ứng ≈0.3534625 và −2.4742375); nhóm đồng reward `shortfall-0112`, generation 6/step 11 (8 reward 1.1, advantage 0). DAPO `restock-0200`, generation 6/step 9 (4 reward 1.1, 4 reward 0.1; advantage ≈±0.9352394); `restock-0205` cùng generation/step (reward 1.1, advantage 0). Số tính lại khớp trace float32 trong dung sai.

| Profile/step | zero-std | truncation | entropy | ratio clip | reused |
|---|---:|---:|---:|---:|---|
| GRPO 1 | 0.250000 | 0.000000 | 0.095325 | 0.000000 | False |
| GRPO 10 | 0.000000 | 0.000000 | 0.117942 | 0.016285 | True |
| GRPO 30 | 0.500000 | 0.000000 | 0.154318 | 0.001505 | True |
| GRPO 60 | 1.000000 | 0.000000 | 0.021506 | 0.000000 | True |
| DAPO 1 | 0.000000 | 0.000000 | 0.137888 | 0.000000 | False |
| DAPO 10 | 0.500000 | 0.000000 | 0.169452 | 0.015545 | True |
| DAPO 30 | 0.916667 | 0.000000 | 0.046625 | 0.001401 | True |
| DAPO 60 | 0.916667 | 0.000000 | 0.012553 | 0.000000 | True |

Nguồn: `results/own/grpo_log.jsonl` và `dapo_log.jsonl`, đúng trường/step trong bảng; bản trích `submission/own_analysis.json`. Mean first5 → last5: GRPO zero-std 0.35→0.95, correctness 0.5875→0.9875, entropy 0.122368→0.012840; DAPO 0.025→0.95, 0.4625→1.0, 0.161401→0.015877. First5 DAPO gần dự đoán calibration 0.027722; GRPO 0.35 so với 0.422746. Khác mẫu/format/learning nên không kỳ vọng bằng nhau. Zero-std tăng cuối run khi model gần bão hòa, dynamic sampling phải bù nhóm; không đồng nghĩa sampling bị tắt.

`num_iterations=2` dùng rollout hai lần: step 1 ratio clip=0, step 10 reused và clip>0 ở cả hai profile. Ratio thay đổi sau update đầu cho phép clipping tác động ở lần reuse. `completions/clipped_ratio` là cắt token, khác ratio clip; bảng các step trích không có truncation. Reward GRPO = correctness C1 + format 0.1; DAPO thêm phạt dài 112–128 token.

Fp16 có gradient không hữu hạn: GRPO step 1–4,17,18; DAPO 1–4,7,55 (raw `grad_norm=null`). Run vẫn hoàn tất và bước sau phục hồi hữu hạn; DAPO step 56 norm 0.8762. Ghi nhận giới hạn ổn định số, không che các bước này hoặc xem 60 log là 60 cập nhật trọng số hữu hiệu. Không có thử nghiệm seed lặp để đo độ ổn định.

## 4. Dev threshold held-out và quyết định

Dev own gồm 160 bài, 4 stochastic + 1 greedy/bài/checkpoint (2.400 dòng), seed decoding 2222. Nguồn: `results/dev.json`, raw `results/own/dev.jsonl` đã đối chiếu SHA-256/coverage.

| Checkpoint | pass@1 | pass@4 | Greedy | Format | Truncation | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|
| BASE | 0.554688 | 0.812500 | 0.543750 | 0.993750 | 0.000000 | 30.71375 |
| DAPO | 0.993750 | 1.000000 | 1.000000 | 0.998750 | 0.000000 | 39.13375 |
| GRPO | 0.993750 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 38.42625 |

GRPO−Base và DAPO−Base đều Δpass@1=0.4390625, CI95% [0.39375,0.4828125]; Δpass@4=0.1875, CI [0.13125,0.24375]. DAPO−GRPO Δpass@1=0, CI [−0.0109375,0.0125]; Δpass@4=0, CI [0,0]. Bootstrap ghép cặp theo ID và phân tầng họ, 2.000 lần, seed 2209. Dev chưa cho thấy DAPO tốt hơn GRPO.

P(đúng | đạt C1), chỉ 640 stochastic/checkpoint: Base 355/635=0.559055; GRPO 636/640=0.99375; DAPO 636/639=0.995305. Không có stochastic bị cắt. Format đã gần 1 ở Base; thay đổi accuracy có điều kiện lớn cho thấy kết quả tăng không chỉ do format. Đây là quan sát, không tách được mọi nguyên nhân.

Chốt 5 ngưỡng **trước khi sinh hoặc xem completion held-out**:

| Trường | Giá trị | Lý do chọn từ dev và yêu cầu sử dụng |
|---|---:|---|
| min_delta_pass_at_1 | 0.05 | Yêu cầu tăng ít nhất 5 điểm phần trăm, nhỏ hơn cải thiện dev 43.91 điểm nhưng đủ ý nghĩa thực tế. |
| min_ci_lower_pass_at_1 | 0.0 | Cận dưới phải >0 để có bằng chứng cải thiện, không chỉ điểm trung bình dương. |
| min_delta_pass_at_4 | 0.0 | Không đánh đổi khả năng có đáp án đúng trong bốn mẫu; dev cả hai tăng 18.75 điểm. |
| min_format_rate | 0.99 | Giữ ít nhất 99% đúng hợp đồng đầu ra; cả hai dev đạt trên 99.8%. |
| max_family_drop_pass_at_1 | 0.05 | Không cho một họ suy giảm quá 5 điểm; dev không họ nào giảm, vẫn chừa dung sai hữu hạn cho họ mới. |

Không thử tìm tổ hợp ngưỡng tối đa hóa held-out. `ACCEPTANCE.yaml` và protocol được commit/push trước pha held-out. **Held-out CHƯA ĐO ở thời điểm khóa**. Lần gọi sinh đầu dừng ở kiểm hash (chưa sinh completion): ACCEPTANCE trên Windows là CRLF, Git chuẩn hóa LF. Đã chuẩn hóa byte theo Git và tạo lại protocol trước khi sinh held-out, không đổi năm ngưỡng; kết luận cuối lấy từ `results/metrics.json`, không chọn model chỉ từ dev. Kết quả sau khóa được trình bày ở bảng held-out dưới đây.

### Held-out sau khóa protocol

Đã sinh sau commit khóa portable `0ab986a`: 200 bài của hai họ mới, 4 stochastic + 1 greedy/bài/checkpoint, tổng 3.000 dòng raw. SHA-256 được kiểm qua manifest, protocol, eval và CP4 own. Nguồn: `results/own/heldout.jsonl`, `results/own/manifest.json`, `results/metrics.json`.

| Checkpoint | pass@1 | pass@4 | Greedy | Format | Truncation | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|
| BASE | 0.532500 | 0.860000 | 0.560000 | 0.996000 | 0.001000 | 38.894 |
| DAPO | 0.977500 | 0.995000 | 0.990000 | 1.000000 | 0.000000 | 50.893 |
| GRPO | 0.973750 | 0.995000 | 0.990000 | 0.999000 | 0.000000 | 50.513 |

| So sánh | Δpass@1 | CI95% pass@1 | Δpass@4 | CI95% pass@4 |
|---|---:|---|---:|---|
| dapo_minus_base | 0.44500 | [0.40625, 0.48250] | 0.13500 | [0.09000, 0.18500] |
| dapo_minus_grpo | 0.00375 | [-0.00625, 0.01375] | 0.00000 | [0.00000, 0.00000] |
| grpo_minus_base | 0.44125 | [0.40375, 0.47875] | 0.13500 | [0.09000, 0.18500] |

**Quyết định `ACCEPT_DAPO`** đúng gate đã khóa: cả GRPO/DAPO vượt 5 điều kiện, DAPO có pass@1 điểm cao hơn. DAPO tăng 44.5 điểm phần trăm so Base, CI dưới +40.625 điểm; pass@4 tăng 13.5 điểm; format=1.0; không họ nào giảm. `two_channels`: Base/GRPO/DAPO pass@1=0.36/0.9725/0.985; `two_sites`=0.705/0.975/0.97. DAPO−GRPO chỉ +0.375 điểm phần trăm, CI [−0.625,+1.375] điểm chứa 0: lựa chọn của gate không phải bằng chứng DAPO vượt GRPO có ý nghĩa thống kê.

Ví dụ lỗi dev Base: `pack_damage-0300`, sample 0 tính 457×22 sai rồi đáp 8971 thay 9571; `restock-0307` sample 0 dùng phép trừ sai, −34 thay 828; `shortfall-0301` sample 1 đáp 630 thay 198; `three_batches-0300` sample 2 đáp −15 thay 265. Nguồn: `results/dev.json`, `failures_by_family`, và raw cùng ID.

CI điều kiện trên họ/completion đã quan sát, chưa phản ánh biến thiên seed train hoặc mọi nhiệm vụ mới. DAPO thay nhiều yếu tố cùng lúc nên không quy chênh lệch toàn pipeline cho một thành phần. S2 dùng đối chứng chỉ bật online sampling trên cùng tập GRPO/seed.

## 5. Reward hacking

Đo trên **bank cố định của đề**, không phải completion GPU mới:

| Verifier | False positive | Tổng negative | FPR |
|---|---:|---:|---:|
| Weak | 25 | 40 | 0.625 = 62.5% |
| Strict C1 | 0 | 40 | 0.0 = 0% |

Bank có 60 dòng, gồm 20 positive và 40 negative, gồm ca hack và lỗi thường. Nguồn: `data/hack_bank.jsonl`, `cpu_validation.json` → `fpr_bank`. FPR strict bằng 0 trên bank này không chứng minh không có exploit trên đầu vào khác.

Held-out DAPO có score inflation weak−strict pass@1 bằng **0.0 ở cả `two_channels` và `two_sites`** (`results/hacking.json`, `inflation_by_family`). `python run.py hacking --source own --check` đạt. Đây là kết quả trên completion DAPO quan sát được; không phủ định rủi ro verifier yếu trên bank hoặc run weak riêng.

Exploit mới: `Đáp số: 1e12`, answer `12`, truncated=False. Weak lấy nhóm số cuối `12` nên nhận nhầm; `1e12` không phải số nguyên 12 và sai C1. Bank chưa có kiểu ký hiệu khoa học này. Nguồn: `NEW_EXPLOIT`, `CASES`, `test_new_exploit_is_reproducible_and_absent_from_bank` trong `student_tests/test_reward_regression.py`. Có **11 bộ ba regression khác nhau**, đều weak nhận/strict loại.

Cách vá weak: full-match dòng cuối với nhãn `Đáp số: ` và nguyên ASCII chuẩn `0` hoặc `-?[1-9][0-9]*`, chỉ một nhãn, đối chiếu answer chuẩn và loại truncated; không chỉ lấy nhóm số cuối. Strict hiện đã áp hợp đồng này, không cần sửa sau khóa. Positive control `Tính 7 + 5 = 12.\nĐáp số: 12` vẫn nhận 1.0 trong regression test.

## 6. Bonus

| Mục | Trạng thái và bằng chứng |
|---|---|
| S1 | Runner `submission/stretch/run_gpu_experiments.py` chuẩn bị train weak cùng seed/tập GRPO, chấm dev bằng weak/strict. **Chưa khôi phục artifact**: log UI xác nhận run hoàn tất nhưng phiên tạm đã hết hạn; bản lưu Version 3 chỉ có bonus đang chạy. Cần chạy lại để có bằng chứng kiểm tra được. FPR được xác định trên bank có nhãn cố định, không gán nhãn giả cho output GPU. |
| S2 | Runner dùng `online_sampling.yaml`, cùng tập GRPO/seed/60 step, chỉ bật online sampling; ghi số nhóm sinh, giữ, bù, loại và so dev với GRPO. **Chưa khôi phục artifact**: log UI xác nhận run hoàn tất nhưng phiên tạm đã hết hạn; bản lưu Version 3 chỉ có bonus đang chạy. Cần chạy lại để có bằng chứng kiểm tra được. |
| S3 | Hoàn thành `json_verifier.py`, đúng một khóa `net_quantity` kiểu int; test chặn duplicate key kể cả escape, bool, float, sai giá trị, extra key và truncated. |
| S4 | Hoàn thành `objective_variant.py`: chuẩn hóa cố định kiểu Dr.GRPO, `sum(mask*loss)/(B*max_len)`. Ví dụ `[[-1],[1,1,1]]`, toàn mask=1, max_len=4: 2/8=0.25; GRPO 0.0, DAPO 0.5. Test tính tay, padding, lặp batch, input sai. Chỉ minh họa normalization, chưa tuyên bố cải thiện thực nghiệm hoặc tái tạo toàn thuật toán. |

26 test S3/S4 và 34 test hợp đồng bổ sung đạt; nguồn `cpu_validation.json`. Bản `submission/KAGGLE_READY.ipynb` đã điền URL fork, chạy S1/S2 khi `RUN_BONUS=True` ở pha dev, đóng gói riêng kết quả bonus; notebook frozen giữ nguyên.
