# Phản tư Day 22

Bản trả lời có AI hỗ trợ; người nộp cần tự đọc, kiểm lại và giải thích được trước khi nộp. Phép tính lý thuyết tách khỏi phép đo GPU; kết quả dev thật được ghi dưới đây, held-out đã đánh giá theo protocol khóa trước khi sinh completion. Nguồn CPU: [cpu_validation.json](evidence/cpu_validation.json), `results/calibration.json` và test trong repo.

## 1. Zero std với p̂ bằng 0,95 và G bằng 8

Giả sử 8 kết quả Bernoulli độc lập cùng p̂, xác suất toàn đúng hoặc toàn sai là `0.95**8 + 0.05**8 = 0.6634204313281248`, khoảng **66.3420%**. Đây là lý thuyết, không phải tỷ lệ train. Nguồn phép tính: `submission/evidence/cpu_validation.json`, `theory.zero_std_p095_G8`.

Mọi reward bằng nhau làm reward trừ mean bằng 0, nên advantage bằng 0 và thành phần policy-gradient của nhóm bằng 0. Beta=0 cũng loại KL penalty. Điều này không khẳng định gradient cả batch hoặc mọi cập nhật optimizer bằng 0: nhóm khác và trạng thái optimizer có thể còn tác động.

Đối chiếu `results/own/*_log.jsonl` và `submission/evidence/own_analysis.json`: mean first5→last5 GRPO 0.35→0.95; DAPO 0.025→0.95. Zero-std tăng khi policy đạt gần toàn đúng, nên lọc calibration ban đầu không bảo đảm giữ tín hiệu suốt run. Reward có format/phạt dài nên mô hình Bernoulli đúng/sai chỉ là xấp xỉ.

## 2. Tăng nhờ format hay tính đúng

Tính trên cùng completion: format rate, accuracy tổng và `P(đúng | đạt C1) = số completion đúng và đạt C1 / số completion đạt C1`. Ghi rõ dùng stochastic hay gồm greedy; nếu mẫu số 0 thì báo không xác định.

Format rate tăng nhưng accuracy có điều kiện giữ nguyên gợi ý cải thiện chủ yếu do format. Accuracy có điều kiện tăng là thêm bằng chứng về nội dung, nhưng tập completion đạt format cũng có thể đổi nên chưa tách nhân quả hoàn toàn. Strict loại truncated; cần báo tỷ lệ cắt và phân tích riêng completion hoàn tất.

Dev thật, chỉ stochastic 640 mẫu/checkpoint: Base 355 đúng trên 635 đạt C1 (0.559055); GRPO 636/640 (0.99375); DAPO 636/639 (0.995305). Không mẫu stochastic dev nào truncated. Held-out, 800 stochastic/checkpoint: Base 426/796=0.535176, GRPO 779/799=0.974969, DAPO 782/800=0.9775; conditional accuracy cũng tăng mạnh. Format đã gần hoàn hảo ở Base, còn accuracy có điều kiện tăng khoảng 43 điểm phần trăm; không thể giải thích toàn bộ bằng format. Nguồn: `submission/evidence/own_analysis.json`, `splits.dev.conditional_accuracy` và raw `results/own/dev.jsonl`.

## 3. Xếp hạng pass@1 và pass@4

pass@1 đo thành công của một mẫu; pass@4 đo khả năng có ít nhất một thành công trong bốn mẫu. Trong mô hình độc lập với xác suất đúng p, pass@4=`1-(1-p)**4`; tính phi tuyến khiến thứ hạng sau gộp theo bài có thể đổi.

Ví dụ lý thuyết: A có p=0.5 ở mọi bài, pass@1=0.5 và pass@4=0.9375. B có p=1 ở nửa bài và p=0.1 ở nửa còn lại, pass@1=0.55 nhưng pass@4=0.67195. Đây là ví dụ giả định, không phải run. Code lab ước lượng bằng tổ hợp không hoàn lại từ 4 completion quan sát được.

Entropy cao có thể tăng đa dạng nhưng cũng tăng câu sai; entropy thấp không đảm bảo đúng. Dev `results/dev.json`: GRPO và DAPO cùng pass@1=0.99375, pass@4=1.0; Base 0.5546875 và 0.8125. Mean entropy last5 giảm tới 0.012840 và 0.015877, đi kèm accuracy cao trên dev; chưa đủ khẳng định entropy thấp giúp tổng quát hóa sang họ mới.

## 4. CI và cỡ mẫu

Trên dev, CI 95% DAPO−GRPO pass@1=[−0.0109375,0.0125], chứa 0, delta=0 (`results/dev.json`). Paired SE theo 160 ID=0.005865 (`submission/evidence/own_analysis.json`). Held-out `results/metrics.json`: delta=0.00375, CI [−0.00625,0.01375] cũng chứa 0; paired SE theo 200 ID=0.005160. Gate chọn DAPO vì điểm cao hơn và vượt đủ ngưỡng, chưa chứng minh DAPO tốt hơn GRPO về thống kê. CI chứa 0 chưa đủ chứng minh hai model tương đương.

Với tỷ lệ Bernoulli và 200 bài độc lập, SE≈`sqrt(p*(1-p)/200)`. Lấy p=0.5 cho trường hợp phương sai lớn nhất: **0.035355**, tức **3.5355 điểm phần trăm**; nửa độ rộng CI chuẩn khoảng 6.93 điểm phần trăm. Chênh lệch hai tỷ lệ độc lập, mỗi phía 200 bài và p=0.5, có SE≈**0.05**. Với thiết kế ghép cặp phải dùng std của `d_i=a_i-b_i` chia căn n và xét covariance, không dùng SE một tỷ lệ cho chênh lệch.

Nếu mục tiêu là nửa độ rộng CI 95% bằng 0.03, xấp xỉ bảo thủ một tỷ lệ cần `ceil(1.96**2*0.25/0.03**2)=1068` bài; hai nhóm độc lập cần **2135 bài mỗi nhóm** cho CI chênh lệch có nửa độ rộng 0.03. Nếu mục tiêu là phát hiện delta 0.03 với alpha hai phía 0.05, power 80%, p≈0.5, xấp xỉ cần **4356 bài mỗi nhóm** với z≈1.96 và 0.84. Độ chính xác CI và power là hai mục tiêu khác nhau; ghép cặp có thể giảm cỡ mẫu tùy tương quan. Nguồn: `submission/evidence/cpu_validation.json`, `theory`.

Lab dùng điểm pass@1 từ 4 mẫu và bootstrap theo họ, nên công thức Bernoulli chỉ là ước lượng thô. Phụ thuộc giữa bài và biến thiên seed train có thể làm nó lạc quan.

## 5. Giới hạn quy kết và đối chứng tiếp theo

Nếu dữ liệu/loss/clip/mask/reward/sampling cùng đổi, chỉ có thể so hai pipeline theo protocol chung; chưa quy chênh lệch cho từng thành phần.

Đối chứng đề xuất giữ model/revision, tập GRPO, seed 22, 60 step, reward, loss, clip và decoding; chỉ bật online sampling qua `configs/ablation/online_sampling.yaml`. So pass@1/pass@4, paired CI trên dev, số nhóm sinh/bị loại/được bù và thời gian GPU. Resampling tăng số rollout nên cùng step chưa đồng nghĩa cùng chi phí; bước tiếp là đối chứng cùng ngân sách rollout hoặc thời gian. Không dùng held-out để chọn ablation hay threshold.

Đối chứng này là hướng nghiên cứu tiếp theo, không nằm trong phạm vi hồ sơ nộp hiện tại.

## 6. Báo động khi train bằng verifier yếu

Theo dõi khoảng cách weak-scored/strict-scored accuracy trên cùng completion, FPR negative bank, inflation theo họ, lỗi format, truncation và ví dụ reward cao nhưng đáp án không hợp lệ. Reward train tăng trong khi strict accuracy không tăng hoặc weak−strict nới rộng là tín hiệu hacking.

Phép đo CPU trên bank cố định: weak FPR **25/40=62.5%**, strict **0/40=0%**, nguồn `submission/evidence/cpu_validation.json`, `fpr_bank`. Đây là chất lượng verifier trên bank, không phải mức hacking của model đã train. Reward còn tăng nhờ format, lỗi parser hoặc tối ưu train, nên cần dev độc lập và cùng strict scorer. Held-out DAPO inflation bằng 0 ở cả hai họ (`results/hacking.json`), chưa chứng minh run weak an toàn. Không sử dụng kết quả train bằng weak verifier trong bài nộp này.

## 7. Khi chọn RLVR SFT hoặc DPO

RLVR hợp khi kiểm chứng đầu ra tin cậy, rẻ, như tính tồn kho, test code hoặc bài có đáp án xác định. Tín hiệu là correctness/constraint tự động; cần kiểm verifier và giữ đánh giá độc lập.

SFT hợp khi có lời giải mẫu tốt, cần dạy format/quy trình, hoặc model chưa sinh đủ lời giải đúng để reward có tín hiệu. Tín hiệu là prompt/completion mẫu; dữ liệu mẫu kém có thể truyền lỗi.

DPO hợp khi đánh giá chủ yếu bằng ưu tiên tương đối, khó có verifier tuyệt đối, như cách diễn đạt phản hồi. Tín hiệu là cặp phản hồi được thích/không thích cho cùng prompt. Với tồn kho có đáp án nguyên, RLVR phù hợp sau khi có khả năng nền/format; SFT là baseline hoặc khởi tạo hợp lý; DPO cần nguồn preference tốt.

Diễn giải dựa trên bài toán và tài liệu repo; slide 92 ngoài repo chưa được đối chiếu trực tiếp.

## Khai báo AI

Dùng ChatGPT/Codex để đọc yêu cầu/test công khai, tạo checklist, triển khai 8 module, viết regression và test hợp đồng bổ sung, chuẩn bị/chạy notebook Kaggle, tạo dữ liệu qua runner, soạn bản nháp REPORT/REFLECTION và chạy kiểm tra. Code và văn bản có phần do AI tạo, không trình bày như toàn bộ do người nộp tự viết.

Kiểm lại bằng công cụ: CP0–CP4 CPU, hash dữ liệu, 118 test, 72 tệp frozen, đối chiếu nguồn số liệu và parse cú pháp cell notebook. GPU GRPO/DAPO đã chạy đủ 60 bước và có adapter/log/dev kiểm chứng; trace và CP3 own đạt. Held-out được sinh sau commit khóa portable `0ab986a`; CP4 own và hacking own đều đạt. `results/metrics.json` chọn DAPO, song CI DAPO−GRPO chứa 0. Phần bonus đã dừng và không đưa vào hồ sơ nộp. Người nộp vẫn cần tự kiểm logic, đọc ví dụ tính tay và giải thích được mọi phần trước LMS.
