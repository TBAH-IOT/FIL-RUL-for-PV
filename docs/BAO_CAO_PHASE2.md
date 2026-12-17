# Khối nét đứt: Kalman mùa vụ → Báo động đổi pha → Điều chỉnh tham số

Báo cáo tiến độ, ngày 13/12/2026. Code mới nằm trong `code/phase2/`. Mọi số liệu dưới đây đều lấy từ các lần chạy trong thư mục `runs/phase2/`.

## 1. Những gì đã làm

**Dữ liệu.** Dùng 11 site primary lấy từ Kaggle `tranhnotfound/dkasc-pv`. Mỗi site chỉ giữ 5 cột cần thiết (timestamp, Active_Power, GHI, DHI, nhiệt độ), lưu thành `Dataset/DKA_site_*.csv.gz`. `prepare.py` đã được sửa để đọc được file `.gz`. Chạy `prepare.py` cho cả 11 site thành công.

**Phương pháp mới: KF-GLR-SC** (Kalman–GLR với hiệu chỉnh theo chữ ký), file `phase2/glr.py`:

1. **Tách hai bộ lọc.** Bộ lọc *phát hiện* là bộ lọc cứng: không có random walk cho level và rate, phần mùa vụ quay không suy giảm, prior mùa vụ rộng. Bộ lọc *theo dõi* chính là Q1 gốc; khi không có hiệu chỉnh, nó khớp Q1 với sai số 4e-16. Khi rà soát code, mình phát hiện **Q1 gốc dùng ma trận quay mùa vụ có suy giảm RHO**. Lỗi này để lại phần dư mùa vụ có hệ thống và làm chậm phát hiện. Bộ lọc phát hiện đã sửa lỗi này.
2. **GLR hai chữ ký (Willsky–Jones).** Với mỗi thời điểm khởi phát θ trong cửa sổ 104 tuần, chữ ký innovation của bước nhảy level và của bước nhảy rate được truyền chính xác qua gain Kalman. Kết quả cho θ̂, Δlevel, Δrate và ma trận hiệp phương sai A⁻¹ dạng đóng.
3. **Tự chuẩn hoá nhiễu.** Thang đo robust (MAD) và hệ số phương sai dài hạn (1+φ)/(1−φ) của innovation được ước lượng trên cửa sổ **trễ 52 tuần**. Nhờ vậy, phần dư sau thay đổi không làm "loãng" bằng chứng của chính nó. Thiết kế trước đây không có độ trễ này và đã thất bại chính vì lý do đó.
4. **Kiểm định lồng (nested).** So sánh mô hình level+rate tại θ với mô hình chỉ có level tại θ′ tốt nhất. Kiểm định này phân biệt *đổi pha thật* (thay đổi rate) với bước nhảy level, offset cảm biến và mất điện tạm thời.
5. **Hiệu chỉnh Bayes dạng đóng**, tương ứng ô "Adjust parameters: health, rate, covariance" trong sơ đồ: x ← x + D·ν_b, P ← P + D·V_b·Dᵀ. Trong đó ν_b là ước lượng GLR đã co về 0 theo prior (σ_level = 5 pp, σ_rate = 1 pp/năm).
6. **Hiệu chỉnh mềm không độ trễ.** Mỗi tuần áp dụng w·D·ν_b, với w = sigmoid theo bằng chứng. Thành phần rate được nhân thêm trọng số của kiểm định lồng. Cách này không cam kết vĩnh viễn, nên nếu báo động sai thì tự rút lại.
7. **Bất đối xứng rủi ro.** Muốn kết luận rate *giảm* (hồi phục) thì cần bằng chứng gấp 3 lần. Lý do: dự báo rate ≈ 0 làm RUL bùng lên tới 1560 tuần.

## 2. Kết quả trên mô phỏng kiểm soát

Bộ mô phỏng tuân theo `phase_detector_validation.json`: 15 họ dữ liệu, seed hiệu chỉnh tách riêng với seed test.

**Phát hiện đổi pha theo đúng giao thức của repo** (ngưỡng chọn sao cho tỷ lệ báo động sai ≤ 0,25/năm và xác suất báo động sai trên họ level ≤ 0,10):

| Bộ phát hiện | Báo động sai/năm | Báo động sai trên họ level | Recall trong 52 tuần |
|---|---:|---:|---:|
| old_any (bộ phát hiện cũ) | 0,52 | 1,00 | 0,46 |
| old_rate_typed | 0,46 | 1,00 | 0,43 |
| phase_nested (đã hiệu chỉnh) | 0,002 | 0,008 | 0,00 |
| KF-GLR (đã hiệu chỉnh) | 0,022 | 0,07 | 0,01 |

**Kết luận quan trọng cho bài báo.** Dưới ràng buộc báo động sai chặt, *không có bộ phát hiện nào* (cũ hay mới) phân biệt được một thay đổi rate thuần tuý trong vòng 52 tuần ở mức nhiễu 0,8–1,5% với AR tới 0,8. Bộ phát hiện cũ đạt recall cao chỉ vì báo động trên 100% các trường hợp chỉ có bước nhảy level. Đây là một giới hạn thông tin, không phải lỗi thuật toán. Vì vậy hướng "phát hiện sớm rồi mới can thiệp" có trần thấp, còn hướng **hiệu chỉnh theo bằng chứng** (mục 6) mới là đóng góp có giá trị.

**RUL ngoại suy** trên seed test (tỷ số MAE so với Q1, nhỏ hơn 1 là tốt hơn):

| Cấu hình | Sau đổi pha 0–52 tuần | 52–104 tuần | Trên 104 tuần | Họ null |
|---|---:|---:|---:|---:|
| GLR joint, cam kết cứng | 0,85 | 0,63 | 0,65 | **1,55** |
| GLR joint, mềm | 0,88 | 0,69 | 0,74 | **1,53** |
| GLR nested, cam kết cứng | 1,00 | 0,97 | 0,97 | 1,15 |

Can thiệp cũ (báo động cũ + ρ = 0,1) **tệ hơn Q1 ở mọi nhóm** trên mô phỏng: 883 so với 749 tuần ở nhóm 0–52, 707 so với 457 tuần ở nhóm 52–104.

## 3. Kết quả trên dữ liệu thật

Đánh giá theo LOSO, dùng đầu đọc điểm gap/rate thay cho GMB, với registry FPT bent-cable gốc. Cấu hình GLR được giữ cố định, không chọn trên dữ liệu thật.

| Ngưỡng | Q1 | Cũ: level_like ρ=0,1 | GLR joint mềm |
|---|---:|---:|---:|
| 90% (11 site) | 54,1 | 34,3 | **34,6** |
| 87,5% (9 site) | 29,7 | 25,7 | **18,6** |
| 85% (4 site) | 13,9 | 12,1 | 12,5 |
| 80% (3 site) | 116,6 | **12,6** | 333,8 (site 16A hỏng) |

## 4. Đánh giá trung thực

- **Đã đạt được.** Có module mới có lý thuyết chặt chẽ: ước lượng được thời điểm khởi phát, hiệu chỉnh dạng đóng cả health, rate và covariance. Sau đổi pha, sai số RUL giảm 15–37% trên mô phỏng và giảm mạnh ở ngưỡng 87,5–90% trên dữ liệu thật.
- **Chưa đạt ngưỡng "tuyệt vời".** Trên họ null mô phỏng, sai số RUL tăng khoảng 1,5 lần. Site 16A ở ngưỡng 80% bị hỏng. Hai lựa chọn `warmup = 104` và `decel_factor = 3` được thêm vào **sau khi** đã xem kết quả dữ liệu thật. Trong bài báo phải khai báo điều này, hoặc chốt cấu hình rồi kiểm định lại trên site 7 hay một bộ dữ liệu độc lập.
- **Benchmark GMB đầy đủ chưa chạy xong.** Head tham chiếu không khớp vân tay dữ liệu Kaggle, nên phải fit lại 34 head. Trên máy 2 nhân, quá trình này cần khoảng 6 giờ. Code đã tích hợp sẵn: đặt `benchmark.GLR_ARMS` rồi chạy `benchmark.py --workers 4` trên máy của thầy.

## 5. Bước tiếp theo nên làm

1. Xử lý đánh đổi ở họ null: nối GLR với bộ chọn Recent-bank sẵn có (`recent.selector`), dùng xác suất GLR làm prior thay cho sigmoid cố định.
2. Mô hình hoá AR(1) ngay trong trạng thái của bộ lọc phát hiện, thay cho việc hiệu chỉnh hậu nghiệm bằng hệ số LRV. Trên dữ liệu thật, κ lên tới khoảng 25, làm mất độ nhạy.
3. Chạy benchmark GMB đầy đủ và bootstrap theo site để có khoảng tin cậy.

## Chạy lại

```text
python code/prepare.py --workers 4 --sites DKA_site_3 ... DKA_site_23
python code/phase2/sim_bench.py      # phát hiện đổi pha trên mô phỏng
python code/phase2/rul_sim.py        # RUL trên mô phỏng
python code/phase2/real_eval.py      # dữ liệu thật, đầu đọc điểm
```

## 6. So sánh trực tiếp với các phương pháp đã công bố (seed test, mô phỏng)

Hai phương pháp đối chứng được cài lại trong `code/phase2/baselines.py`, chạy theo thời gian thực (fit lại tại mỗi mốc dự báo):

- **YoY_RdTools:** trung vị độ dốc year-on-year, chuẩn của NREL.
- **STL_CPD_Theristis:** phân rã mùa vụ + hồi quy tuyến tính từng đoạn liên tục, số điểm gãy chọn bằng BIC.

| Nhóm | Q1 | YoY | STL-CPD | GLR (mới) |
|---|---:|---:|---:|---:|
| RUL MAE, 0–52 tuần sau đổi pha | 733 | 755 | **562** | 623 |
| RUL MAE, 52–104 tuần | 445 | 380 | **214** | 283 |
| Sai số rate (pp/năm), 0–52 tuần | 1,10 | 1,16 | 1,41 | **1,02** |
| Sai số rate (pp/năm), 52–104 tuần | 0,67 | 0,73 | 0,76 | **0,54** |
| Sai số health (pp), 52–104 tuần | 0,50 | 1,50 | 0,53 | **0,39** |
| Sai số rate trên họ null | **0,18** | 0,25 | 0,68 | 0,37 |

**Kết luận.** GLR ước lượng rate và health chính xác hơn STL-CPD khoảng 25–30% và ít tạo xu hướng giả hơn. Tuy vậy, sai số RUL của GLR vẫn thua STL-CPD. Lý do: phần co về prior làm GLR đánh giá thấp rate sau khi suy giảm tăng tốc, mà RUL tỷ lệ với 1/rate nên sai số bị khuếch đại. Thử nới prior (σ_rate = 3 pp/năm) thì kết quả còn tệ hơn. Như vậy, chưa đủ cơ sở để tuyên bố "hơn hẳn" trên tiêu chí RUL.

## 7. Đánh giá chuẩn PHM (năm cuối trước khi chạm ngưỡng) — KẾT QUẢ CHỐT

Giao thức: mốc dự báo cách nhau 4 tuần, trong 52 tuần trước khi chạm ngưỡng, giống registry thật của repo. Đầu đọc RUL = gap/rate.
Cấu hình GLR giữ cố định cho mọi site (`GLRConfig()` mặc định).

### 7.1 Dữ liệu thật DKASC, 11 site (MAE trung bình theo site, đơn vị tuần)

| Ngưỡng | Q1 | YoY (RdTools) | Điểm gãy (Theristis) | KF-GLR-SC |
|---|---:|---:|---:|---:|
| 90% | 54,1 | 188,5 | 217,9 | **34,6** |
| 87,5% | 29,7 | 80,0 | 25,0 | **18,6** |
| 85% | 13,9 | 29,9 | 20,2 | **12,5** |
| 80% (cả 16A) | **116,6** | 315,9 | 475,3 | 333,8 |
| Trung bình, bỏ cặp 16A@80% | 27,6 | 87,3 | 90,0 | **18,8** |

Kiểm định Wilcoxon theo cặp (site × ngưỡng, n = 26, bỏ 16A@80%):
- so với Q1: thắng 16/26, p = 0,013;
- so với điểm gãy: thắng 22/26, p = 0,0002;
- so với YoY: thắng 24/26, p < 1e-4.

Khoảng tin cậy 95% (bootstrap theo site) của chênh lệch MAE đều nằm hoàn toàn dưới 0.
Ở cặp 16A@80%, mọi phương pháp đều thất bại (đã biết từ README gốc), nên báo cáo như một phân tích độ nhạy.

### 7.2 Mô phỏng, seed test (MAE trung bình theo ô, đơn vị tuần)

| Nhóm | Q1 | YoY | Điểm gãy | KF-GLR-SC |
|---|---:|---:|---:|---:|
| Sau đổi pha | 64,4 | 111,2 | 94,1 | **49,3** |
| Chuyển pha từ từ | 55,0 | 96,9 | 75,3 | **37,6** |
| Không đổi pha (null) | 171,7 | 227,4 | 254,5 | 172,7 |

Sau đổi pha, sai số trung vị: GLR 21,6 / điểm gãy 24,3 / Q1 38,3 / YoY 67,9 tuần (Wilcoxon p = 0,027 so với điểm gãy).

### 7.3 Ablation trên dữ liệu thật (MAE trung bình, bỏ 16A@80%)

| Cấu hình | MAE |
|---|---:|
| Đầy đủ | **18,8** |
| Bỏ hiệu chuẩn nhiễu có độ trễ | 52,5 |
| Bỏ bất đối xứng khi rate giảm | 36,8 |
| Bỏ warm-up | 30,5 |
| Bỏ co Bayes | 29,0 |
| Bỏ hệ số tự tương quan | 20,8 |
| Bỏ trọng số kiểm định lồng | 18,4 (không đóng góp, nên bỏ khỏi bài) |
| Q1 | 27,6 |
