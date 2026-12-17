# FIL-RUL-for-PV

Dự án này thử dự đoán tuổi thọ còn lại (RUL) của các dàn pin mặt trời. Mình dùng bộ lọc Kalman để theo dõi mức hiệu suất theo tuần và phép kiểm định GLR để nhận ra khi tốc độ suy giảm thay đổi. Phương pháp kết hợp hai bước này gọi là KF-GLR-SC.

![Sơ đồ phương pháp KF-GLR-SC](results/paper/figures/fig_method.png)

## Kết quả thử nghiệm

Bảng dưới đây ghi lại sai số tuyệt đối trung bình (MAE) khi dự đoán RUL trong năm cuối trước các ngưỡng hiệu suất 85–90%. Thử nghiệm dùng dữ liệu của 11 dàn pin tại DKASC.

| Phương pháp | MAE (tuần) |
| --- | ---: |
| So sánh theo năm (kiểu RdTools) | 87,3 |
| Phân rã chuỗi và tìm điểm thay đổi | 90,0 |
| Bộ lọc Kalman Q1 | 27,6 |
| **KF-GLR-SC** | **18,8** |

Bảng kết quả theo từng ngưỡng và biểu đồ có trong [results/paper](results/paper). Cách tính và các trường hợp kiểm tra thêm được ghi trong [bản thảo](paper/manuscript_KF-GLR-SC.md).

![Sai số trên dữ liệu DKASC](results/paper/figures/fig_real_mae.png)

## Chạy thử

Tạo môi trường Python và cài các thư viện trong `requirements.txt`.

```bash
python -m venv .venv
```

Trên Windows PowerShell, kích hoạt bằng `.\.venv\Scripts\Activate.ps1`. Trên Linux hoặc macOS, dùng `source .venv/bin/activate`. Sau đó chạy từ thư mục gốc của dự án.

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
```

Để chạy lại toàn bộ thí nghiệm, tải dữ liệu DKASC theo [hướng dẫn trong Dataset](Dataset/README.md), rồi chạy lệnh sau bằng Bash. Bộ dữ liệu gốc được tải riêng từ nguồn cung cấp.

```bash
bash scripts/run_all.sh
```

## Dùng với chuỗi dữ liệu khác

`weekly_ratio` là chuỗi tỷ lệ hiệu suất theo tuần. Chạy ví dụ sau từ thư mục gốc của dự án.

```python
import sys

sys.path[:0] = ["code", "code/phase2"]
import glr

kalman_params = dict(sigma_obs=.01, sigma_accel=.002, sigma_level=.004, amplitude=.015)
result = glr.run(weekly_ratio, kalman_params, glr.GLRConfig())
health = result["xsoft"][:, 0]
rate = -result["xsoft"][:, 1]  # Tốc độ suy giảm mỗi năm
events = result["events"]
```

## Các thư mục chính

| Thư mục | Nội dung |
| --- | --- |
| `code/` | Tiền xử lý dữ liệu, bộ lọc Kalman và pipeline ban đầu. |
| `code/phase2/` | KF-GLR-SC, các phương pháp so sánh và mã chạy thí nghiệm. |
| `config/` | Cấu hình dàn pin, mô phỏng và phát hiện thay đổi. |
| `reference/` | Tệp tham chiếu dùng để tái lập kết quả. |
| `tests/` | Các bài kiểm thử bộ lọc, bộ phát hiện và mô phỏng. |
| `results/` | Bảng số liệu và biểu đồ đã chạy. |
| `paper/` và `docs/` | Bản thảo, báo cáo giai đoạn 2 và tài liệu ban đầu. |
