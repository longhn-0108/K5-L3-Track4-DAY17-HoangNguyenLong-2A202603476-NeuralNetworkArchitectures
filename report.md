# Báo cáo Day 17 · Neural Network Architectures

- **Model & cấu hình chọn**: `cnn` (`w8-flatten-aug2`, tức `width=8, head=flatten, augment=2`)
- **Thiết bị & dữ liệu**: CPU (`torch 2.15.0+cpu`), `n_train = 55,000`, `epochs = 2`.

---

## 1. So sánh MLP và CNN (số tham số, `val_acc` và vai trò dùng chung kernel)

| Model | Config | Params | `val_acc` (3 seed) | `test_acc` (3 seed) | `train_s` | `p95_ms` |
|---|---|---:|---:|---:|---:|---:|
| `raw_mlp` | `default` | 50,890 | 95.26 ± 0.37% | 95.83 ± 0.34% | 2.8 s | 0.082 ms |
| `cnn` | `w8-flatten` | 9,098 | 98.12 ± 0.16% | 98.45 ± 0.09% | 36.8 s | 0.808 ms |

- `cnn` (`w8-flatten`) chỉ dùng **9,098 tham số** (ít hơn **5.6 lần** so với `50,890` tham số của `raw_mlp`), nhưng đạt `val_acc` trung bình **98.12 ± 0.16%**, cao hơn `raw_mlp` (**95.26 ± 0.37%**) tới **+2.86 điểm phần trăm**.
- **Vai trò của việc dùng chung kernel (weight sharing)**: Thay vì gắn một trọng số riêng cho từng pixel trong 784 đầu vào như MLP, lớp tích chập dùng **cùng một bộ lọc 3×3** trượt qua mọi vị trí trên ảnh. Nhờ đó mạng vừa giảm mạnh số tham số (hạn chế overfitting), vừa tái sử dụng được bộ phát hiện đặc trưng cục bộ (cạnh, nét cong, góc) bất kể vị trí xuất hiện trên khung hình.

---

## 2. Shuffle test ở `seed 0` (`--permute`) và vai trò của vị trí tương đối giữa các pixel

| Model | Config | `val_acc` (ảnh gốc) | `val_acc` (`permute=1`) | Chênh lệch | `test_acc` (gốc → `permute=1`) |
|---|---|---:|---:|---:|---:|
| `raw_mlp` | `default` | 94.90% | 95.28% | +0.38% | 95.51% → 95.86% |
| `cnn` | `w8-flatten` | 98.22% | 94.50% | **-3.72%** | 98.43% → 94.92% |

- **`raw_mlp` gần như miễn nhiễm với phép xáo pixel** (chênh lệch nhỏ trong biên độ nhiễu seed) vì lớp tuyến tính đầu tiên nối mọi pixel độc lập với mọi neuron ẩn, không giả định hai pixel cạnh nhau có liên hệ không gian.
- **`cnn` giảm mạnh từ 98.22% xuống 94.50%** (và trên tập test giảm từ `98.43%` xuống `94.92%`) khi các pixel bị hoán vị cố định. Điều này chứng tỏ sức mạnh của CNN phụ thuộc trực tiếp vào **cấu trúc lân cận 2D (vị trí tương đối giữa các pixel)**: khi pixel lân cận không còn tạo thành nét chữ liên tục, kernel 3×3 không thể trích xuất được đặc trưng hình học có nghĩa.

---

## 3. Thử nghiệm Bước 3 ở `seed 0` và đánh đổi giữa các kiến trúc

Ngưỡng chọn trên tập validation so với `cnn w8-flatten` ở `seed 0` (`val_acc = 98.22%`): không thấp hơn quá `0.5` điểm phần trăm, tức **`val_acc >= 97.72%`**.

| Model | Config | Params | `val_acc` (%) | Đạt ngưỡng? | `val_shift4` (%) | `p95_ms` | `train_s` |
|---|---|---:|---:|:---:|---:|---:|---:|
| `cnn` | `w8-flatten` (gốc) | 9,098 | 98.22 | Baseline | 61.52 | 0.808 | 37.7 |
| `cnn` | `w8-flatten-aug2` | 9,098 | **98.06** | **Đạt** | **90.96** | 0.695 | 36.1 |
| `cnn` | `w8-gap` | 1,418 | 66.14 | Không | 64.82 | 0.725 | 35.3 |
| `lstm` | `default` | 24,714 | 96.78 | Không | 46.78 | 0.568 | 11.8 |

- **So sánh với kiến trúc khác (`lstm`) và các thay đổi**:
  - `lstm` (`default`, `24,714` params) đọc ảnh tuần tự theo 28 hàng nên train nhanh hơn CNN (`11.8s` so với `37.7s`, `p95_ms = 0.568 ms`), nhưng `val_acc` (`96.78%`) thấp hơn ngưỡng và `val_shift4` tụt xuống `46.78%` vì không bất biến theo dịch chuyển ngang/dọc như tích chập 2D.
  - `cnn w8-gap` giảm tham số rất mạnh (`1,418` params) nhưng việc lấy trung bình toàn cục làm mất thông tin vị trí tương đối giữa các nét (dễ nhầm các chữ số phụ thuộc hướng/vị trí như 6 và 9), khiến `val_acc` chỉ đạt `66.14%`.
  - `cnn w8-flatten-aug2` giữ nguyên kiến trúc và số tham số (`9,098`), chỉ thêm dịch ngẫu nhiên `[-2, 2]` pixel lúc train (`--augment 2`), giúp `val_shift4` tăng vọt từ `61.52%` lên **`90.96%`** trong khi `val_acc` (`98.06%`) vẫn đạt ngưỡng.

---

## 4. Cấu hình đề xuất, kết quả qua 3 seed và rủi ro còn lại

- **Cấu hình chọn**: `cnn` với `--augment 2` (`w8-flatten-aug2`).
- **Lý do chọn**: Đây là cấu hình duy nhất trong Bước 3 đạt ngưỡng `val_acc >= 97.72%` (`98.06%` ở `seed 0`) và đạt **`val_shift4` cao nhất (`90.96%`)**, giữ nguyên chi phí tham số (`9,098`) và độ trễ dự đoán (`p95 ≈ 0.7–0.86 ms`).

### Kết quả trung bình ± độ lệch chuẩn qua 3 seed (`0, 1, 2`) trên tập `test`

| Model & Config | `val_acc` | `val_shift4` | `test_acc` | `shift2_acc` | `shift4_acc` |
|---|---|---|---|---|---|
| `cnn w8-flatten` (gốc) | 98.12 ± 0.16% | 60.35 ± 1.54% | 98.45 ± 0.09% | 95.26 ± 0.72% | 62.95 ± 1.17% |
| **`cnn w8-flatten-aug2` (chọn)** | 97.94 ± 0.12% | **90.08 ± 0.78%** | **98.52 ± 0.06%** | **97.71 ± 0.10%** | **91.09 ± 0.59%** |

Trên tập test chuẩn (`test_acc`), `cnn w8-flatten-aug2` đạt **98.52 ± 0.06%** (nhỉnh hơn nhẹ so với `98.45 ± 0.09%` của CNN gốc) và tăng độ bền khi dịch 4 pixel (`shift4_acc`) thêm **+28.14 điểm phần trăm** (từ `62.95 ± 1.17%` lên **`91.09 ± 0.59%`**).

- **Một rủi ro khi dùng thực tế**: Vì mô hình chỉ được augment dịch chuyển tối đa `±2` pixel và vẫn dùng lớp `flatten` ở đầu ra, độ chính xác vẫn có thể suy giảm mạnh nếu gặp các biến đổi ngoài phân phối huấn luyện như **dịch chuyển lớn hơn (`> 4` pixel), xoay góc, phóng to/thu nhỏ (scale), hoặc nhiễu nền thực tế** (ảnh không còn nền đen sạch và kích thước chuẩn 28×28).

---

## 5. Bonus · Diffusion (`TinyUNet`, 349,633 tham số, `epochs=3`)

| Sampler | `network_calls` | Thời gian sinh 64 ảnh (`seconds_for_64`) | `ms_per_call` | Ảnh mẫu |
|---|---:|---:|---:|---|
| `ddim_eta1` | 200 | 20.79 s | 103.9 ms | [samples_200.png](samples_200.png) |
| `ddim_eta1` | 20 | 2.10 s | 104.8 ms | [samples_20.png](samples_20.png) |
| `ddim_eta1` | 5 | 0.53 s | 105.8 ms | [samples_5.png](samples_5.png) |

- **Nhận xét**: Thời gian sinh ảnh tỉ lệ gần như tuyến tính với số lần gọi mạng (`20.79s` → `2.10s` giảm ~9.9× khi giảm từ 200 xuống 20 bước; xuống `0.53s` ở 5 bước). Về chất lượng, `samples_200.png` cho nét chữ rõ và nền sạch nhất; `samples_20.png` vẫn giữ được hình dáng chữ số ở mức chấp nhận được với tốc độ nhanh hơn ~10×; còn `samples_5.png` bị mờ, nhòe và nhiều mẫu biến dạng do bước nhảy DDIM quá thô.
