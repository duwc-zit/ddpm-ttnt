# DDPM & DDIM Diffusion Model (`ddpm-ttnt`)

Dự án thực hành mô hình khuếch tán (Diffusion Models) cho môn **Trí tuệ nhân tạo (TTNT)**, cài đặt bằng **PyTorch** (chạy trên CPU), gồm đầy đủ chuỗi thí nghiệm từ không gian 2D đến MNIST, đối chứng tốc độ/chất lượng DDPM vs. DDIM, nội suy không gian ẩn và giao diện demo Gradio.

## 1. Cấu trúc dự án

- `step1_ddpm_2d.py`: Thử nghiệm quá trình khuếch tán & khử nhiễu trên dữ liệu 2D (trực quan hóa quỹ đạo hạt).
- `step2_ddpm_mnist.py`: Huấn luyện mô hình **DDPM** (U-Net + Time Embedding, `base_ch=32`, `T=1000`) trên tập **MNIST**, xuất trọng số `ddpm_mnist.pt`.
- `step3_ddim_ablation.py`: Ablation study so sánh **DDPM vs. DDIM** (số bước lấy mẫu `1000, 100, 50, 20, 10`) và nội suy **Slerp vs. Lerp**, xuất các hình đối chứng (`step3_ddpm_vs_ddim.png`, `step3_slerp_vs_lerp.png`, `step3_schedule_math.png`).
- `step4_demo_app.py`: Ứng dụng tương tác **Gradio** (chạy local tại `http://127.0.0.1:7860`), hỗ trợ sinh ảnh và nội suy biến hình giữa hai seed.

## 2. Cơ sở toán học & các tính toán cốt lõi

### 2.1. Quá trình thuận (Forward Process — thêm nhiễu)
Với lịch nhiễu $\beta_t \in (0, 1)$, đặt $\alpha_t = 1 - \beta_t$ và tích lũy:

$$\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$$

Nhờ tính chất cộng của biến ngẫu nhiên Gauss, ta lấy mẫu trực tiếp $x_t$ tại bước $t$ từ ảnh gốc $x_0$ mà không cần lặp $t$ lần:

$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

- **Kiểm chứng thực nghiệm trên bộ tham số hiện tại ($T = 1000$):** log kiểm tra biên cho $\bar{\alpha}_{T-1} = 0.000040$, nghĩa là tín hiệu gốc còn lại chỉ $\sqrt{\bar{\alpha}_{T-1}} \approx 0.0063$ và phương sai nhiễu đạt $1 - \bar{\alpha}_{T-1} \approx 0.99996$ (gần như nhiễu Gauss thuần khiết ở cuối chuỗi).

### 2.2. Quá trình ngược & hàm mất mát (Reverse Process & Training Objective)
Mạng U-Net có nhúng thời gian (Time Embedding) dự đoán nhiễu $\epsilon_\theta(x_t, t)$ để tối thiểu hóa sai số bình phương trung bình:

$$\mathcal{L}_{\text{simple}}(\theta) = \mathbb{E}_{t, x_0, \epsilon}\left[\left\|\epsilon - \epsilon_\theta(x_t, t)\right\|^2\right]$$

Khi suy diễn, từ ước lượng $\hat{x}_0$:

$$\hat{x}_0 = \frac{x_t - \sqrt{1 - \bar{\alpha}_t}\,\epsilon_\theta(x_t, t)}{\sqrt{\bar{\alpha}_t}}$$

- **DDPM** lấy mẫu Markov tuần tự đủ $T$ bước (chậm trên CPU).
- **DDIM** tổng quát hóa quá trình lấy mẫu sang chuỗi bước con $\tau_1, \dots, \tau_S$ ($S \ll T$); khi tham số ngẫu nhiên $\eta = 0$, quá trình sinh trở thành tất định, cho phép nhảy bước lớn mà vẫn giữ cấu trúc chữ số.

### 2.3. Tính toán hệ số tăng tốc (Speedup) trên CPU
Hệ số tăng tốc được tính theo tỷ lệ thời gian sinh 8 ảnh:

$$\text{Speedup} = \frac{t_{\text{DDPM}(1000)}}{t_{\text{DDIM}(S)}}$$

| Cấu hình lấy mẫu | Thời gian sinh 8 ảnh | Speedup (tính từ log) | Tỷ lệ tính nhanh từ số làm tròn | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| DDPM (1000 bước) | `6.49s` | `1.0x` | `1.00x` | Baseline chuẩn |
| DDIM (100 bước) | `0.64s` | `10.1x` | `10.14x` | Giảm ~90% thời gian |
| DDIM (50 bước) | `0.32s` | `20.1x` | `20.28x` | Cân bằng tốc độ/chất lượng |
| DDIM (20 bước) | `0.14s` | `47.4x` | `46.36x` | Phản hồi nhanh cho demo |
| DDIM (10 bước) | `0.07s` | `95.8x` | `92.71x` | Nhanh nhất, dễ giảm chi tiết nét |

### 2.4. Nội suy không gian ẩn: Slerp vs. Lerp
Giả sử hai vector ẩn chuẩn hóa $\hat{z}_0, \hat{z}_1$ có góc $\Omega = \arccos(\hat{z}_0 \cdot \hat{z}_1)$ và tham số nội suy $\lambda \in [0, 1]$:

- **Lerp (nội suy tuyến tính):**
  $$z_{\text{lerp}}(\lambda) = (1 - \lambda)z_0 + \lambda z_1$$
  Với hai vector trực giao đơn vị, phương sai/độ dài bình phương biến thiên theo:
  $$\left\|(1 - \lambda)\hat{z}_0 + \lambda \hat{z}_1\right\|^2 = (1 - \lambda)^2 + \lambda^2$$
  Tại $\lambda = 0.5$, giá trị này chỉ còn $0.5$ (hiện tượng **suy giảm phương sai / mờ ở giữa** khi biến hình).

- **Slerp (nội suy cầu):**
  $$z_{\text{slerp}}(\lambda) = \frac{\sin((1 - \lambda)\Omega)}{\sin\Omega}\, z_0 + \frac{\sin(\lambda\Omega)}{\sin\Omega}\, z_1$$
  Giữ quỹ đạo nằm trên mặt cầu siêu phẳng nên **bảo toàn phương sai** ($\text{Var} \approx 1$), chuyển tiếp mượt hơn giữa hai seed.

## 3. Hướng dẫn chạy

```bash
source /home/viethd/ddpm-ttnt/.venv/bin/activate

# Huấn luyện / kiểm tra từng bước
python step1_ddpm_2d.py
python step2_ddpm_mnist.py
python step3_ddim_ablation.py

# Chạy demo Gradio
python step4_demo_app.py