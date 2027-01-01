import math
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.datasets import make_swiss_roll

# Cố định seed để tái lập kết quả
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 1. TẠO & CHUẨN HÓA DỮ LIỆU 2D SWISS ROLL
# ==========================================
def get_swiss_roll(n_samples=10000):
    data_3d, _ = make_swiss_roll(n_samples=n_samples, noise=0.25)
    # Lấy mặt phẳng (x, z) để ra hình xoắn ốc 2D
    data_2d = data_3d[:, [0, 2]].astype(np.float32)
    # Chuẩn hóa về mean = 0, std = 1 (Variance-Preserving)
    data_2d = (data_2d - data_2d.mean(axis=0)) / data_2d.std(axis=0)
    return torch.from_numpy(data_2d)


# ==========================================
# 2. THIẾT LẬP LỊCH NHIỄU & QUÁ TRÌNH THUẬN
# ==========================================
class DiffusionSchedule:
    def __init__(self, T=200, beta_start=1e-4, beta_end=0.06, device="cpu"):
        self.T = T
        self.betas = torch.linspace(beta_start, beta_end, T, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

        # Các hệ số tính sẵn cho công thức nhảy cóc và hậu nghiệm Bayes
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

        # Phương sai hậu nghiệm: \tilde{\beta}_t = \beta_t * (1 - \bar{\alpha}_{t-1}) / (1 - \bar{\alpha}_t)
        alpha_bars_prev = torch.cat([torch.tensor([1.0], device=device), self.alpha_bars[:-1]])
        self.posterior_variance = self.betas * (1.0 - alpha_bars_prev) / (1.0 - self.alpha_bars)

        print(f"[Kiểm tra biên] alpha_bar[T-1] = {self.alpha_bars[-1].item():.6f} (càng gần 0 càng tốt)")

    def q_sample(self, x0, t, eps=None):
        """Công thức nhảy cóc: x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * eps"""
        if eps is None:
            eps = torch.randn_like(x0)
        c1 = self.sqrt_alpha_bars[t].unsqueeze(-1)
        c2 = self.sqrt_one_minus_alpha_bars[t].unsqueeze(-1)
        return c1 * x0 + c2 * eps, eps


# ==========================================
# 3. MẠNG MLP DỰ ĐOÁN NHIỄU + TIME EMBEDDING
# ==========================================
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class DenoiseMLP(nn.Module):
    def __init__(self, hidden_dim=128, time_dim=32):
        super().__init__()
        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.net = nn.Sequential(
            nn.Linear(2 + time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x_t, t):
        t_vec = self.time_emb(t)
        return self.net(torch.cat([x_t, t_vec], dim=-1))


# ==========================================
# 4. HUẤN LUYỆN (L_simple = MSE)
# ==========================================
def train_ddpm(data, schedule, epochs=250, batch_size=512, lr=1e-3):
    model = DenoiseMLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    dataset = torch.utils.data.TensorDataset(data)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    losses = []

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for (x0,) in loader:
            x0 = x0.to(device)
            # Rút ngẫu nhiên bước thời gian t ~ Uniform({0, ..., T-1})
            t = torch.randint(0, schedule.T, (x0.size(0),), device=device)

            # Quá trình thuận: tạo x_t và lưu nhiễu thật eps
            x_t, eps = schedule.q_sample(x0, t)

            # Dự đoán nhiễu và tối ưu L_simple
            eps_pred = model(x_t, t)
            loss = criterion(eps_pred, eps)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        losses.append(avg_loss)
        if epoch % 50 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{epochs} | MSE Loss: {avg_loss:.4f}")

    return model, losses


# ==========================================
# 5. LẤY MẪU NGƯỢC (REVERSE SAMPLING)
# ==========================================
@torch.no_grad()
def sample_ddpm(model, schedule, n_samples=3000, snapshot_steps=(200, 150, 100, 50, 20, 0)):
    model.eval()
    # Khởi tạo từ nhiễu chuẩn x_T ~ N(0, I)
    x = torch.randn(n_samples, 2, device=device)
    snapshots = {}
    if schedule.T in snapshot_steps:
        snapshots[schedule.T] = x.cpu().numpy()

    for t in reversed(range(schedule.T)):
        t_batch = torch.full((n_samples,), t, device=device, dtype=torch.long)
        eps_pred = model(x, t_batch)

        beta_t = schedule.betas[t]
        alpha_t = schedule.alphas[t]
        sqrt_one_minus_abar = schedule.sqrt_one_minus_alpha_bars[t]

        # Công thức trung bình hậu nghiệm \mu_\theta(x_t, t)
        mean = (1.0 / torch.sqrt(alpha_t)) * (x - (beta_t / sqrt_one_minus_abar) * eps_pred)

        if t > 0:
            sigma_t = torch.sqrt(schedule.posterior_variance[t])
            x = mean + sigma_t * torch.randn_like(x)
        else:
            x = mean  # Bước cuối không cộng thêm nhiễu

        if t in snapshot_steps:
            snapshots[t] = x.cpu().numpy()

    return x.cpu().numpy(), snapshots


# ==========================================
# 6. CHẠY THỰC NGHIỆM & VẼ BIỂU ĐỒ KIỂM CHỨNG
# ==========================================
if __name__ == "__main__":
    data = get_swiss_roll(n_samples=10000)
    schedule = DiffusionSchedule(T=200, beta_start=1e-4, beta_end=0.06, device=device)

    model, losses = train_ddpm(data, schedule, epochs=250)
    generated, snapshots = sample_ddpm(model, schedule, n_samples=3000)

    # Hình 1: Tiến trình khử nhiễu từ x_T -> x_0
    steps = sorted(snapshots.keys(), reverse=True)
    fig, axes = plt.subplots(1, len(steps), figsize=(18, 3))
    for ax, step in zip(axes, steps):
        pts = snapshots[step]
        ax.scatter(pts[:, 0], pts[:, 1], s=3, alpha=0.5, color="#1f77b4")
        ax.set_title(f"t = {step}")
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect("equal")
    plt.suptitle("Quá trình khử nhiễu ngược (DDPM Reverse Process)")
    plt.tight_layout()
    plt.savefig("step1_reverse_process.png", dpi=150)

    # Hình 2: So sánh phân phối thật vs. mô hình sinh + Đường cong Loss
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    real_np = data[:3000].numpy()
    ax1.scatter(real_np[:, 0], real_np[:, 1], s=4, alpha=0.35, label="Dữ liệu thật $q(x_0)$", color="gray")
    ax1.scatter(generated[:, 0], generated[:, 1], s=4, alpha=0.5, label="DDPM sinh $p_\\theta(x_0)$", color="crimson")
    ax1.set_title("Đối chiếu phân phối thật và phân phối sinh")
    ax1.set_aspect("equal")
    ax1.legend()

    ax2.plot(losses, color="#2ca02c")
    ax2.set_title("Hàm mất mát huấn luyện ($L_{simple}$)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MSE Loss")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("step1_comparison.png", dpi=150)
    plt.show()