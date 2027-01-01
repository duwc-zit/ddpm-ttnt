import math
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid
import matplotlib.pyplot as plt

# Cố định seed và chọn thiết bị
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Thiết bị đang dùng] {device}")


# ==========================================
# 1. DỮ LIỆU MNIST (CHUẨN HÓA VỀ [-1, 1])
# ==========================================
def get_mnist_loader(batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),                  # [0, 1]
        transforms.Normalize((0.5,), (0.5,)),   # [-1, 1] khớp tâm 0 của N(0, I)
    ])
    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))


# ==========================================
# 2. LỊCH NHIỄU TUYẾN TÍNH (T = 1000 CHUẨN DDPM)
# ==========================================
class DiffusionSchedule:
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.T = T
        self.betas = torch.linspace(beta_start, beta_end, T, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

        alpha_bars_prev = torch.cat([torch.tensor([1.0], device=device), self.alpha_bars[:-1]])
        self.posterior_variance = self.betas * (1.0 - alpha_bars_prev) / (1.0 - self.alpha_bars)

        print(f"[Kiểm tra biên] alpha_bar[T-1] = {self.alpha_bars[-1].item():.6f}")

    def q_sample(self, x0, t, eps=None):
        """x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * eps cho tensor 4D (B, C, H, W)"""
        if eps is None:
            eps = torch.randn_like(x0)
        c1 = self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)
        c2 = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)
        return c1 * x0 + c2 * eps, eps


# ==========================================
# 3. KIẾN TRÚC U-NET GỌN + TIME EMBEDDING
# ==========================================
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    """Khối Residual tích chập kết hợp GroupNorm, SiLU và Time Embedding"""
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch))

        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.act = nn.SiLU()
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.act(self.norm1(self.conv1(x)))
        # Bơm thông tin bước thời gian t vào từng kênh đặc trưng
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        h = self.act(self.norm2(self.conv2(h)))
        return h + self.skip(x)


class SimpleUNet(nn.Module):
    """U-Net 2 tầng downsampling cho ảnh 28x28: 28 -> 14 -> 7 -> 14 -> 28"""
    def __init__(self, in_ch=1, base_ch=64, time_dim=128):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Đầu vào
        self.init_conv = nn.Conv2d(in_ch, base_ch, kernel_size=3, padding=1)

        # Encoder (28 -> 14 -> 7)
        self.down1 = ResBlock(base_ch, base_ch, time_dim)
        self.pool1 = nn.Conv2d(base_ch, base_ch, kernel_size=4, stride=2, padding=1)       # 28 -> 14

        self.down2 = ResBlock(base_ch, base_ch * 2, time_dim)
        self.pool2 = nn.Conv2d(base_ch * 2, base_ch * 2, kernel_size=4, stride=2, padding=1)  # 14 -> 7

        # Bottleneck (7x7)
        self.mid1 = ResBlock(base_ch * 2, base_ch * 4, time_dim)
        self.mid2 = ResBlock(base_ch * 4, base_ch * 2, time_dim)

        # Decoder (7 -> 14 -> 28) kèm Skip Connections
        self.up2 = nn.ConvTranspose2d(base_ch * 2, base_ch * 2, kernel_size=4, stride=2, padding=1)  # 7 -> 14
        self.dec2 = ResBlock(base_ch * 4, base_ch, time_dim)

        self.up1 = nn.ConvTranspose2d(base_ch, base_ch, kernel_size=4, stride=2, padding=1)          # 14 -> 28
        self.dec1 = ResBlock(base_ch * 2, base_ch, time_dim)

        # Đầu ra dự đoán nhiễu (cùng kích thước ảnh gốc)
        self.out_conv = nn.Sequential(
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, in_ch, kernel_size=1),
        )

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        h0 = self.init_conv(x)
        h1 = self.down1(h0, t_emb)                 # (B, C, 28, 28)
        h2 = self.down2(self.pool1(h1), t_emb)     # (B, 2C, 14, 14)

        m = self.mid1(self.pool2(h2), t_emb)       # (B, 4C, 7, 7)
        m = self.mid2(m, t_emb)                    # (B, 2C, 7, 7)

        u2 = self.up2(m)                           # (B, 2C, 14, 14)
        u2 = self.dec2(torch.cat([u2, h2], dim=1), t_emb)  # (B, C, 14, 14)

        u1 = self.up1(u2)                          # (B, C, 28, 28)
        u1 = self.dec1(torch.cat([u1, h1], dim=1), t_emb)  # (B, C, 28, 28)

        return self.out_conv(u1)


# ==========================================
# 4. VÒNG LẶP HUẤN LUYỆN
# ==========================================
def train_ddpm_mnist(epochs=15, batch_size=128, base_ch=64, lr=2e-4):
    loader = get_mnist_loader(batch_size=batch_size)
    schedule = DiffusionSchedule(T=1000, beta_start=1e-4, beta_end=0.02, device=device)
    model = SimpleUNet(in_ch=1, base_ch=base_ch, time_dim=128).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Số tham số U-Net] {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    losses = []

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for x0, _ in loader:
            x0 = x0.to(device)
            t = torch.randint(0, schedule.T, (x0.size(0),), device=device)
            x_t, eps = schedule.q_sample(x0, t)

            eps_pred = model(x_t, t)
            loss = criterion(eps_pred, eps)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        losses.append(avg_loss)
        elapsed = time.time() - t0
        print(f"Epoch {epoch:2d}/{epochs} | MSE Loss: {avg_loss:.4f} | Thời gian: {elapsed:.1f}s")

    # Lưu trọng số để dùng lại cho Bước 3 (DDIM / Ablation / Demo)
    torch.save(
        {"model_state": model.state_dict(), "base_ch": base_ch, "T": schedule.T},
        "ddpm_mnist.pt",
    )
    print("[Đã lưu mô hình] ddpm_mnist.pt")
    return model, schedule, losses


# ==========================================
# 5. LẤY MẪU NGƯỢC & LƯU ẢNH KIỂM CHỨNG
# ==========================================
@torch.no_grad()
def sample_mnist(model, schedule, n_samples=16, snapshot_steps=(1000, 750, 500, 250, 100, 50, 0)):
    model.eval()
    x = torch.randn(n_samples, 1, 28, 28, device=device)
    snapshots = {}
    if schedule.T in snapshot_steps:
        snapshots[schedule.T] = x.cpu().clone()

    for t in reversed(range(schedule.T)):
        t_batch = torch.full((n_samples,), t, device=device, dtype=torch.long)
        eps_pred = model(x, t_batch)

        beta_t = schedule.betas[t]
        alpha_t = schedule.alphas[t]
        sqrt_one_minus_abar = schedule.sqrt_one_minus_alpha_bars[t]

        mean = (1.0 / torch.sqrt(alpha_t)) * (x - (beta_t / sqrt_one_minus_abar) * eps_pred)
        if t > 0:
            x = mean + torch.sqrt(schedule.posterior_variance[t]) * torch.randn_like(x)
        else:
            x = mean

        if t in snapshot_steps:
            snapshots[t] = x.cpu().clone()

    return x.cpu(), snapshots


def to_display_range(tensor):
    """Đưa ảnh từ [-1, 1] về [0, 1] để vẽ"""
    return (tensor.clamp(-1.0, 1.0) + 1.0) / 2.0


if __name__ == "__main__":
    # Nếu chạy thuần CPU, đổi base_ch=32, epochs=8 hoặc chuyển file này lên Google Colab (GPU T4)
    base_ch = 64 if device.type == "cuda" else 32
    epochs = 15 if device.type == "cuda" else 8

    model, schedule, losses = train_ddpm_mnist(epochs=epochs, batch_size=128, base_ch=base_ch, lr=2e-4)

    t_sample = time.time()
    samples, snapshots = sample_mnist(model, schedule, n_samples=16)
    print(f"[Thời gian sinh 16 ảnh với {schedule.T} bước] {time.time() - t_sample:.2f}s")

    # Hình 1: Lưới 4x4 chữ số sinh mới hoàn toàn từ nhiễu trắng
    grid = make_grid(to_display_range(samples), nrow=4, padding=2)
    plt.figure(figsize=(5, 5))
    plt.imshow(grid.permute(1, 2, 0).squeeze(), cmap="gray")
    plt.axis("off")
    plt.title("16 chữ số MNIST sinh bởi DDPM")
    plt.tight_layout()
    plt.savefig("step2_mnist_samples.png", dpi=150)

    # Hình 2: Quá trình khử nhiễu theo trục thời gian cho 4 ảnh mẫu
    steps = sorted(snapshots.keys(), reverse=True)
    fig, axes = plt.subplots(4, len(steps), figsize=(len(steps) * 1.8, 7))
    for row in range(4):
        for col, step in enumerate(steps):
            img = to_display_range(snapshots[step][row, 0])
            axes[row, col].imshow(img, cmap="gray")
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(f"t = {step}")
    plt.suptitle("Quá trình khử nhiễu ngược trên MNIST (x_T -> x_0)")
    plt.tight_layout()
    plt.savefig("step2_mnist_trajectory.png", dpi=150)

    # Hình 3: Đường cong Loss
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(losses) + 1), losses, marker="o")
    plt.title("Hàm mất mát huấn luyện DDPM trên MNIST ($L_{simple}$)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("step2_mnist_loss.png", dpi=150)
    plt.show()