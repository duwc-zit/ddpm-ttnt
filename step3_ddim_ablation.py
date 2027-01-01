import time
import math
import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

# Tái sử dụng đúng kiến trúc và lịch nhiễu từ Bước 2
from step2_ddpm_mnist import SimpleUNet, DiffusionSchedule, to_display_range

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 1. NẠP TRỌNG SỐ ĐÃ TRAIN (KHÔNG TRAIN LẠI)
# ==========================================
def load_trained_model(ckpt_path="ddpm_mnist.pt"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = SimpleUNet(in_ch=1, base_ch=ckpt["base_ch"], time_dim=128).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    schedule = DiffusionSchedule(T=ckpt["T"], beta_start=1e-4, beta_end=0.02, device=device)
    print(f"[Đã nạp {ckpt_path}] base_ch={ckpt['base_ch']}, T={ckpt['T']}")
    return model, schedule


# ==========================================
# 2. LẤY MẪU DDPM & DDIM TỪ CÙNG NHIỄU BAN ĐẦU
# ==========================================
@torch.no_grad()
def ddpm_sample_from_noise(model, schedule, x_T):
    """DDPM gốc (1000 bước Markov ngẫu nhiên)"""
    x = x_T.clone()
    n = x.size(0)
    for t in reversed(range(schedule.T)):
        t_batch = torch.full((n,), t, device=device, dtype=torch.long)
        eps_pred = model(x, t_batch)

        beta_t = schedule.betas[t]
        alpha_t = schedule.alphas[t]
        sqrt_one_minus_abar = schedule.sqrt_one_minus_alpha_bars[t]

        mean = (1.0 / torch.sqrt(alpha_t)) * (x - (beta_t / sqrt_one_minus_abar) * eps_pred)
        if t > 0:
            x = mean + torch.sqrt(schedule.posterior_variance[t]) * torch.randn_like(x)
        else:
            x = mean
    return x.cpu()


@torch.no_grad()
def ddim_sample_from_noise(model, schedule, x_T, num_steps=50, eta=0.0):
    """
    DDIM (Song et al., 2020):
    - eta = 0.0: hoàn toàn tất định (Probability Flow ODE)
    - eta = 1.0: khôi phục phương sai ngẫu nhiên giống DDPM
    """
    x = x_T.clone()
    n = x.size(0)
    timesteps = torch.linspace(0, schedule.T - 1, num_steps).long().to(device)

    for i in reversed(range(num_steps)):
        t = timesteps[i].item()
        t_prev = timesteps[i - 1].item() if i > 0 else -1

        t_batch = torch.full((n,), t, device=device, dtype=torch.long)
        eps_pred = model(x, t_batch)

        abar_t = schedule.alpha_bars[t]
        abar_prev = schedule.alpha_bars[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)

        # Dự đoán ảnh sạch \hat{x}_0 từ x_t và \epsilon_\theta
        x0_pred = (x - torch.sqrt(1.0 - abar_t) * eps_pred) / torch.sqrt(abar_t)
        x0_pred = x0_pred.clamp(-1.0, 1.0)

        # Tính sigma_t và hướng di chuyển về x_{t_prev}
        sigma_t = eta * torch.sqrt(
            ((1.0 - abar_prev) / (1.0 - abar_t)) * (1.0 - abar_t / abar_prev)
        )
        dir_xt = torch.sqrt(torch.clamp(1.0 - abar_prev - sigma_t ** 2, min=0.0)) * eps_pred

        noise = torch.randn_like(x) if (eta > 0.0 and t_prev >= 0) else 0.0
        x = torch.sqrt(abar_prev) * x0_pred + dir_xt + sigma_t * noise

    return x.cpu()


# ==========================================
# 3. NỘI SUY CẦU (SLERP) VS. TUYẾN TÍNH (LERP)
# ==========================================
def slerp(z1, z2, lam):
    """Nội suy trên mặt cầu đơn vị để bảo toàn phương sai trong không gian 784 chiều"""
    v1 = z1.flatten()
    v2 = z2.flatten()
    cos_omega = torch.clamp(torch.dot(v1, v2) / (v1.norm() * v2.norm()), -1.0, 1.0)
    omega = torch.acos(cos_omega)
    if omega.abs() < 1e-6:
        return (1.0 - lam) * z1 + lam * z2
    return (torch.sin((1.0 - lam) * omega) / torch.sin(omega)) * z1 + (
        torch.sin(lam * omega) / torch.sin(omega)
    ) * z2


def run_interpolation_experiment(model, schedule, n_interp=9):
    torch.manual_seed(123)
    z1 = torch.randn(1, 1, 28, 28, device=device)
    z2 = torch.randn(1, 1, 28, 28, device=device)
    lambdas = torch.linspace(0.0, 1.0, n_interp)

    z_slerp = torch.cat([slerp(z1, z2, l.item()) for l in lambdas], dim=0)
    z_lerp = torch.cat([(1.0 - l.item()) * z1 + l.item() * z2 for l in lambdas], dim=0)

    imgs_slerp = ddim_sample_from_noise(model, schedule, z_slerp, num_steps=50, eta=0.0)
    imgs_lerp = ddim_sample_from_noise(model, schedule, z_lerp, num_steps=50, eta=0.0)

    fig, axes = plt.subplots(2, n_interp, figsize=(n_interp * 1.4, 3.2))
    for i in range(n_interp):
        axes[0, i].imshow(to_display_range(imgs_slerp[i, 0]), cmap="gray")
        axes[0, i].axis("off")
        axes[0, i].set_title(f"λ={lambdas[i]:.2f}", fontsize=8)

        axes[1, i].imshow(to_display_range(imgs_lerp[i, 0]), cmap="gray")
        axes[1, i].axis("off")

    axes[0, 0].set_ylabel("Slerp\n(Var=1)", rotation=0, labelpad=28, va="center", fontsize=9)
    axes[1, 0].set_ylabel("Lerp\n(Var<1)", rotation=0, labelpad=28, va="center", fontsize=9)
    plt.suptitle("So sánh nội suy không gian nhiễu DDIM (50 bước, η=0): Slerp vs. Lerp")
    plt.tight_layout()
    plt.savefig("step3_slerp_vs_lerp.png", dpi=150)


# ==========================================
# 4. ĐỒ THỊ PHÂN TÍCH LINEAR VS. COSINE SCHEDULE
# ==========================================
def plot_schedule_analysis(T=1000):
    # Linear schedule (Ho et al., 2020)
    betas_lin = torch.linspace(1e-4, 0.02, T)
    abar_lin = torch.cumprod(1.0 - betas_lin, dim=0)

    # Cosine schedule (Nichol & Dhariwal, 2021)
    s = 0.008
    steps = torch.arange(T + 1, dtype=torch.float64)
    f_t = torch.cos(((steps / T) + s) / (1.0 + s) * (math.pi / 2.0)) ** 2
    abar_cos = (f_t / f_t[0])[1:].float()

    snr_lin = torch.log10(abar_lin / (1.0 - abar_lin).clamp(min=1e-8))
    snr_cos = torch.log10(abar_cos / (1.0 - abar_cos).clamp(min=1e-8))
    t_axis = range(1, T + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(t_axis, abar_lin, label="Linear Schedule", linewidth=2)
    ax1.plot(t_axis, abar_cos, label="Cosine Schedule", linewidth=2)
    ax1.set_title(r"Lượng tín hiệu còn lại $\bar{\alpha}_t$")
    ax1.set_xlabel("Bước thời gian t")
    ax1.set_ylabel(r"$\bar{\alpha}_t$")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(t_axis, snr_lin, label="Linear Schedule", linewidth=2)
    ax2.plot(t_axis, snr_cos, label="Cosine Schedule", linewidth=2)
    ax2.set_title(r"Log tỷ số tín hiệu trên nhiễu $\log_{10}\mathrm{SNR}(t)$")
    ax2.set_xlabel("Bước thời gian t")
    ax2.set_ylabel(r"$\log_{10}(\bar{\alpha}_t / (1-\bar{\alpha}_t))$")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("step3_schedule_math.png", dpi=150)


# ==========================================
# 5. CHẠY ĐỐI CHỨNG TOÀN BỘ
# ==========================================
if __name__ == "__main__":
    model, schedule = load_trained_model("ddpm_mnist.pt")

    # Cố định cùng một batch nhiễu x_T (8 ảnh) để so sánh công bằng
    torch.manual_seed(7)
    x_T = torch.randn(8, 1, 28, 28, device=device)

    configs = [
        ("DDPM (1000 bước)", lambda: ddpm_sample_from_noise(model, schedule, x_T)),
        ("DDIM (100 bước)", lambda: ddim_sample_from_noise(model, schedule, x_T, num_steps=100, eta=0.0)),
        ("DDIM (50 bước)", lambda: ddim_sample_from_noise(model, schedule, x_T, num_steps=50, eta=0.0)),
        ("DDIM (20 bước)", lambda: ddim_sample_from_noise(model, schedule, x_T, num_steps=20, eta=0.0)),
        ("DDIM (10 bước)", lambda: ddim_sample_from_noise(model, schedule, x_T, num_steps=10, eta=0.0)),
    ]

    results = []
    print("\n--- BẢNG SO SÁNH TỐC ĐỘ SINH 8 ẢNH ---")
    t_base = None
    for name, fn in configs:
        t0 = time.time()
        imgs = fn()
        dt = time.time() - t0
        if t_base is None:
            t_base = dt
        speedup = t_base / dt
        print(f"{name:18s} | Thời gian: {dt:6.2f}s | Tăng tốc: {speedup:5.1f}x")
        results.append((name, dt, imgs))

    # Hình 1: So sánh trực quan theo hàng từ cùng seed nhiễu x_T
    fig, axes = plt.subplots(len(results), 8, figsize=(12, len(results) * 1.5))
    for row, (name, dt, imgs) in enumerate(results):
        for col in range(8):
            axes[row, col].imshow(to_display_range(imgs[col, 0]), cmap="gray")
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            for spine in axes[row, col].spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(f"{name}\n({dt:.2f}s)", rotation=0, labelpad=62, va="center", fontsize=8)
    plt.suptitle("Đối chứng DDPM vs. DDIM trên cùng nhiễu đầu vào $x_T$")
    plt.tight_layout()
    plt.savefig("step3_ddpm_vs_ddim.png", dpi=150)

    # Hình 2 & 3: Nội suy Slerp và phân tích lịch nhiễu
    run_interpolation_experiment(model, schedule)
    plot_schedule_analysis(schedule.T)

    print("\n[Hoàn tất Bước 3] Đã lưu: step3_ddpm_vs_ddim.png, step3_slerp_vs_lerp.png, step3_schedule_math.png")
    plt.show()