import time
import tempfile
import torch
import gradio as gr
from PIL import Image
from torchvision.utils import make_grid

from step2_ddpm_mnist import SimpleUNet, DiffusionSchedule, to_display_range

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 1. NẠP CHECKPOINT ĐÃ HUẤN LUYỆN
# ==========================================
def load_model(ckpt_path="ddpm_mnist.pt"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = SimpleUNet(in_ch=1, base_ch=ckpt["base_ch"], time_dim=128).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    schedule = DiffusionSchedule(T=ckpt["T"], beta_start=1e-4, beta_end=0.02, device=device)
    return model, schedule


MODEL, SCHEDULE = load_model("ddpm_mnist.pt")


def tensor_to_pil_grid(tensor, nrow=4, scale=3):
    """Chuyển batch ảnh [-1, 1] thành ảnh lưới PIL sắc nét (upscale kiểu NEAREST)"""
    grid = make_grid(to_display_range(tensor), nrow=nrow, padding=2)
    arr = grid.clamp(0.0, 1.0).mul(255).byte().permute(1, 2, 0).numpy()
    img = Image.fromarray(arr)
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


# ==========================================
# 2. LẤY MẪU DDIM KÈM GHI KHUNG HÌNH GIF
# ==========================================
@torch.no_grad()
def ddim_sample_with_frames(x_T, num_steps=50, eta=0.0, record_frames=False):
    x = x_T.clone()
    n = x.size(0)
    timesteps = torch.linspace(0, SCHEDULE.T - 1, num_steps).long().to(device)

    frames = []
    if record_frames:
        frames.append(tensor_to_pil_grid(x.cpu(), nrow=4, scale=3))
        # Chọn tối đa ~24 mốc trung gian để GIF mượt và gọn
        stride = max(1, num_steps // 24)

    for i in reversed(range(num_steps)):
        t = timesteps[i].item()
        t_prev = timesteps[i - 1].item() if i > 0 else -1

        t_batch = torch.full((n,), t, device=device, dtype=torch.long)
        eps_pred = MODEL(x, t_batch)

        abar_t = SCHEDULE.alpha_bars[t]
        abar_prev = SCHEDULE.alpha_bars[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)

        # Ước lượng ảnh sạch x0_pred
        x0_pred = (x - torch.sqrt(1.0 - abar_t) * eps_pred) / torch.sqrt(abar_t)
        x0_pred = x0_pred.clamp(-1.0, 1.0)

        # Bước cập nhật DDIM tổng quát (eta=0 -> ODE tất định, eta=1 -> SDE ngẫu nhiên)
        denom = (1.0 - abar_t).clamp(min=1e-8)
        sigma_t = eta * torch.sqrt(((1.0 - abar_prev) / denom) * (1.0 - abar_t / abar_prev))
        dir_xt = torch.sqrt(torch.clamp(1.0 - abar_prev - sigma_t ** 2, min=0.0)) * eps_pred

        noise = torch.randn_like(x) if (eta > 0.0 and t_prev >= 0) else 0.0
        x = torch.sqrt(abar_prev) * x0_pred + dir_xt + sigma_t * noise

        if record_frames and (i % stride == 0 or i == 0):
            frames.append(tensor_to_pil_grid(x.cpu(), nrow=4, scale=3))

    return x.cpu(), frames


def generate_digits_demo(seed, num_steps, eta):
    t0 = time.time()
    gen = torch.Generator(device=device).manual_seed(int(seed))
    x_T = torch.randn((16, 1, 28, 28), generator=gen, device=device)

    samples, frames = ddim_sample_with_frames(
        x_T, num_steps=int(num_steps), eta=float(eta), record_frames=True
    )
    dt = time.time() - t0

    final_img = tensor_to_pil_grid(samples, nrow=4, scale=4)

    # Xuất ảnh động GIF (dừng 1.5s ở khung cuối để quan sát rõ kết quả)
    gif_file = tempfile.NamedTemporaryFile(suffix=".gif", delete=False)
    durations = [110] * (len(frames) - 1) + [1500]
    frames[0].save(
        gif_file.name,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
    )

    mode = "ODE tất định (η = 0)" if eta == 0 else f"SDE ngẫu nhiên (η = {eta:.2f})"
    info = f"**Hoàn tất trong `{dt:.2f}s`** | Số bước DDIM: `{int(num_steps)}` | Chế độ: `{mode}` | Thiết bị: `{device}`"
    return final_img, gif_file.name, info


# ==========================================
# 3. NỘI SUY KHÔNG GIAN NHIỄU (SLERP VS. LERP)
# ==========================================
def slerp(z1, z2, lam):
    v1, v2 = z1.flatten(), z2.flatten()
    cos_omega = torch.clamp(torch.dot(v1, v2) / (v1.norm() * v2.norm()), -1.0, 1.0)
    omega = torch.acos(cos_omega)
    if omega.abs() < 1e-6:
        return (1.0 - lam) * z1 + lam * z2
    return (torch.sin((1.0 - lam) * omega) / torch.sin(omega)) * z1 + (
        torch.sin(lam * omega) / torch.sin(omega)
    ) * z2


def interpolate_demo(seed1, seed2, num_steps):
    t0 = time.time()
    g1 = torch.Generator(device=device).manual_seed(int(seed1))
    g2 = torch.Generator(device=device).manual_seed(int(seed2))
    z1 = torch.randn((1, 1, 28, 28), generator=g1, device=device)
    z2 = torch.randn((1, 1, 28, 28), generator=g2, device=device)

    n_interp = 9
    lambdas = torch.linspace(0.0, 1.0, n_interp)
    z_slerp = torch.cat([slerp(z1, z2, l.item()) for l in lambdas], dim=0)
    z_lerp = torch.cat([(1.0 - l.item()) * z1 + l.item() * z2 for l in lambdas], dim=0)

    imgs_slerp, _ = ddim_sample_with_frames(z_slerp, num_steps=int(num_steps), eta=0.0)
    imgs_lerp, _ = ddim_sample_with_frames(z_lerp, num_steps=int(num_steps), eta=0.0)
    dt = time.time() - t0

    img_slerp = tensor_to_pil_grid(imgs_slerp, nrow=n_interp, scale=3)
    img_lerp = tensor_to_pil_grid(imgs_lerp, nrow=n_interp, scale=3)
    info = f"**Nội suy xong trong `{dt:.2f}s`** (`λ` từ `0.00` đến `1.00`, DDIM `{int(num_steps)}` bước, `η = 0`)."
    return img_slerp, img_lerp, info


# ==========================================
# 4. GIAO DIỆN GRADIO
# ==========================================
with gr.Blocks(title="Demo DDPM / DDIM — Đồ án TTNT") as demo:
    gr.Markdown(
        "# Mô hình Khuếch tán (DDPM / DDIM) trên MNIST\n"
        "Demo tương tác kiểm chứng quá trình khử nhiễu ngược (Reverse Process) và hình học không gian nhiễu 784 chiều."
    )

    with gr.Tab("1. Sinh chữ số & GIF khử nhiễu"):
        with gr.Row():
            seed_in = gr.Number(value=42, label="Random Seed (cố định nhiễu x_T)", precision=0)
            steps_in = gr.Slider(10, 100, value=50, step=5, label="Số bước DDIM")
            eta_in = gr.Slider(0.0, 1.0, value=0.0, step=0.1, label="Hệ số ngẫu nhiên η (0 = ODE tất định, 1 = DDPM)")
        btn_gen = gr.Button("Sinh 16 chữ số mới", variant="primary")
        status_gen = gr.Markdown()

        with gr.Row():
            out_img = gr.Image(label="Kết quả cuối cùng (x_0)")
            out_gif = gr.Image(label="Ảnh động quá trình khử nhiễu (x_T → x_0)")

        btn_gen.click(
            fn=generate_digits_demo,
            inputs=[seed_in, steps_in, eta_in],
            outputs=[out_img, out_gif, status_gen],
        )

    with gr.Tab("2. Nội suy Slerp vs. Lerp"):
        with gr.Row():
            s1_in = gr.Number(value=12, label="Seed chữ số nguồn (λ = 0)", precision=0)
            s2_in = gr.Number(value=99, label="Seed chữ số đích (λ = 1)", precision=0)
            steps_interp = gr.Slider(10, 100, value=50, step=10, label="Số bước DDIM")
        btn_interp = gr.Button("Chạy nội suy biến hình", variant="primary")
        status_interp = gr.Markdown()

        out_slerp = gr.Image(label="Slerp — Nội suy cầu (bảo toàn phương sai Var = 1)")
        out_lerp = gr.Image(label="Lerp — Nội suy tuyến tính (phương sai suy giảm ở giữa)")

        btn_interp.click(
            fn=interpolate_demo,
            inputs=[s1_in, s2_in, steps_interp],
            outputs=[out_slerp, out_lerp, status_interp],
        )

if __name__ == "__main__":
    demo.launch()