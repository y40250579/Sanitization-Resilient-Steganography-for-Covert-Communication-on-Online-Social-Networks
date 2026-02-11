# python
# 文件: LBFGS_R_SUDS.py
import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import os
import glob
import random
import numpy as np
from datetime import datetime
from PIL import Image
from imageio.v2 import imread
from skimage.transform import resize

import torch
from torch import nn
from torch.optim import LBFGS

from utils import decodingNetwork, init_weights, calculate_psnr, calculate_ssim, logging, logger_info, mkdirs
import config as c
from improved_suds_ae import ImprovedSUDS_AE  # 使用你训练的 AE

# -------------------- 基本设置 --------------------
os.environ["CUDA_VISIBLE_DEVICES"] = c.gpu_id
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

logger_name = 'LBFGS_R_SUDS'
output_root = os.path.join(os.path.dirname(__file__), 'my_results')
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
image_save_dirs = os.path.join(output_root, f"{logger_name}_{timestamp}", os.path.basename(c.cover_dataset_dir))
mkdirs(image_save_dirs)
logger_info(logger_name, log_path=os.path.join(image_save_dirs, 'result.log'))
logger = logging.getLogger(logger_name)

# -------------------- 目标阈值 --------------------
TARGET_BER = 0.10  # 达到该阈值即早停

# -------------------- 损失函数 --------------------
criterion_stego = nn.MSELoss()
criterion_sanit = nn.MSELoss()
criterion_secret = nn.BCEWithLogitsLoss(reduction='mean')

# -------------------- 工具函数 --------------------
def to_gray(t):
    # t: (B,3,H,W) -> (B,1,H,W)
    return (0.299 * t[:, 0] + 0.587 * t[:, 1] + 0.114 * t[:, 2]).unsqueeze(1)

class NormWrapper(nn.Module):
    """
    动态归一化包装。对 3 通道用 RGB mean/std，对 1 通道用标量 mean/std。
    对输出做反归一化并裁剪到 [0,1]。
    """
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        m = torch.tensor(mean, dtype=torch.float32)
        s = torch.tensor(std, dtype=torch.float32)
        if m.ndim == 0:
            m = m.view(1)
        if s.ndim == 0:
            s = s.view(1)
        self.register_buffer('mean_rgb', m.view(1, -1, 1, 1))
        self.register_buffer('std_rgb', s.view(1, -1, 1, 1))
        mean_scalar = float(m.mean().item())
        std_scalar = float(s.mean().item())
        self.register_buffer('mean_gray', torch.tensor(mean_scalar).view(1, 1, 1, 1))
        self.register_buffer('std_gray', torch.tensor(std_scalar).view(1, 1, 1, 1))

    def forward(self, x):
        if x.shape[1] == 3:
            x_n = (x - self.mean_rgb) / self.std_rgb
            y, mu, logvar = self.model(x_n)
            y = torch.clamp(y * self.std_rgb + self.mean_rgb, 0, 1)
        else:
            x_n = (x - self.mean_gray) / self.std_gray
            y, mu, logvar = self.model(x_n)
            y = torch.clamp(y * self.std_gray + self.mean_gray, 0, 1)
        return y, mu, logvar

class AsVAE(nn.Module):
    """
    将 AE 适配为与 VAE 相同的输出签名：(y, None, None)
    """
    def __init__(self, ae):
        super().__init__()
        self.ae = ae

    def forward(self, x):
        y = self.ae(x)
        return y, None, None

def build_suds_with(in_ch: int, use_norm: bool):
    """
    构建 SUDS（AE）与包装器。返回 (model, desc)。
    注意 base 与训练保持一致。
    """
    model_ae = ImprovedSUDS_AE(in_channels=in_ch, base=96).to(device)
    # 加载权重
    if os.path.isfile(c.pre_trained_sanitized_model_path):
        try:
            ckpt = torch.load(c.pre_trained_sanitized_model_path, map_location=device)
            state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
            model_ae.load_state_dict(state, strict=True)
            logger.info(f'SUDS(AE) checkpoint loaded. in_channels={in_ch}, use_norm={use_norm}')
        except Exception as e:
            logger.warning(f'Load AE checkpoint failed (in_ch={in_ch}, norm={use_norm}): {e}')
    else:
        logger.warning('SUDS checkpoint not found.')

    model = AsVAE(model_ae).eval()
    setattr(model, 'expected_in_ch', in_ch)

    if use_norm:
        wrapped = NormWrapper(model, c.cifar_mean, c.cifar_std).to(device).eval()
        setattr(wrapped, 'expected_in_ch', in_ch)
        return wrapped, f'in_ch={in_ch}, norm=True(AE)'
    else:
        return model, f'in_ch={in_ch}, norm=False(AE)'

def evaluate_baseline_sanit_psnr(suds_model, first_cover_np):
    """计算基线 sanit_psnr：将原图过一遍 suds 并与原图比 PSNR。"""
    cover = first_cover_np.astype(np.float32) / 255.0
    cover = resize(cover, (c.cover_image_size, c.cover_image_size))
    cover_t = torch.from_numpy(cover).permute(2, 0, 1).unsqueeze(0).to(device)

    in_ch = getattr(suds_model, 'expected_in_ch', 3)
    suds_in = to_gray(cover_t) if in_ch == 1 else cover_t

    with torch.no_grad():
        recon, _, _ = suds_model(suds_in)
        recon = torch.clamp(recon, 0, 1)

    recon_vis = recon.repeat(1, 3, 1, 1) if recon.shape[1] == 1 else recon
    cover_np_u8 = (cover_t.squeeze().permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
    recon_np_u8 = (recon_vis.squeeze().permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
    return calculate_psnr(cover_np_u8, recon_np_u8)

def auto_select_suds(cover_list):
    """
    in_ch ∈ {3,1} × use_norm ∈ {True,False} 四种组合里自动选择基线更高的。
    返回 (best_suds, best_in_ch, best_desc, best_psnr)
    """
    first_img = imread(cover_list[0], pilmode='RGB')
    trials = []
    for in_ch in (c.sanitized_model_inchannles, 1 if c.sanitized_model_inchannles != 1 else 3):
        for use_norm in (c.use_cifar_norm, not c.use_cifar_norm):
            suds_model, desc = build_suds_with(in_ch, use_norm)
            try:
                base_psnr = evaluate_baseline_sanit_psnr(suds_model, first_img)
            except Exception as e:
                logger.warning(f'Baseline eval failed ({desc}): {e}')
                base_psnr = -1.0
            logger.info(f'baseline_sanit_psnr [{desc}]: {base_psnr:.2f} dB')
            trials.append((base_psnr, suds_model, in_ch, desc))

    trials.sort(key=lambda x: x[0], reverse=True)
    best_psnr, best_suds, best_in_ch, best_desc = trials[0]
    if best_psnr < 25:
        logger.warning('Baseline <25 dB. Check channel count, normalization, or retrain SUDS.')
    else:
        logger.info(f'Chosen SUDS: {best_desc} with baseline {best_psnr:.2f} dB')
    return best_suds, best_in_ch, best_desc, best_psnr

def ensure_decoder_input_channels(t, expected_ch: int):
    """将张量 t 的通道调整为 expected_ch（支持 1->3 重复或 3->3 原样）。"""
    if t.shape[1] == expected_ch:
        return t
    if t.shape[1] == 1 and expected_ch == 3:
        return t.repeat(1, 3, 1, 1)
    raise ValueError(f'Unsupported channel adapt: from {t.shape[1]} to {expected_ch}')

def warmup_decoder(decoder, suds, suds_in_ch, cover_t, secret_message, steps=200, lr=1e-3):
    """
    用当前 cover 的经 SUDS 输出对解码器做短暂自适应，提高可解码性，降低 BER。
    仅训练解码器参数，不改图像。
    """
    decoder.train()
    with torch.no_grad():
        suds_in0 = to_gray(cover_t) if suds_in_ch == 1 else cover_t
        sanit0, _, _ = suds(suds_in0)
        sanit0 = torch.clamp(sanit0, 0, 1)
        dec_in0 = ensure_decoder_input_channels(sanit0, c.decoder_in_channels)

    # 关键：保证 decoder 与输入在同一设备，然后再创建优化器
    decoder.to(dec_in0.device).float()
    opt = torch.optim.Adam(decoder.parameters(), lr=lr)

    for _ in range(steps):
        logits = decoder(dec_in0)
        Lm = criterion_secret(logits, secret_message)
        opt.zero_grad()
        Lm.backward()
        opt.step()
    decoder.eval()

def verify_ber_zero(decoder, dec_in_eval, secret_message, logger, noise_trials=3, noise_sigma=1e-5):
    """
    对 BER=0 进行严格一致性校验。
    返回 dict: { ber, ber_cpu, n_bits, ones_ratio, stable_ok, suspicious }
    """
    device_ = dec_in_eval.device
    decoder = decoder.eval().to(device_).float()

    tgt = secret_message.detach()
    if tgt.dtype.is_floating_point:
        tgt = (tgt > 0.5)
    else:
        tgt = (tgt != 0)
    tgt = tgt.to(device=device_, dtype=torch.int8)

    with torch.no_grad():
        logits = decoder(dec_in_eval)
        if logits.shape != tgt.shape:
            raise AssertionError(f'logits {tuple(logits.shape)} vs target {tuple(tgt.shape)}')
        if not torch.isfinite(logits).all():
            raise RuntimeError('logits contain non-finite values')
        pred_logits = (logits > 0).to(torch.int8)
        pred_sig = (torch.sigmoid(logits) > 0.5).to(torch.int8)
        if not torch.equal(pred_logits, pred_sig):
            raise AssertionError('predictions from logits>0 and sigmoid>0.5 differ')

        ber_gpu = (pred_logits != tgt).float().mean().item()
        ber_cpu = (pred_logits.cpu() != tgt.cpu()).float().mean().item()

        ones_ratio = tgt.float().mean().item()
        n_bits = int(tgt.numel())
        suspicious = []
        if ones_ratio < 0.05 or ones_ratio > 0.95:
            logger.warning(f'secret nearly constant: ones_ratio={ones_ratio:.4f}')
            suspicious.append('secret_almost_constant')

        stable_ok = True
        for _ in range(noise_trials):
            noise = torch.randn_like(dec_in_eval) * noise_sigma
            pred_n = (decoder(dec_in_eval + noise) > 0).to(torch.int8)
            if not torch.equal(pred_n, pred_logits):
                stable_ok = False
                logger.warning('decoded bits change under tiny noise; result may be brittle')
                suspicious.append('unstable_under_tiny_noise')
                break

    return {
        'ber': ber_gpu,
        'ber_cpu': ber_cpu,
        'n_bits': n_bits,
        'ones_ratio': ones_ratio,
        'stable_ok': stable_ok,
        'suspicious': suspicious
    }

# -------------------- 解码器（固定一次） --------------------
decoder = decodingNetwork(
    input_channel=c.decoder_in_channels,
    output_channels=c.decoder_out_channels,
    l1_stride=c.l1_stride,
    l2_stride=c.l2_stride,
    l3_stride=c.l3_stride
).to(device).eval()

# -------------------- 数据列表与 SUDS 自动选择 --------------------
cover_list = [p for p in sorted(glob.glob(os.path.join(c.cover_dataset_dir, '*')))
              if p.lower().endswith(('.png', '.jpg', '.jpeg'))]
if len(cover_list) == 0:
    raise RuntimeError('No images found.')

suds, suds_in_ch, suds_desc, suds_base_psnr = auto_select_suds(cover_list)

# -------------------- 统计容器 --------------------
stego_psnr_list = []
sanit_psnr_list = []
stego_ssim_list = []      # 新增：stego SSIM
sanit_ssim_list = []      # 新增：sanitized SSIM
secret_recovery_BER_list = []


# -------------------- 主循环 --------------------
for i, img_path in enumerate(cover_list):
    logger.info('*' * 40)
    cover_np = imread(img_path, pilmode='RGB')
    cover = cover_np.astype(np.float32) / 255.0
    cover = resize(cover, (c.cover_image_size, c.cover_image_size))
    cover_t = torch.from_numpy(cover).permute(2, 0, 1).unsqueeze(0).to(device).float()

    # 用“清洗后的 cover”形状确定 payload（并适配解码器输入通道）
    with torch.no_grad():
        suds_in0 = to_gray(cover_t) if suds_in_ch == 1 else cover_t
        sanit0, _, _ = suds(suds_in0)
        sanit0 = torch.clamp(sanit0, 0, 1)
        dec_in0 = ensure_decoder_input_channels(sanit0, c.decoder_in_channels).to(device).float()
        decoder.to(dec_in0.device).eval()
        out_shape = decoder(dec_in0).shape

    # 随机二值消息（BCEWithLogitsLoss 目标用 float 0/1）
    secret_message = torch.bernoulli(torch.empty(out_shape, device=device).uniform_(0, 1)).float()

    if i == 0:
        H, W = cover_t.shape[2], cover_t.shape[3]
        payload = secret_message.numel() / (H * W)
        logger.info(f'payload: {payload:.4f} bpp')

    # 先对解码器做一次预热（内部已确保设备一致）
    warmup_decoder(decoder, suds, suds_in_ch, cover_t, secret_message, steps=200, lr=1e-3)

    # 每次尝试重新从 cover 出发（若需要多随机重启）
    for attempt in range(c.max_opti_times):
        if c.reset_decoder_each_try:
            init_weights(decoder, random.randint(0, 10**8))
            decoder.to(device).eval()
            warmup_decoder(decoder, suds, suds_in_ch, cover_t, secret_message, steps=120, lr=1e-3)

        # 作为优化参数的对抗图像
        adv_image = nn.Parameter(cover_t.clone().contiguous())
        optimizer = LBFGS([adv_image], lr=c.lr, max_iter=c.max_iter)

        # 外层多次 LBFGS 调用（每轮都会投影到 eps-球）
        outer_loops = max(1, c.steps // c.max_iter)
        for outer in range(outer_loops):
            def closure():
                optimizer.zero_grad()
                # 经 SUDS 清洗
                suds_in = to_gray(adv_image) if suds_in_ch == 1 else adv_image
                sanitized_img, _, _ = suds(suds_in)
                sanitized_img = torch.clamp(sanitized_img, 0, 1)

                # 解码器前适配通道
                dec_in = ensure_decoder_input_channels(sanitized_img, c.decoder_in_channels)
                decoder.to(dec_in.device)
                logits = decoder(dec_in)

                # 三项损失
                Lm = criterion_secret(logits, secret_message)
                L_stego = criterion_stego(adv_image, cover_t)
                sanit_vis = sanitized_img if sanitized_img.shape[1] == 3 else sanitized_img.repeat(1, 3, 1, 1)
                L_sanit = criterion_sanit(sanit_vis, cover_t)

                loss = (c.secret_weight * Lm +
                        c.stego_weight * L_stego +
                        c.sanit_weight * L_sanit)
                loss.backward()

                if adv_image.grad is not None and not adv_image.grad.is_contiguous():
                    adv_image.grad = adv_image.grad.contiguous()
                return loss

            optimizer.step(closure)

            # 投影到 L_inf eps-球并裁剪到 [0,1]
            delta = torch.clamp(adv_image.data - cover_t, -c.eps, c.eps)
            adv_image.data.copy_(torch.clamp(cover_t + delta, 0, 1))

        # 评估本次尝试（包含 BER=0 严格校验）
        with torch.no_grad():
            suds_in_eval = to_gray(adv_image) if suds_in_ch == 1 else adv_image
            sanitized_img, _, _ = suds(suds_in_eval)
            sanitized_img = torch.clamp(sanitized_img, 0, 1)

            dec_in_eval = ensure_decoder_input_channels(sanitized_img, c.decoder_in_channels)
            decoder.to(dec_in_eval.device).eval()
            check = verify_ber_zero(decoder, dec_in_eval, secret_message, logger, noise_trials=3, noise_sigma=1e-5)
            BER = check['ber']

        cover_u8 = (cover_t.squeeze().permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
        stego_u8 = (adv_image.detach().squeeze().permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
        sanit_vis = sanitized_img if sanitized_img.shape[1] == 3 else sanitized_img.repeat(1, 3, 1, 1)
        sanit_u8 = (sanit_vis.squeeze().permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')

        stego_psnr = calculate_psnr(cover_u8, stego_u8)
        sanit_psnr = calculate_psnr(cover_u8, sanit_u8)
        stego_ssim = calculate_ssim(cover_u8, stego_u8)
        sanit_ssim = calculate_ssim(cover_u8, sanit_u8)

        logger.info(
            f'stego_psnr: {stego_psnr:.2f}, sanit_psnr: {sanit_psnr:.2f}, '
            f'stego_ssim: {stego_ssim:.4f}, sanit_ssim: {sanit_ssim:.4f}, '
            f'BER: {BER:.4f} | bits={check["n_bits"]}, '
            f'ones_ratio={check["ones_ratio"]:.3f}, stable={check["stable_ok"]}'
        )
        if check['suspicious']:
            logger.warning(f'BER check suspicious: {check["suspicious"]}')

        stego_psnr_list.append(stego_psnr)
        sanit_psnr_list.append(sanit_psnr)
        stego_ssim_list.append(stego_ssim)  # 新增
        sanit_ssim_list.append(sanit_ssim)  # 新增
        secret_recovery_BER_list.append(BER)

        # 早停：优先满足 BER，再考虑 PSNR 双阈值
        if (BER <= TARGET_BER) or (stego_psnr >= c.min_stego_psnr and sanit_psnr >= 25):
            break

        # 可选：保存图片
        if c.save_images:
            cover_dir = os.path.join(image_save_dirs, 'cover')
            stego_dir = os.path.join(image_save_dirs, 'stego')
            sanit_dir = os.path.join(image_save_dirs, 'sanit')
            mkdirs([cover_dir, stego_dir, sanit_dir])
            Image.fromarray(cover_u8).save(os.path.join(cover_dir, f'{i+1}.png'))
            Image.fromarray(stego_u8).save(os.path.join(stego_dir, f'{i+1}.png'))
            Image.fromarray(sanit_u8).save(os.path.join(sanit_dir, f'{i+1}.png'))

# ----# -------------------- 汇总 --------------------
# logger.info('========== summary ==========')
# logger.info(f'stego_psnr_mean: {np.mean(stego_psnr_list):.2f}')
# logger.info(f'sanit_psnr_mean: {np.mean(sanit_psnr_list):.2f}')
# logger.info(f'stego_ssim_mean: {np.mean(stego_ssim_list):.4f}')    # 新增
# logger.info(f'sanit_ssim_mean: {np.mean(sanit_ssim_list):.4f}')    # 新增
# logger.info(f'BER_mean: {np.mean(secret_recovery_BER_list):.4f}')
