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

logger_name = 'LBFGS_R_SUDS_two_receivers'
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
    return (0.299 * t[:, 0] + 0.587 * t[:, 1] + 0.114 * t[:, 2]).unsqueeze(1)

class NormWrapper(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        m = torch.tensor(mean, dtype=torch.float32)
        s = torch.tensor(std, dtype=torch.float32)
        if m.ndim == 0: m = m.view(1)
        if s.ndim == 0: s = s.view(1)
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
    def __init__(self, ae):
        super().__init__()
        self.ae = ae
    def forward(self, x):
        y = self.ae(x)
        return y, None, None

def build_suds_with(in_ch: int, use_norm: bool):
    model_ae = ImprovedSUDS_AE(in_channels=in_ch, base=96).to(device)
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
    if t.shape[1] == expected_ch:
        return t
    if t.shape[1] == 1 and expected_ch == 3:
        return t.repeat(1, 3, 1, 1)
    raise ValueError(f'Unsupported channel adapt: from {t.shape[1]} to {expected_ch}')

def warmup_decoder(decoder, suds, suds_in_ch, cover_t, secret_message, steps=200, lr=1e-3):
    decoder.train()
    with torch.no_grad():
        suds_in0 = to_gray(cover_t) if suds_in_ch == 1 else cover_t
        sanit0, _, _ = suds(suds_in0)
        sanit0 = torch.clamp(sanit0, 0, 1)
        dec_in0 = ensure_decoder_input_channels(sanit0, c.decoder_in_channels)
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

# -------------------- 两个解码器（双接收方） --------------------
decoder1 = decodingNetwork(
    input_channel=c.decoder_in_channels,
    output_channels=c.decoder_out_channels,
    l1_stride=c.l1_stride, l2_stride=c.l2_stride, l3_stride=c.l3_stride
).to(device).eval()

decoder2 = decodingNetwork(
    input_channel=c.decoder_in_channels,
    output_channels=c.decoder_out_channels,
    l1_stride=c.l1_stride, l2_stride=c.l2_stride, l3_stride=c.l3_stride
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
stego_ssim_list = []
sanit_ssim_list = []
secret_recovery_BER1_list = []
secret_recovery_BER2_list = []

# -------------------- 主循环 --------------------
for i, img_path in enumerate(cover_list):
    logger.info('*' * 40)
    cover_np = imread(img_path, pilmode='RGB')
    cover = cover_np.astype(np.float32) / 255.0
    cover = resize(cover, (c.cover_image_size, c.cover_image_size))
    cover_t = torch.from_numpy(cover).permute(2, 0, 1).unsqueeze(0).to(device).float()

    # 经 SUDS 的输入与解码器输入适配，用于决定消息形状
    with torch.no_grad():
        suds_in0 = to_gray(cover_t) if suds_in_ch == 1 else cover_t
        sanit0, _, _ = suds(suds_in0)
        sanit0 = torch.clamp(sanit0, 0, 1)
        dec_in0 = ensure_decoder_input_channels(sanit0, c.decoder_in_channels).to(device).float()
        decoder1.to(dec_in0.device).eval()
        decoder2.to(dec_in0.device).eval()
        out_shape = decoder1(dec_in0).shape  # 两个解码器输出形状相同

    # 两路随机消息
    secret_message1 = torch.bernoulli(torch.empty(out_shape, device=device).uniform_(0, 1)).float()
    secret_message2 = torch.bernoulli(torch.empty(out_shape, device=device).uniform_(0, 1)).float()

    if i == 0:
        H, W = cover_t.shape[2], cover_t.shape[3]
        payload = secret_message1.numel() / (H * W)
        logger.info(f'payload per receiver: {payload:.4f} bpp')

    # 预热两个解码器
    warmup_decoder(decoder1, suds, suds_in_ch, cover_t, secret_message1, steps=200, lr=1e-3)
    warmup_decoder(decoder2, suds, suds_in_ch, cover_t, secret_message2, steps=200, lr=1e-3)

    # 多次尝试
    for attempt in range(c.max_opti_times):
        if c.reset_decoder_each_try:
            init_weights(decoder1, random.randint(0, 10**8))
            init_weights(decoder2, random.randint(0, 10**8))
            decoder1.to(device).eval()
            decoder2.to(device).eval()
            warmup_decoder(decoder1, suds, suds_in_ch, cover_t, secret_message1, steps=120, lr=1e-3)
            warmup_decoder(decoder2, suds, suds_in_ch, cover_t, secret_message2, steps=120, lr=1e-3)

        adv_image = nn.Parameter(cover_t.clone().contiguous())
        optimizer = LBFGS([adv_image], lr=c.lr, max_iter=c.max_iter)

        outer_loops = max(1, c.steps // c.max_iter)
        for outer in range(outer_loops):
            def closure():
                optimizer.zero_grad()
                suds_in = to_gray(adv_image) if suds_in_ch == 1 else adv_image
                sanitized_img, _, _ = suds(suds_in)
                sanitized_img = torch.clamp(sanitized_img, 0, 1)

                dec_in = ensure_decoder_input_channels(sanitized_img, c.decoder_in_channels)
                decoder1.to(dec_in.device); decoder2.to(dec_in.device)
                logits1 = decoder1(dec_in)
                logits2 = decoder2(dec_in)

                Lm1 = criterion_secret(logits1, secret_message1)
                Lm2 = criterion_secret(logits2, secret_message2)
                L_stego = criterion_stego(adv_image, cover_t)
                sanit_vis = sanitized_img if sanitized_img.shape[1] == 3 else sanitized_img.repeat(1, 3, 1, 1)
                L_sanit = criterion_sanit(sanit_vis, cover_t)

                loss = (c.secret_weight * (Lm1 + Lm2) +
                        c.stego_weight * L_stego +
                        c.sanit_weight * L_sanit)
                loss.backward()
                if adv_image.grad is not None and not adv_image.grad.is_contiguous():
                    adv_image.grad = adv_image.grad.contiguous()
                return loss

            optimizer.step(closure)
            delta = torch.clamp(adv_image.data - cover_t, -c.eps, c.eps)
            adv_image.data.copy_(torch.clamp(cover_t + delta, 0, 1))

        # 评估
        with torch.no_grad():
            suds_in_eval = to_gray(adv_image) if suds_in_ch == 1 else adv_image
            sanitized_img, _, _ = suds(suds_in_eval)
            sanitized_img = torch.clamp(sanitized_img, 0, 1)

            dec_in_eval = ensure_decoder_input_channels(sanitized_img, c.decoder_in_channels)
            decoder1.to(dec_in_eval.device).eval()
            decoder2.to(dec_in_eval.device).eval()
            check1 = verify_ber_zero(decoder1, dec_in_eval, secret_message1, logger, noise_trials=3, noise_sigma=1e-5)
            check2 = verify_ber_zero(decoder2, dec_in_eval, secret_message2, logger, noise_trials=3, noise_sigma=1e-5)
            BER1 = check1['ber']; BER2 = check2['ber']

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
            f'BER1: {BER1:.4f} | bits1={check1["n_bits"]}, ones1={check1["ones_ratio"]:.3f}, stable1={check1["stable_ok"]}; '
            f'BER2: {BER2:.4f} | bits2={check2["n_bits"]}, ones2={check2["ones_ratio"]:.3f}, stable2={check2["stable_ok"]}'
        )
        if check1['suspicious']:
            logger.warning(f'BER1 suspicious: {check1["suspicious"]}')
        if check2['suspicious']:
            logger.warning(f'BER2 suspicious: {check2["suspicious"]}')

        stego_psnr_list.append(stego_psnr)
        sanit_psnr_list.append(sanit_psnr)
        stego_ssim_list.append(stego_ssim)
        sanit_ssim_list.append(sanit_ssim)
        secret_recovery_BER1_list.append(BER1)
        secret_recovery_BER2_list.append(BER2)

        # 早停：两路 BER 任一路达阈值，或 PSNR 达标
        if (BER1 <= TARGET_BER and BER2 <= TARGET_BER) or (stego_psnr >= c.min_stego_psnr and sanit_psnr >= 25):
            break

        if c.save_images:
            cover_dir = os.path.join(image_save_dirs, 'cover')
            stego_dir = os.path.join(image_save_dirs, 'stego')
            sanit_dir = os.path.join(image_save_dirs, 'sanit')
            mkdirs([cover_dir, stego_dir, sanit_dir])
            Image.fromarray(cover_u8).save(os.path.join(cover_dir, f'{i+1}.png'))
            Image.fromarray(stego_u8).save(os.path.join(stego_dir, f'{i+1}.png'))
            Image.fromarray(sanit_u8).save(os.path.join(sanit_dir, f'{i+1}.png'))

# -------------------- 汇总 --------------------
logger.info(f'stego_psnr_mean: {np.mean(stego_psnr_list):.2f}')
logger.info(f'sanit_psnr_mean: {np.mean(sanit_psnr_list):.2f}')
logger.info(f'stego_ssim_mean: {np.mean(stego_ssim_list):.4f}')
logger.info(f'sanit_ssim_mean: {np.mean(sanit_ssim_list):.4f}')
logger.info(f'secret_recovery_BER1_mean: {np.mean(secret_recovery_BER1_list):.4f}')
logger.info(f'secret_recovery_BER2_mean: {np.mean(secret_recovery_BER2_list):.4f}')
print('平均 Stego\_PSNR:', f'{np.mean(stego_psnr_list):.2f} dB')
print('平均 Sanit\_PSNR:', f'{np.mean(sanit_psnr_list):.2f} dB')
print('平均 BER1:', f'{np.mean(secret_recovery_BER1_list):.4f}')
print('平均 BER2:', f'{np.mean(secret_recovery_BER2_list):.4f}')
