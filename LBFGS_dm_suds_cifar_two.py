# python
import numpy as np
import torch
from imageio.v2 import imread
from torch import nn
import random
import os
from PIL import Image
from skimage.transform import resize
import glob

from utils import decodingNetwork, init_weights, calculate_psnr, calculate_ssim, logging, logger_info, mkdirs
import config as c

# ========= DM-SUDS: CIFAR10 扩散清洗网络 =========
from improved_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
)

class DMSUDSCIFAR(nn.Module):
    """
    使用 improved-diffusion 的 CIFAR10 扩散模型做清洗网络 S(x)。
    输入/输出: [B, 3, 32, 32]，像素范围 0~1
    """
    def __init__(
        self,
        ckpt_path="models/diffusion_models/cifar10_uncond_50M_500K.pt",
        device="cuda",
        t=500,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.timestep = t

        args = model_and_diffusion_defaults()
        args.update(
            image_size=32,
            num_channels=128,
            num_res_blocks=3,
            learn_sigma=True,
            dropout=0.3,
            diffusion_steps=4000,
            noise_schedule="cosine",
        )

        model, diffusion = create_model_and_diffusion(**args)
        state = torch.load(ckpt_path, map_location=self.device)
        model.load_state_dict(state)

        model.to(self.device).eval()
        for p in model.parameters():
            p.requires_grad = False

        if isinstance(diffusion, nn.Module):
            for p in diffusion.parameters():
                p.requires_grad = False

        self.model = model
        self.diffusion = diffusion

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        B = x.size(0)
        t = torch.full((B,), self.timestep, device=self.device, dtype=torch.long)
        noise = torch.zeros_like(x)
        x_t = self.diffusion.q_sample(x_start=x, t=t, noise=noise)
        out = self.diffusion.p_mean_variance(self.model, x_t, t, clip_denoised=True)
        x0_pred = out["pred_xstart"]
        return x0_pred.clamp(0.0, 1.0)

# =========================================================
# 输出路径
# =========================================================
from datetime import datetime

logger_name = 'LBFGS_random_decoder_DM_SUDS_two_receivers'
cover_dataset = os.path.basename(c.cover_dataset_dir)

output_root = os.path.join(os.path.dirname(__file__), 'my_results')
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
image_save_dirs = os.path.join(output_root, f"{logger_name}_{timestamp}", cover_dataset)
mkdirs(image_save_dirs)
logger_info(logger_name, log_path=os.path.join(image_save_dirs, 'result.log'))
print(f"✅ 实验结果将保存到: {image_save_dirs}")

logger = logging.getLogger(logger_name)
logger.info('cover dataset: {:s}'.format(cover_dataset))
logger.info('learning rate: {:.3f}'.format(c.lr))
logger.info('epsilon: {:.2f}'.format(c.eps))
logger.info('number of iterations: {}'.format(c.steps))
logger.info('the size of cover image: {}'.format(c.cover_image_size))

os.environ["CUDA_VISIBLE_DEVICES"] = c.gpu_id
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

criterion_stego = torch.nn.MSELoss()
criterion_secret = torch.nn.BCEWithLogitsLoss(reduction='sum')

# CIFAR10 模型是 32×32，做尺寸提醒
if c.cover_image_size != 32:
    logger.warning(f"[警告] 当前 c.cover_image_size = {c.cover_image_size}，而 CIFAR10 DM-SUDS 模型是 32x32，建议改成 32。")

# ===== 两个解码器（双接收方）=====
decoder1 = decodingNetwork(
    input_channel=c.decoder_in_channels,
    output_channels=c.decoder_out_channels,
    l1_stride=c.l1_stride, l2_stride=c.l2_stride, l3_stride=c.l3_stride
).to(device)

decoder2 = decodingNetwork(
    input_channel=c.decoder_in_channels,
    output_channels=c.decoder_out_channels,
    l1_stride=c.l1_stride, l2_stride=c.l2_stride, l3_stride=c.l3_stride
).to(device)

# === 使用 CIFAR10 DM-SUDS 作为清洗网络 ===
dm_suds_sanitizer = DMSUDSCIFAR(
    ckpt_path="models/diffusion_models/cifar10_uncond_50M_500K.pt",
    device=device,
    t=100  # 清洗强度，可调
)

cover_image_path_list = [
    p for p in sorted(glob.glob(os.path.join(c.cover_dataset_dir, '*')))
    if p.lower().endswith(('.png', '.jpg', '.jpeg'))
]

stego_psnr_list, stego_ssim_list = [], []
santi_psnr_list, santi_ssim_list = [], []
secret_recovery_BER1_list, secret_recovery_BER2_list = [], []

for i in range(len(cover_image_path_list)):
    logger.info('*' * 60)
    logger.info('hiding secret message into the {}-th cover image'.format(i + 1))

    # loading cover image
    cover = imread(cover_image_path_list[i], pilmode='RGB') / 255.0
    cover = resize(cover, (c.cover_image_size, c.cover_image_size))
    cover = torch.FloatTensor(cover).permute(2, 1, 0).unsqueeze(0).to(device)

    # 两路消息形状
    out1 = decoder1(cover)
    out2 = decoder2(cover)
    secret_message1 = torch.bernoulli(torch.empty(out1.shape).uniform_(0, 1)).to(out1.device)
    secret_message2 = torch.bernoulli(torch.empty(out2.shape).uniform_(0, 1)).to(out2.device)

    if i == 0 or i == len(cover_image_path_list) - 1:
        logger.info('the shape of cover image: {}'.format(cover.shape))
        logger.info('the shape of secret message1: {}'.format(secret_message1.shape))
        logger.info('the shape of secret message2: {}'.format(secret_message2.shape))
        logger.info('paypoad per receiver: {:.4f} bpp for color image'.format(
            3 * secret_message1.numel() / cover.numel())
        )

    # starting optimization
    for j in range(c.max_opti_times):
        logger.info('the {}-th optimization for the {}-th cover image'.format(j + 1, i + 1))

        # 随机初始化两个解码器
        seed1 = random.randint(0, 100000000)
        seed2 = random.randint(0, 100000000)
        logger.info('random_seed_for_decodor1(receiver): {:s}'.format(str(seed1)))
        logger.info('random_seed_for_decodor2(receiver): {:s}'.format(str(seed2)))
        init_weights(decoder1, seed1); decoder1 = decoder1.to(device).eval()
        init_weights(decoder2, seed2); decoder2 = decoder2.to(device).eval()

        adv_image = cover.clone().detach().contiguous()

        # 记录双路最优（以 max(BER1, BER2) 为目标）
        best_adv = adv_image.clone().detach()
        best_max_BER = 1.0

        for k in range(c.steps // c.max_iter):
            adv_image.requires_grad = True
            optimizer = torch.optim.LBFGS([adv_image], lr=c.lr, max_iter=c.max_iter)

            def closure():
                sanitized_img = dm_suds_sanitizer(adv_image)
                outputs1 = decoder1(sanitized_img)
                outputs2 = decoder2(sanitized_img)

                loss_secret1 = criterion_secret(outputs1, secret_message1)
                loss_secret2 = criterion_secret(outputs2, secret_message2)
                loss_stego = criterion_stego(adv_image, cover)

                loss = (
                    c.secret_weight * (loss_secret1 + loss_secret2) +
                    c.stego_weight * loss_stego
                )
                optimizer.zero_grad()
                loss.backward()
                return loss

            optimizer.step(closure)

            # 约束扰动
            delta = torch.clamp(adv_image - cover, min=-c.eps, max=c.eps)
            adv_image = torch.clamp(cover + delta, min=0, max=1).detach().contiguous()

            # 计算 BER1 / BER2
            with torch.no_grad():
                sanitized_for_ber = dm_suds_sanitizer(adv_image)
                decoded_bits1 = (decoder1(sanitized_for_ber) > 0).float()
                decoded_bits2 = (decoder2(sanitized_for_ber) > 0).float()
                BER1 = len(torch.nonzero(decoded_bits1.view(-1) != secret_message1.view(-1))) / secret_message1.numel()
                BER2 = len(torch.nonzero(decoded_bits2.view(-1) != secret_message2.view(-1))) / secret_message2.numel()
                max_BER = max(float(BER1), float(BER2))

            if max_BER <= best_max_BER:
                best_max_BER = max_BER
                best_adv = adv_image.clone().detach()

            print('iters:', (k + 1) * c.max_iter, ' BER1:', float(BER1), ' BER2:', float(BER2), ' best_max_BER:', float(best_max_BER))
            if best_max_BER == 0.0:
                break

        # 使用最优状态
        adv_image = best_adv

        with torch.no_grad():
            adv_image = torch.round(torch.clamp(adv_image * 255, 0, 255)) / 255
            sanitized_img = dm_suds_sanitizer(adv_image)
            sanitized_img = torch.round(torch.clamp(sanitized_img * 255, 0, 255)) / 255

            decoded_bits1 = (decoder1(sanitized_img) > 0).float()
            decoded_bits2 = (decoder2(sanitized_img) > 0).float()
            BER1 = len(torch.nonzero(decoded_bits1.view(-1) != secret_message1.view(-1))) / secret_message1.numel()
            BER2 = len(torch.nonzero(decoded_bits2.view(-1) != secret_message2.view(-1))) / secret_message2.numel()

            stego_resi = (adv_image - cover).abs() * c.residual_magnification
            sanit_resi = (sanitized_img - cover).abs() * c.residual_magnification

        # 指标
        cover_copy = cover.clone().squeeze().permute(2, 1, 0).detach().cpu().numpy() * 255
        stego = adv_image.clone().squeeze().permute(2, 1, 0).detach().cpu().numpy() * 255
        sanit = sanitized_img.clone().squeeze().permute(2, 1, 0).detach().cpu().numpy() * 255
        stego_resi = stego_resi.clone().squeeze().permute(2, 1, 0).detach().cpu().numpy() * 255
        sanit_resi = sanit_resi.clone().squeeze().permute(2, 1, 0).detach().cpu().numpy() * 255

        stego_psnr = calculate_psnr(cover_copy, stego)
        stego_ssim = calculate_ssim(cover_copy, stego)
        sanit_psnr = calculate_psnr(cover_copy, sanit)
        sanit_ssim = calculate_ssim(cover_copy, sanit)

        logger.info('stego_psnr: {:.2f}, stego_ssim: {:.4f}'.format(stego_psnr, stego_ssim))
        logger.info('sanit_psnr: {:.2f}, sanit_ssim: {:.4f}'.format(sanit_psnr, sanit_ssim))
        logger.info('BER1: {:.4f}'.format(BER1))
        logger.info('BER2: {:.4f}'.format(BER2))

        if stego_psnr > c.min_stego_psnr:
            stego_psnr_list.append(stego_psnr)
            stego_ssim_list.append(stego_ssim)
            santi_psnr_list.append(sanit_psnr)
            santi_ssim_list.append(sanit_ssim)
            secret_recovery_BER1_list.append(BER1)
            secret_recovery_BER2_list.append(BER2)

            if c.save_images:
                cover_dir = os.path.join(image_save_dirs, 'cover')
                stego_dir = os.path.join(image_save_dirs, 'stego')
                stego_resi_dir = os.path.join(image_save_dirs, 'stego_resi')
                sanit_dir = os.path.join(image_save_dirs, 'sanit')
                sanit_resi_dir = os.path.join(image_save_dirs, 'sanit_resi')
                mkdirs([cover_dir, stego_dir, stego_resi_dir, sanit_dir, sanit_resi_dir])

                img_name = f"{i + 1}.png"
                logger.info('saving images...')
                Image.fromarray(cover_copy.astype(np.uint8)).save(os.path.join(cover_dir, img_name))
                Image.fromarray(stego.astype(np.uint8)).save(os.path.join(stego_dir, img_name))
                Image.fromarray(stego_resi.astype(np.uint8)).save(os.path.join(stego_resi_dir, img_name))
                Image.fromarray(sanit.astype(np.uint8)).save(os.path.join(sanit_dir, img_name))
                Image.fromarray(sanit_resi.astype(np.uint8)).save(os.path.join(sanit_resi_dir, img_name))
            break  # 满足 PSNR 条件，换下一张图

# 汇总
logger.info('stego_psnr_mean: {:.2f}, stego_ssim_mean: {:.4f}'.format(
    np.array(stego_psnr_list).mean(), np.array(stego_ssim_list).mean()))
logger.info('santi_psnr_mean: {:.2f}, santi_ssim_mean: {:.4f}'.format(
    np.array(santi_psnr_list).mean(), np.array(santi_ssim_list).mean()))
logger.info('secret_recovery_BER1_mean: {:.4f}'.format(np.array(secret_recovery_BER1_list).mean()))
logger.info('secret_recovery_BER2_mean: {:.4f}'.format(np.array(secret_recovery_BER2_list).mean()))
