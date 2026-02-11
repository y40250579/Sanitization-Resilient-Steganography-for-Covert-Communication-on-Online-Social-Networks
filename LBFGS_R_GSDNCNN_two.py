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
from datetime import datetime

from utils import decodingNetwork, init_weights, calculate_psnr, calculate_ssim, logging, logger_info, mkdirs
import config as c
from learnable_filter_dncnn import BlendedLearnableCleaner   # ✅ 使用融合版清洗网络

# =========================================================
# ✅ 输出路径与日志配置
# =========================================================
logger_name = 'LBFGS_random_decoder'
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

# =========================================================
# ✅ 初始化两个 Decoder 与清洗网络（可学习滤波器 + DnCNN）
# =========================================================
decoder1 = decodingNetwork(
    input_channel=c.decoder_in_channels,
    output_channels=c.decoder_out_channels,
    l1_stride=c.l1_stride,
    l2_stride=c.l2_stride,
    l3_stride=c.l3_stride
).to(device)

decoder2 = decodingNetwork(
    input_channel=c.decoder_in_channels,
    output_channels=c.decoder_out_channels,
    l1_stride=c.l1_stride,
    l2_stride=c.l2_stride,
    l3_stride=c.l3_stride
).to(device)

sanitizer = BlendedLearnableCleaner(
    filter_ckpt_path='checkpoint/530400_G.pth',    # ✅ 你的联合训练模型
    dncnn_weight_path='checkpoint/DnCNN-S-50.pth', # ✅ 预训练 DnCNN
    alpha=0.15,                                    # ✅ 实测较优
    channels=1,
    num_dncnn_layers=17,
    device=device,
).to(device)
sanitizer.eval()

# =========================================================
# ✅ 加载数据集
# =========================================================
cover_image_path_list = [
    p for p in sorted(glob.glob(os.path.join(c.cover_dataset_dir, '*')))
    if p.lower().endswith(('.png', '.jpg', '.jpeg'))
]

stego_psnr_list, stego_ssim_list = [], []
santi_psnr_list, santi_ssim_list = [], []
secret_recovery_BER1_list, secret_recovery_BER2_list = [], []

# =========================================================
# ✅ 主循环：每张图像进行隐写优化实验（双接收器）
# =========================================================
for i, cover_path in enumerate(cover_image_path_list):
    logger.info('*' * 60)
    logger.info(f'hiding secret message into the {i + 1}-th cover image')

    # --------------------------
    # 读取 cover 图像（灰度模式）
    # --------------------------
    cover = imread(cover_path, pilmode='L') / 255.0
    cover = np.expand_dims(cover, axis=2)
    cover = resize(cover, (c.cover_image_size, c.cover_image_size))
    cover = torch.FloatTensor(cover).permute(2, 0, 1).unsqueeze(0).to(device)  # [1, 1, H, W]

    # --------------------------
    # 为两路接收器随机生成秘密信息
    # --------------------------
    out1 = decoder1(cover)
    out2 = decoder2(cover)
    secret_message1 = torch.bernoulli(torch.empty(out1.shape).uniform_(0, 1)).to(out1.device)
    secret_message2 = torch.bernoulli(torch.empty(out2.shape).uniform_(0, 1)).to(out2.device)

    if i == 0:
        logger.info('the shape of cover image: {}'.format(cover.shape))
        logger.info('the shape of secret message1: {}'.format(secret_message1.shape))
        logger.info('the shape of secret message2: {}'.format(secret_message2.shape))
        H, W = c.cover_image_size, c.cover_image_size
        payload = secret_message1.numel() / (H * W)
        logger.info(f'payload per receiver: {payload:.4f} bpp')
        logger.info(f'payload per receiver: {payload:.4f} bpp for color image')

    # =====================================================
    # 多随机种子尝试
    # =====================================================
    for j in range(c.max_opti_times):
        logger.info(f'the {j + 1}-th optimization for the {i + 1}-th cover image')

        # 两个接收器分别随机初始化
        random_seed_for_decoder1 = random.randint(0, 100000000)
        random_seed_for_decoder2 = random.randint(0, 100000000)
        logger.info(f'random_seed_for_decoder1(receiver): {random_seed_for_decoder1}')
        logger.info(f'random_seed_for_decoder2(receiver): {random_seed_for_decoder2}')
        init_weights(decoder1, random_seed_for_decoder1)
        init_weights(decoder2, random_seed_for_decoder2)
        decoder1.to(device).eval()
        decoder2.to(device).eval()

        adv_image = cover.clone().detach().contiguous()

        # =====================================================
        # LBFGS 优化
        # =====================================================
        for k in range(c.steps // c.max_iter):
            adv_image.requires_grad = True
            optimizer = torch.optim.LBFGS([adv_image], lr=c.lr, max_iter=c.max_iter)

            def closure():
                sanitized_img = sanitizer(adv_image)
                outputs1 = decoder1(sanitized_img)
                outputs2 = decoder2(sanitized_img)
                loss = criterion_secret(outputs1, secret_message1) + criterion_secret(outputs2, secret_message2) + 0.5 * criterion_stego(adv_image, cover)
                optimizer.zero_grad()
                loss.backward()
                return loss

            optimizer.step(closure)

            # 约束扰动
            delta = torch.clamp(adv_image - cover, min=-c.eps, max=c.eps)
            adv_image = torch.clamp(cover + delta, min=0, max=1).detach().contiguous()

            # =====================================================
            # 计算 BER 并实时输出清洗 PSNR
            # =====================================================
            with torch.no_grad():
                sanitized_tmp = sanitizer(adv_image)
                decoded_bits1 = (decoder1(sanitized_tmp) > 0).float().view(-1)
                decoded_bits2 = (decoder2(sanitized_tmp) > 0).float().view(-1)
                BER1 = len(torch.nonzero(decoded_bits1 != secret_message1.view(-1))) / secret_message1.numel()
                BER2 = len(torch.nonzero(decoded_bits2 != secret_message2.view(-1))) / secret_message2.numel()

                tmp_psnr = calculate_psnr(
                    cover.squeeze().cpu().numpy() * 255,
                    sanitized_tmp.squeeze().cpu().numpy() * 255
                )

            print(f"iters: {(k + 1) * c.max_iter}  BER1: {BER1:.4f}  BER2: {BER2:.4f}  Sanit_PSNR: {tmp_psnr:.2f}")

            if BER1 == 0 and BER2 == 0:
                break

        # =====================================================
        # 优化完成后评估指标
        # =====================================================
        with torch.no_grad():
            adv_image = torch.round(torch.clamp(adv_image * 255, 0, 255)) / 255
            sanitized_img = torch.round(torch.clamp(sanitizer(adv_image) * 255, 0, 255)) / 255

            decoded_bits1_final = (decoder1(sanitized_img) > 0).float().view(-1)
            decoded_bits2_final = (decoder2(sanitized_img) > 0).float().view(-1)
            BER1 = len(torch.nonzero(decoded_bits1_final != secret_message1.view(-1))) / secret_message1.numel()
            BER2 = len(torch.nonzero(decoded_bits2_final != secret_message2.view(-1))) / secret_message2.numel()

            stego_resi = (adv_image - cover).abs() * c.residual_magnification
            sanit_resi = (sanitized_img - cover).abs() * c.residual_magnification

        # =====================================================
        # 计算 PSNR / SSIM
        # =====================================================
        cover_np = cover.squeeze().cpu().numpy() * 255
        stego_np = adv_image.squeeze().cpu().numpy() * 255
        sanit_np = sanitized_img.squeeze().cpu().numpy() * 255

        stego_psnr = calculate_psnr(cover_np, stego_np)
        stego_ssim = calculate_ssim(cover_np, stego_np)
        sanit_psnr = calculate_psnr(cover_np, sanit_np)
        sanit_ssim = calculate_ssim(cover_np, sanit_np)

        logger.info(f'stego_psnr: {stego_psnr:.2f}, stego_ssim: {stego_ssim:.4f}')
        logger.info(f'sanit_psnr: {sanit_psnr:.2f}, sanit_ssim: {sanit_ssim:.4f}')
        logger.info(f'BER1: {BER1:.4f}')
        logger.info(f'BER2: {BER2:.4f}')

        if stego_psnr > c.min_stego_psnr:   # ✅ 建议 c.min_stego_psnr 设成 30
            stego_psnr_list.append(stego_psnr)
            stego_ssim_list.append(stego_ssim)
            santi_psnr_list.append(sanit_psnr)
            santi_ssim_list.append(sanit_ssim)
            secret_recovery_BER1_list.append(BER1)
            secret_recovery_BER2_list.append(BER2)

            # 保存图像
            if c.save_images:
                cover_dir = os.path.join(image_save_dirs, 'cover')
                stego_dir = os.path.join(image_save_dirs, 'stego')
                sanit_dir = os.path.join(image_save_dirs, 'sanit')
                mkdirs([cover_dir, stego_dir, sanit_dir])
                img_name = f"{i + 1}.png"
                Image.fromarray(cover_np.astype(np.uint8)).save(os.path.join(cover_dir, img_name))
                Image.fromarray(stego_np.astype(np.uint8)).save(os.path.join(stego_dir, img_name))
                Image.fromarray(sanit_np.astype(np.uint8)).save(os.path.join(sanit_dir, img_name))
            break

# =========================================================
# ✅ 实验结果汇总
# =========================================================
logger.info(f'stego_psnr_mean: {np.mean(stego_psnr_list):.2f}, stego_ssim_mean: {np.mean(stego_ssim_list):.4f}')
logger.info(f'sanit_psnr_mean: {np.mean(santi_psnr_list):.2f}, sanit_ssim_mean: {np.mean(santi_ssim_list):.4f}')
logger.info(f'secret_recovery_BER1_mean: {np.mean(secret_recovery_BER1_list):.4f}')
logger.info(f'secret_recovery_BER2_mean: {np.mean(secret_recovery_BER2_list):.4f}')

print("\n========== 实验结果汇总 ==========")
print(f"平均 Stego_PSNR: {np.mean(stego_psnr_list):.2f} dB")
print(f"平均 Sanit_PSNR: {np.mean(santi_psnr_list):.2f} dB")
print(f"平均 BER1: {np.mean(secret_recovery_BER1_list):.4f}")
print(f"平均 BER2: {np.mean(secret_recovery_BER2_list):.4f}")
print("🏁 实验全部完成 ✅ 日志保存在:", os.path.join(image_save_dirs, 'result.log'))
