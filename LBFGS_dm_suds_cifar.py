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

    - 输入/输出: [B, 3, 32, 32]，像素范围 0~1
    - 内部流程: x -> 加噪 x_t -> 一步去噪 -> 预测 x0 作为清洗结果
    - 作为“清洗网络”替换 S-Net / SUDS，可以对 adv_image 求梯度，做对抗优化
    """
    def __init__(
        self,
        ckpt_path="models/diffusion_models/cifar10_uncond_50M_500K.pt",
        device="cuda",
        t=500,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.timestep = t  # 扩散时间步，控制清洗强度，500 比较强，100 更温和

        # 与 improved-diffusion CIFAR10 设置保持一致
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

        # 创建模型 & diffusion 对象
        model, diffusion = create_model_and_diffusion(**args)

        # 加载预训练权重
        state = torch.load(ckpt_path, map_location=self.device)
        # 这个 ckpt 是官方的 cifar10_uncond_50M_500K.pt，直接 load 就行
        model.load_state_dict(state)

        model.to(self.device)
        model.eval()

        # 冻结模型参数（不更新权重），但保留计算图，让梯度能回到输入 x
        for p in model.parameters():
            p.requires_grad = False

        # diffusion 一般没有可训练参数，这里只是保持一致性
        if isinstance(diffusion, nn.Module):
            for p in diffusion.parameters():
                p.requires_grad = False

        self.model = model
        self.diffusion = diffusion

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 3, 32, 32], 像素范围 0~1，要求是可导的 Tensor（adv_image）
        返回: 清洗后的图像 S(x)，同尺寸，同范围
        """
        # 保证在同一设备
        x = x.to(self.device)

        B = x.size(0)
        t = torch.full(
            (B,), self.timestep,
            device=self.device,
            dtype=torch.long,
        )

        # 噪声项：
        # 为了让对抗优化更稳定，这里改为确定性的 0 噪声
        # 如果想要有随机性，可以改回 torch.randn_like(x)
        noise = torch.zeros_like(x)

        # 前向加噪 q(x_t | x_0)
        x_t = self.diffusion.q_sample(x_start=x, t=t, noise=noise)

        # 一步反向去噪，预测 x0
        # 注意：不要加 no_grad，这样梯度才能从输出回传到 x
        out = self.diffusion.p_mean_variance(
            self.model,
            x_t,
            t,
            clip_denoised=True,
        )
        x0_pred = out["pred_xstart"]  # 预测的“干净图像”

        # 限制到 [0,1] 范围，保持和输入一致
        return x0_pred.clamp(0.0, 1.0)


# =========================================================
# 自定义输出路径：将实验结果保存在 my_results 文件夹中
# =========================================================
from datetime import datetime

logger_name = 'LBFGS_random_decoder_DM_SUDS'
cover_dataset = os.path.basename(c.cover_dataset_dir)   # 提取数据集名

# 新输出根目录：my_results
output_root = os.path.join(os.path.dirname(__file__), 'my_results')

# 可选：加上时间戳，防止结果覆盖
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
image_save_dirs = os.path.join(output_root, f"{logger_name}_{timestamp}", cover_dataset)

# 自动创建目录
mkdirs(image_save_dirs)

# 日志保存路径
logger_info(logger_name, log_path=os.path.join(image_save_dirs, 'result.log'))

print(f"✅ 实验结果将保存到: {image_save_dirs}")
# =========================================================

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

# 断言一下尺寸，防止忘记把 cover_image_size 改成 32
if c.cover_image_size != 32:
    logger.warning(
        f"[警告] 当前 c.cover_image_size = {c.cover_image_size}，"
        f"而 CIFAR10 DM-SUDS 模型是 32x32，建议改成 32。"
    )

# 准备 decoder
decoder = decodingNetwork(
    input_channel=c.decoder_in_channels,
    output_channels=c.decoder_out_channels,
    l1_stride=c.l1_stride,
    l2_stride=c.l2_stride,
    l3_stride=c.l3_stride
).to(device)

# === 使用 CIFAR10 DM-SUDS 作为清洗网络 ===
dm_suds_sanitizer = DMSUDSCIFAR(
    ckpt_path="models/diffusion_models/cifar10_uncond_50M_500K.pt",
    device=device,
    t=100  # 噪声强度，可以后慢慢调
)

cover_image_path_list = [
    p for p in sorted(glob.glob(os.path.join(c.cover_dataset_dir, '*')))
    if p.lower().endswith(('.png', '.jpg', '.jpeg'))
]

stego_psnr_list = []
stego_ssim_list = []
santi_psnr_list = []
santi_ssim_list = []
secret_recovery_BER_list = []

for i in range(len(cover_image_path_list)):
    logger.info('*' * 60)
    logger.info('hiding secret message into the {}-th cover image'.format(i + 1))

    # loading cover image
    cover = imread(cover_image_path_list[i], pilmode='RGB') / 255.0
    cover = resize(cover, (c.cover_image_size, c.cover_image_size))
    cover = torch.FloatTensor(cover).permute(2, 1, 0).unsqueeze(0).to(device)

    # preparing secret message
    out = decoder(cover)
    secret_message = torch.bernoulli(torch.empty(out.shape).uniform_(0, 1)).to(out.device)

    if i == 0 or i == len(cover_image_path_list) - 1:
        logger.info('the shape of cover image: {}'.format(cover.shape))
        logger.info('the shape of secret message: {}'.format(secret_message.shape))
        logger.info('paypoad: {:.4f} bpp for color image'.format(
            3 * secret_message.numel() / cover.numel())
        )

    # starting optimization
    for j in range(c.max_opti_times):
        logger.info('the {}-th optimization for the {}-th cover image'.format(j + 1, i + 1))

        # preparing decoder（随机初始化）
        random_seed_for_decodor = random.randint(0, 100000000)
        logger.info('random_seed_for_decodor(receiver): {:s}'.format(str(random_seed_for_decodor)))
        init_weights(decoder, random_seed_for_decodor)
        decoder = decoder.to(device)
        decoder.eval()

        # 初始对抗图像从 cover 开始
        adv_image = cover.clone().detach().contiguous()

        # ==== best_BER 机制：记录最优状态 ====
        best_adv = adv_image.clone().detach()
        best_BER = 1.0  # 最开始认为 BER 很差（100% 错）

        for k in range(c.steps // c.max_iter):
            adv_image.requires_grad = True
            optimizer = torch.optim.LBFGS([adv_image], lr=c.lr, max_iter=c.max_iter)

            def closure():
                # 使用 DM-SUDS 清洗网络 S(x)
                sanitized_img = dm_suds_sanitizer(adv_image)
                outputs = decoder(sanitized_img)

                # 使用 config.py 里的权重，更好控制 BER / PSNR 的 trade-off
                loss_secret = criterion_secret(outputs, secret_message)
                loss_stego = criterion_stego(adv_image, cover)

                loss = (
                    c.secret_weight * loss_secret +
                    c.stego_weight * loss_stego
                )

                optimizer.zero_grad()
                loss.backward()
                return loss

            # 一步 LBFGS 更新
            optimizer.step(closure)

            # 约束扰动幅度，控制 PSNR 下限
            delta = torch.clamp(adv_image - cover, min=-c.eps, max=c.eps)
            adv_image = torch.clamp(cover + delta, min=0, max=1).detach().contiguous()

            # 重新用 DM-SUDS 清洗，再算 BER
            with torch.no_grad():
                sanitized_for_ber = dm_suds_sanitizer(adv_image)
                decoded_bits = (decoder(sanitized_for_ber) > 0).float()
                BER = len(
                    torch.nonzero(
                        decoded_bits.view(-1) != secret_message.view(-1)
                    )
                ) / secret_message.numel()

            # 记录最优 BER
            if BER <= best_BER:
                best_BER = BER
                best_adv = adv_image.clone().detach()

            print(
                'iters:', (k + 1) * c.max_iter,
                ' BER:', float(BER),
                ' best_BER:', float(best_BER)
            )

            # 如果已经非常小，可以提前退出
            if best_BER == 0.0:
                break

        # 用最优状态作为最终对抗样本
        adv_image = best_adv
        BER = best_BER

        with torch.no_grad():
            # 量化到 0~255 再归一化，和原代码保持一致
            adv_image = torch.round(torch.clamp(adv_image * 255, 0, 255)) / 255
            sanitized_img = dm_suds_sanitizer(adv_image)
            sanitized_img = torch.round(torch.clamp(sanitized_img * 255, 0, 255)) / 255

            BER = len(
                torch.nonzero(
                    (decoder(sanitized_img) > 0).float().view(-1) != secret_message.view(-1)
                )
            ) / secret_message.numel()

            stego_resi = (adv_image - cover).abs() * c.residual_magnification
            sanit_resi = (sanitized_img - cover).abs() * c.residual_magnification

        # calculating and recording metrics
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
        logger.info('BER: {:.4f}'.format(BER))

        if stego_psnr > c.min_stego_psnr:
            stego_psnr_list.append(stego_psnr)
            stego_ssim_list.append(stego_ssim)
            santi_psnr_list.append(sanit_psnr)
            santi_ssim_list.append(sanit_ssim)
            secret_recovery_BER_list.append(BER)
            if c.save_images:
                # 定义保存目录
                cover_dir = os.path.join(image_save_dirs, 'cover')
                stego_dir = os.path.join(image_save_dirs, 'stego')
                stego_resi_dir = os.path.join(image_save_dirs, 'stego_resi')
                sanit_dir = os.path.join(image_save_dirs, 'sanit')
                sanit_resi_dir = os.path.join(image_save_dirs, 'sanit_resi')
                mkdirs([cover_dir, stego_dir, stego_resi_dir, sanit_dir, sanit_resi_dir])

                # 定义文件名（例如 1.png、2.png）
                img_name = f"{i + 1}.png"
                logger.info('saving images...')

                # 保存图像
                Image.fromarray(cover_copy.astype(np.uint8)).save(os.path.join(cover_dir, img_name))
                Image.fromarray(stego.astype(np.uint8)).save(os.path.join(stego_dir, img_name))
                Image.fromarray(stego_resi.astype(np.uint8)).save(os.path.join(stego_resi_dir, img_name))
                Image.fromarray(sanit.astype(np.uint8)).save(os.path.join(sanit_dir, img_name))
                Image.fromarray(sanit_resi.astype(np.uint8)).save(os.path.join(sanit_resi_dir, img_name))
            break  # 满足 PSNR & BER 条件，换下一张图

logger.info('stego_psnr_mean: {:.2f}, stego_ssim_mean: {:.4f}'.format(
    np.array(stego_psnr_list).mean(), np.array(stego_ssim_list).mean()))
logger.info('sanit_psnr_mean: {:.2f}, sanit_ssim_mean: {:.4f}'.format(
    np.array(santi_psnr_list).mean(), np.array(santi_ssim_list).mean()))
logger.info('secret_recovery_BER: {:.4f}'.format(np.array(secret_recovery_BER_list).mean()))
