import numpy as np
import torch
from imageio.v2 import imread
import random
import os
from PIL import Image
from skimage.transform import resize
import glob
import hashlib
from datetime import datetime

from utils import decodingNetwork, init_weights, calculate_psnr, calculate_ssim, logging, logger_info, mkdirs
import config as c


# =========================================================
# ✅ 加密/解密：最小实现（流密码式 XOR，不会像 DES 那样误码扩散）
# =========================================================
def _key_to_seed(secret_key: str) -> int:
    h = hashlib.sha256(secret_key.encode("utf-8")).digest()
    return int.from_bytes(h[:4], byteorder="big", signed=False)

def _gen_keystream_bits(shape, secret_key: str, device, nonce: int = 0) -> torch.Tensor:
    seed = (_key_to_seed(secret_key) ^ (nonce & 0xFFFFFFFF)) & 0xFFFFFFFF
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return (torch.rand(shape, generator=g, device=device) > 0.5).float()

def _xor_bits(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a != b).float()


# =========================================================
# 输出路径：my_results
# =========================================================
logger_name = 'LBFGS_random_decoder_encrypt5'
cover_dataset = os.path.basename(c.cover_dataset_dir)  # 数据集名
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

# =========================================================
# ✅ 只跑 5 张图 + 共享加密密钥
# 你也可以在 config.py 里加 enc_key="xxx"；这里兼容两种写法
# =========================================================
MAX_IMAGES = getattr(c, "max_images", 5)
ENC_KEY = getattr(c, "enc_key", "shared_key_for_review_exp")
logger.info(f"[EncryptExp] MAX_IMAGES={MAX_IMAGES}, ENC_KEY={'(from config)' if hasattr(c,'enc_key') else '(default)'}")


os.environ["CUDA_VISIBLE_DEVICES"] = c.gpu_id
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

criterion_stego = torch.nn.MSELoss()
criterion_secret = torch.nn.BCEWithLogitsLoss(reduction='sum')

# preparing decoder
decoder = decodingNetwork(
    input_channel=c.decoder_in_channels,
    output_channels=c.decoder_out_channels,
    l1_stride=c.l1_stride,
    l2_stride=c.l2_stride,
    l3_stride=c.l3_stride
).to(device)

from guobiao.zhu_4.denoise.MPRNet import MPRNet
from guobiao.zhu_4.model import downup

model_deno = MPRNet(in_c=c.sanitized_model_inchannles, out_c=c.sanitized_model_inchannles).to(device)
model_downup = downup(c.sanitized_model_inchannles).to(device)
model_deno.load_state_dict(torch.load(c.pre_trained_sanitized_model_path)['denoise'])
model_downup.load_state_dict(torch.load(c.pre_trained_sanitized_model_path)['downup'])

cover_image_path_list = [
    p for p in sorted(glob.glob(os.path.join(c.cover_dataset_dir, '*')))
    if p.lower().endswith(('.png', '.jpg', '.jpeg'))
]

# ✅ 只取前 5 张
cover_image_path_list = cover_image_path_list[:min(MAX_IMAGES, len(cover_image_path_list))]
logger.info(f"Total images found: {len(cover_image_path_list)} (running <= {MAX_IMAGES})")

stego_psnr_list = []; stego_ssim_list = []
santi_psnr_list = []; santi_ssim_list = []
secret_recovery_BER_list = []

for i in range(len(cover_image_path_list)):
    logger.info('*' * 60)
    logger.info('hiding ENCRYPTED message into the {}-th cover image'.format(i + 1))

    # loading cover image
    cover = imread(cover_image_path_list[i], pilmode='RGB') / 255.0
    cover = resize(cover, (c.cover_image_size, c.cover_image_size))
    cover = torch.FloatTensor(cover).permute(2, 1, 0).unsqueeze(0).to(device)

    # =========================================================
    # ✅ preparing secret message (ENCRYPTED)
    # 明文 P -> keystream -> 密文 C
    # 优化目标 secret_message = C
    # =========================================================
    out = decoder(cover)

    plain_message = (torch.rand(out.shape, device=out.device) > 0.5).float()
    keystream = _gen_keystream_bits(out.shape, ENC_KEY, out.device, nonce=i)
    secret_message = _xor_bits(plain_message, keystream)  # cipher bits C

    if i == 0 or i == len(cover_image_path_list) - 1:
        logger.info('the shape of cover image: {}'.format(cover.shape))
        logger.info('the shape of secret message (cipher): {}'.format(secret_message.shape))
        logger.info('payload: {:.4f} bpp for color image'.format(3 * secret_message.numel() / cover.numel()))

    # starting optimization
    for j in range(c.max_opti_times):
        logger.info('the {}-th optimization for the {}-th cover image'.format(j + 1, i + 1))

        # preparing decoder (保持你原逻辑：每次随机种子重置 decoder)
        random_seed_for_decodor = random.randint(0, 100000000)
        logger.info('random_seed_for_decodor(receiver): {:s}'.format(str(random_seed_for_decodor)))
        init_weights(decoder, random_seed_for_decodor)

        decoder = decoder.to(device)
        decoder.eval()

        adv_image = cover.clone().detach().contiguous()

        for k in range(c.steps // c.max_iter):
            adv_image.requires_grad = True
            optimizer = torch.optim.LBFGS([adv_image], lr=c.lr, max_iter=c.max_iter)

            def closure():
                img_downup_test = model_downup(adv_image)
                img_denoise = model_deno(img_downup_test)
                sanitized_img = torch.clamp(img_denoise[0], 0, 1)

                outputs = decoder(sanitized_img)
                loss = criterion_secret(outputs, secret_message) + 0.5 * criterion_stego(adv_image, cover)

                optimizer.zero_grad()
                loss.backward()
                return loss

            optimizer.step(closure)

            delta = torch.clamp(adv_image - cover, min=-c.eps, max=c.eps)
            adv_image = torch.clamp(cover + delta, min=0, max=1).detach().contiguous()

            # =========================================================
            # ✅ 计算“解密后的明文 BER”（你要看的最终效果）
            # Ĉ = decoder(sanitized)
            # P̂ = Ĉ XOR keystream
            # =========================================================
            #san_tmp = torch.clamp(model_deno(model_downup(adv_image))[0], 0, 1)
            #cipher_hat = (decoder(san_tmp) > 0).float()
            #plain_hat = _xor_bits(cipher_hat, keystream)
            #BER_plain = (plain_hat.view(-1) != plain_message.view(-1)).float().mean().item()

            #print('iters:', (k + 1) * c.max_iter, ' BER_plain(after decrypt):', BER_plain)
            #if BER_plain == 0:
                #break

        with torch.no_grad():
            adv_image = torch.round(torch.clamp(adv_image * 255, 0, 255)) / 255
            sanitized_img = torch.round(torch.clamp(model_deno(model_downup(adv_image))[0] * 255, 0, 255)) / 255

            cipher_hat = (decoder(sanitized_img) > 0).float()
            plain_hat = _xor_bits(cipher_hat, keystream)
            BER_plain = (plain_hat.view(-1) != plain_message.view(-1)).float().mean().item()

            stego_resi = (adv_image - cover).abs() * c.residual_magnification
            sanit_resi = (sanitized_img - cover).abs() * c.residual_magnification

        # calculating metrics
        cover_copy = cover.clone().squeeze().permute(2, 1, 0).detach().cpu().numpy() * 255
        stego = adv_image.clone().squeeze().permute(2, 1, 0).detach().cpu().numpy() * 255
        sanit = sanitized_img.clone().squeeze().permute(2, 1, 0).detach().cpu().numpy() * 255
        stego_resi_np = stego_resi.clone().squeeze().permute(2, 1, 0).detach().cpu().numpy() * 255
        sanit_resi_np = sanit_resi.clone().squeeze().permute(2, 1, 0).detach().cpu().numpy() * 255

        stego_psnr = calculate_psnr(cover_copy, stego)
        stego_ssim = calculate_ssim(cover_copy, stego)
        sanit_psnr = calculate_psnr(cover_copy, sanit)
        sanit_ssim = calculate_ssim(cover_copy, sanit)

        logger.info('stego_psnr: {:.2f}, stego_ssim: {:.4f}'.format(stego_psnr, stego_ssim))
        logger.info('sanit_psnr: {:.2f}, sanit_ssim: {:.4f}'.format(sanit_psnr, sanit_ssim))
        logger.info('BER_plain(after decrypt): {:.4f}'.format(BER_plain))

        if stego_psnr > c.min_stego_psnr:
            stego_psnr_list.append(stego_psnr)
            stego_ssim_list.append(stego_ssim)
            santi_psnr_list.append(sanit_psnr)
            santi_ssim_list.append(sanit_ssim)
            secret_recovery_BER_list.append(BER_plain)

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
                Image.fromarray(stego_resi_np.astype(np.uint8)).save(os.path.join(stego_resi_dir, img_name))
                Image.fromarray(sanit.astype(np.uint8)).save(os.path.join(sanit_dir, img_name))
                Image.fromarray(sanit_resi_np.astype(np.uint8)).save(os.path.join(sanit_resi_dir, img_name))

            break

# =========================
# 汇总输出（注意 list 可能为空）
# =========================
if len(stego_psnr_list) > 0:
    logger.info('stego_psnr_mean: {:.2f}, stego_ssim_mean: {:.4f}'.format(np.array(stego_psnr_list).mean(), np.array(stego_ssim_list).mean()))
    logger.info('sanit_psnr_mean: {:.2f}, sanit_ssim_mean: {:.4f}'.format(np.array(santi_psnr_list).mean(), np.array(santi_ssim_list).mean()))
    logger.info('BER_plain_mean(after decrypt): {:.4f}'.format(np.array(secret_recovery_BER_list).mean()))
else:
    logger.info('No image passed min_stego_psnr, lists are empty. Try lowering min_stego_psnr or eps.')
