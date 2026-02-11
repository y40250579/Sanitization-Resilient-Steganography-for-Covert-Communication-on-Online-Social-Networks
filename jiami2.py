import numpy as np
import torch
from imageio.v2 import imread
import os
from PIL import Image
from skimage.transform import resize
import glob
import hashlib
from datetime import datetime

# ✅ DES
from Crypto.Cipher import DES

from utils import decodingNetwork, init_weights, calculate_psnr, calculate_ssim, logging, logger_info, mkdirs
import config as c


# =========================================================
# ✅ DES 工具：bits <-> bytes + key + encrypt/decrypt
# 你的 payload: 1*1*32*32 = 1024 bits = 128 bytes，刚好是 8 的倍数（DES block=8）
# 所以 DES-ECB 不需要 padding（最省事、最小改动）
# =========================================================
def _bits_to_bytes(bits01: torch.Tensor) -> bytes:
    arr = bits01.detach().cpu().numpy().astype(np.uint8).reshape(-1)
    return np.packbits(arr).tobytes()

def _bytes_to_bits(b: bytes, num_bits: int, device) -> torch.Tensor:
    arr = np.frombuffer(b, dtype=np.uint8)
    bits = np.unpackbits(arr)[:num_bits].astype(np.float32)
    return torch.from_numpy(bits).to(device)

def _des_key_from_string(key_str: str) -> bytes:
    # DES key: 8 bytes
    return hashlib.sha256(key_str.encode("utf-8")).digest()[:8]

def des_ecb_encrypt(plain_bytes: bytes, key8: bytes) -> bytes:
    cipher = DES.new(key8, DES.MODE_ECB)
    return cipher.encrypt(plain_bytes)

def des_ecb_decrypt(cipher_bytes: bytes, key8: bytes) -> bytes:
    cipher = DES.new(key8, DES.MODE_ECB)
    return cipher.decrypt(cipher_bytes)


# =========================================================
# 输出路径：my_results
# =========================================================
logger_name = 'LBFGS_fixedDecoder_DES_encrypt5'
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
# ✅ 只跑 5 张图 + 共享 DES 密钥（写在 config.enc_key 更规范）
# =========================================================
MAX_IMAGES = getattr(c, "max_images", 5)
ENC_KEY_STR = getattr(c, "enc_key", "shared_key_for_review_exp")
des_key8 = _des_key_from_string(ENC_KEY_STR)
logger.info(f"[EncryptExp] MAX_IMAGES={MAX_IMAGES}, ENC_KEY={'(from config)' if hasattr(c,'enc_key') else '(default)'}")
logger.info("[EncryptExp] Encryption = DES-ECB, shared fixed decoder")

os.environ["CUDA_VISIBLE_DEVICES"] = c.gpu_id
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

criterion_stego = torch.nn.MSELoss()
criterion_secret = torch.nn.BCEWithLogitsLoss(reduction='sum')

# =========================================================
# ✅ 固定解码器（所有人共享同一个 decoder）
# 关键：只初始化一次，然后整个脚本都不再重置 decoder 权重
# =========================================================
decoder = decodingNetwork(
    input_channel=c.decoder_in_channels,
    output_channels=c.decoder_out_channels,
    l1_stride=c.l1_stride,
    l2_stride=c.l2_stride,
    l3_stride=c.l3_stride
).to(device)

FIXED_DECODER_SEED = getattr(c, "fixed_decoder_seed", 123456)
init_weights(decoder, FIXED_DECODER_SEED)
decoder = decoder.to(device)
decoder.eval()
logger.info(f"[FixedDecoder] seed={FIXED_DECODER_SEED}")

from guobiao.zhu_4.denoise.MPRNet import MPRNet
from guobiao.zhu_4.model import downup

model_deno = MPRNet(in_c=c.sanitized_model_inchannles, out_c=c.sanitized_model_inchannles).to(device)
model_downup = downup(c.sanitized_model_inchannles).to(device)
model_deno.load_state_dict(torch.load(c.pre_trained_sanitized_model_path)['denoise'])
model_downup.load_state_dict(torch.load(c.pre_trained_sanitized_model_path)['downup'])
model_deno.eval()
model_downup.eval()

cover_image_path_list = [
    p for p in sorted(glob.glob(os.path.join(c.cover_dataset_dir, '*')))
    if p.lower().endswith(('.png', '.jpg', '.jpeg'))
]

# ✅ 只取前 5 张
cover_image_path_list = cover_image_path_list[:min(MAX_IMAGES, len(cover_image_path_list))]
logger.info(f"Total images found: {len(cover_image_path_list)} (running <= {MAX_IMAGES})")

stego_psnr_list = []; stego_ssim_list = []
santi_psnr_list = []; santi_ssim_list = []
ber_plain_list = []

for i in range(len(cover_image_path_list)):
    logger.info('*' * 60)
    logger.info('hiding DES-ENCRYPTED message into the {}-th cover image'.format(i + 1))

    # loading cover image
    cover = imread(cover_image_path_list[i], pilmode='RGB') / 255.0
    cover = resize(cover, (c.cover_image_size, c.cover_image_size))
    cover = torch.FloatTensor(cover).permute(2, 1, 0).unsqueeze(0).to(device)

    # =========================================================
    # ✅ 明文 P -> DES 加密 -> 密文 C（bits）
    # 优化目标：让 decoder 在 sanitized_img 上输出密文 bits C
    # =========================================================
    out = decoder(cover)  # shape: [1,1,32,32] (通常)
    plain_message = (torch.rand(out.shape, device=out.device) > 0.5).float()

    # bits -> bytes（1024 bits -> 128 bytes）
    plain_bytes = _bits_to_bytes(plain_message)

    # DES encrypt
    cipher_bytes = des_ecb_encrypt(plain_bytes, des_key8)

    # bytes -> bits（作为 secret_message）
    cipher_bits = _bytes_to_bits(cipher_bytes, num_bits=plain_message.numel(), device=out.device)
    secret_message = cipher_bits.view_as(plain_message)

    if i == 0 or i == len(cover_image_path_list) - 1:
        logger.info('the shape of cover image: {}'.format(cover.shape))
        logger.info('the shape of secret message (cipher bits): {}'.format(secret_message.shape))
        logger.info('payload: {:.4f} bpp for color image'.format(3 * secret_message.numel() / cover.numel()))

    # starting optimization
    # ✅ 这里保留 max_opti_times（如果你想更快可把 config.max_opti_times=1）
    for j in range(c.max_opti_times):
        logger.info('the {}-th optimization for the {}-th cover image'.format(j + 1, i + 1))

        # ✅ 固定 decoder：不再随机重置权重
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

                # loss 仍然对密文 bits
                loss = criterion_secret(outputs, secret_message) + 0.5 * criterion_stego(adv_image, cover)

                optimizer.zero_grad()
                loss.backward()
                return loss

            optimizer.step(closure)

            delta = torch.clamp(adv_image - cover, min=-c.eps, max=c.eps)
            adv_image = torch.clamp(cover + delta, min=0, max=1).detach().contiguous()

        # =========================================================
        # ✅ 最终只评估一次：解码密文 Ĉ -> DES 解密 -> 明文 P̂ -> 统计 BER_plain
        # =========================================================
        with torch.no_grad():
            adv_image_q = torch.round(torch.clamp(adv_image * 255, 0, 255)) / 255
            sanitized_img_q = torch.round(torch.clamp(model_deno(model_downup(adv_image_q))[0] * 255, 0, 255)) / 255

            cipher_hat = (decoder(sanitized_img_q) > 0).float()

            # ✅ 新增：密文 BER（关键）
            BER_cipher = (cipher_hat.view(-1) != secret_message.view(-1)).float().mean().item()
            # Ĉ bits -> bytes -> DES decrypt -> P̂ bytes -> bits
            cipher_hat_bytes = _bits_to_bytes(cipher_hat)
            plain_hat_bytes = des_ecb_decrypt(cipher_hat_bytes, des_key8)
            plain_hat_bits = _bytes_to_bits(plain_hat_bytes, num_bits=plain_message.numel(), device=cipher_hat.device)
            plain_hat = plain_hat_bits.view_as(plain_message)

            BER_plain = (plain_hat.view(-1) != plain_message.view(-1)).float().mean().item()

            stego_resi = (adv_image_q - cover).abs() * c.residual_magnification
            sanit_resi = (sanitized_img_q - cover).abs() * c.residual_magnification

        # calculating metrics
        cover_copy = cover.clone().squeeze().permute(2, 1, 0).detach().cpu().numpy() * 255
        stego = adv_image_q.clone().squeeze().permute(2, 1, 0).detach().cpu().numpy() * 255
        sanit = sanitized_img_q.clone().squeeze().permute(2, 1, 0).detach().cpu().numpy() * 255
        stego_resi_np = stego_resi.clone().squeeze().permute(2, 1, 0).detach().cpu().numpy() * 255
        sanit_resi_np = sanit_resi.clone().squeeze().permute(2, 1, 0).detach().cpu().numpy() * 255

        stego_psnr = calculate_psnr(cover_copy, stego)
        stego_ssim = calculate_ssim(cover_copy, stego)
        sanit_psnr = calculate_psnr(cover_copy, sanit)
        sanit_ssim = calculate_ssim(cover_copy, sanit)

        logger.info('stego_psnr: {:.2f}, stego_ssim: {:.4f}'.format(stego_psnr, stego_ssim))
        logger.info('sanit_psnr: {:.2f}, sanit_ssim: {:.4f}'.format(sanit_psnr, sanit_ssim))
        logger.info('BER_cipher(before decrypt): {:.4f}'.format(BER_cipher))
        logger.info('BER_plain(after DES decrypt): {:.4f}'.format(BER_plain))

        # ✅ 只记录满足 PSNR 门限的样本（与你原逻辑一致）
        if stego_psnr > c.min_stego_psnr:
            stego_psnr_list.append(stego_psnr)
            stego_ssim_list.append(stego_ssim)
            santi_psnr_list.append(sanit_psnr)
            santi_ssim_list.append(sanit_ssim)
            ber_plain_list.append(BER_plain)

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
    logger.info('BER_plain_mean(after DES decrypt): {:.4f}'.format(np.array(ber_plain_list).mean()))
else:
    logger.info('No image passed min_stego_psnr, lists are empty. Try lowering min_stego_psnr or eps, or increase stego loss weight.')
