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

# =========================================================
# 自定义输出路径：将实验结果保存在 my_results 文件夹中
# =========================================================
import os
from datetime import datetime

logger_name = 'LBFGS_random_decoder'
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

# parparing decoder 
decoder = decodingNetwork(input_channel=c.decoder_in_channels, output_channels=c.decoder_out_channels, l1_stride=c.l1_stride, l2_stride=c.l2_stride, l3_stride=c.l3_stride).to(device)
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

stego_psnr_list = []; stego_ssim_list = []
santi_psnr_list = []; santi_ssim_list = []
secret_recovery_BER_list = []

for i in range(len(cover_image_path_list)): 
    logger.info('*'*60)
    logger.info('hiding secret message into the {}-th cover image'.format(i+1))

    # loading cover image
    cover = imread(cover_image_path_list[i], pilmode='RGB') / 255.0
    cover = resize(cover, (c.cover_image_size, c.cover_image_size))
    cover = torch.FloatTensor(cover).permute(2, 1, 0).unsqueeze(0).to(device)

    # praparing secret message
    out = decoder(cover)
    secret_message = torch.bernoulli(torch.empty(out.shape).uniform_(0, 1)).to(out.device)
    # print(secret_message)

    if i == 0 or i == len(cover_image_path_list)-1:
        logger.info('the shape of cover image: {}'.format(cover.shape))
        logger.info('the shape of secret message: {}'.format(secret_message.shape))
        logger.info('paypoad: {:.4f} bpp for color image'.format(3*secret_message.numel()/cover.numel()))

    # starting optimization
    for j in range(c.max_opti_times):
        logger.info('the {}-th optimization for the {}-th cover image'.format(j+1, i+1))
        # praparing decoder
        random_seed_for_decodor = random.randint(0, 100000000)
        logger.info('random_seed_for_decodor(receiver): {:s}'.format(str(random_seed_for_decodor)))
        init_weights(decoder, random_seed_for_decodor)
        # decoder.apply(shuffle_params)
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

            BER = len(torch.nonzero((decoder(torch.clamp(model_deno(model_downup(adv_image))[0], 0, 1))>0).float().view(-1) != secret_message.view(-1))) / secret_message.numel()
            print('iters:', (k+1)*20, ' BER:', BER)
            if BER==0: break

        with torch.no_grad():
            adv_image = torch.round(torch.clamp(adv_image*255, 0, 255))/255
            sanitized_img = torch.round(torch.clamp(model_deno(model_downup(adv_image))[0]*255, 0, 255))/255
            BER = len(torch.nonzero((decoder(sanitized_img)>0).float().view(-1) != secret_message.view(-1))) / secret_message.numel()
            stego_resi = (adv_image - cover).abs() * c.residual_magnification
            sanit_resi = (sanitized_img - cover).abs() * c.residual_magnification

        # calculing and recoding metrics
        cover_copy = cover.clone().squeeze().permute(2,1,0).detach().cpu().numpy() * 255
        stego = adv_image.clone().squeeze().permute(2,1,0).detach().cpu().numpy() * 255
        sanit = sanitized_img.clone().squeeze().permute(2,1,0).detach().cpu().numpy() * 255
        stego_resi = stego_resi.clone().squeeze().permute(2,1,0).detach().cpu().numpy() * 255
        sanit_resi = sanit_resi.clone().squeeze().permute(2,1,0).detach().cpu().numpy() * 255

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
            break

logger.info('stego_psnr_mean: {:.2f}, stego_ssim_mean: {:.4f}'.format(np.array(stego_psnr_list).mean(), np.array(stego_ssim_list).mean()))
logger.info('stego_psnr_mean: {:.2f}, stego_ssim_mean: {:.4f}'.format(np.array(santi_psnr_list).mean(), np.array(santi_ssim_list).mean()))
logger.info('secret_recovery_BER: {:.4f}'.format(np.array(secret_recovery_BER_list).mean()))



