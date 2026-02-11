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

cover_dataset = c.cover_dataset_dir.split('/')[-1]
logger_name = 'LBFGS_random_decoder'
image_save_dirs = os.path.join('results', logger_name, cover_dataset)#
mkdirs(image_save_dirs)
logger_info(logger_name, log_path=os.path.join(image_save_dirs, 'result' + '.log'))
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

#****************************** parparing decoder1 & decoder2**************************************
decoder1 = decodingNetwork(input_channel=c.decoder_in_channels, output_channels=c.decoder_out_channels, 
                          l1_stride=c.l1_stride, l2_stride=c.l2_stride, l3_stride=c.l3_stride).to(device)
decoder2 = decodingNetwork(input_channel=c.decoder_in_channels, output_channels=c.decoder_out_channels, 
                          l1_stride=c.l1_stride, l2_stride=c.l2_stride, l3_stride=c.l3_stride).to(device)

from guobiao.zhu_4.denoise.MPRNet import MPRNet
from guobiao.zhu_4.model import downup
model_deno = MPRNet(in_c=c.sanitized_model_inchannles, out_c=c.sanitized_model_inchannles).to(device)
model_downup = downup(c.sanitized_model_inchannles).to(device)
model_deno.load_state_dict(torch.load(c.pre_trained_sanitized_model_path)['denoise'])
model_downup.load_state_dict(torch.load(c.pre_trained_sanitized_model_path)['downup'])

cover_image_path_list = list(sorted(glob.glob(os.path.join(c.cover_dataset_dir, '*'))))

stego_psnr_list = []; stego_ssim_list = []
santi_psnr_list = []; santi_ssim_list = []
secret_recovery_BER1_list = []
secret_recovery_BER2_list = []

for i in range(len(cover_image_path_list)): 
    logger.info('*'*60)
    logger.info('hiding secret message into the {}-th cover image'.format(i+1))

    # loading cover image
    cover = imread(cover_image_path_list[i], pilmode='RGB') / 255.0
    cover = resize(cover, (c.cover_image_size, c.cover_image_size))
    cover = torch.FloatTensor(cover).permute(2, 1, 0).unsqueeze(0).to(device)

    #****************************** parparing secret message1 & secret message2**************************************
    # praparing secret message
    out1 = decoder1(cover)
    out2 = decoder2(cover)
    
    secret_message1 = torch.bernoulli(torch.empty(out1.shape).uniform_(0, 1)).to(out1.device)
    secret_message2 = torch.bernoulli(torch.empty(out1.shape).uniform_(0, 1)).to(out1.device)
    # print(secret_message)

    if i == 0 or i == len(cover_image_path_list)-1:
        logger.info('the shape of cover image: {}'.format(cover.shape))
        logger.info('the shape of secret message1: {}'.format(secret_message1.shape))
        logger.info('paypoad: {:.4f} bpp for color image'.format(3*secret_message1.numel()/cover.numel()))

        logger.info('the shape of secret message2: {}'.format(secret_message2.shape))
        logger.info('paypoad: {:.4f} bpp for color image'.format(3*secret_message2.numel()/cover.numel()))

    # starting optimization
    for j in range(c.max_opti_times):
        logger.info('the {}-th optimization for the {}-th cover image'.format(j+1, i+1))
        # praparing decoder1
        random_seed_for_decodor1 = random.randint(0, 100000000)
        logger.info('random_seed_for_decodor1(receiver): {:s}'.format(str(random_seed_for_decodor1)))
        init_weights(decoder1, random_seed_for_decodor1)
        # decoder1.apply(shuffle_params)
        decoder1 = decoder1.to(device)
        decoder1.eval()

        # praparing decoder2
        random_seed_for_decodor2 = random.randint(0, 100000000)
        logger.info('random_seed_for_decodor2(receiver): {:s}'.format(str(random_seed_for_decodor2)))
        init_weights(decoder2, random_seed_for_decodor2)
        # decoder2.apply(shuffle_params)
        decoder2 = decoder2.to(device)
        decoder2.eval()
        


        adv_image = cover.clone().detach().contiguous()
        
        for k in range(c.steps // c.max_iter):
            adv_image.requires_grad = True
            optimizer = torch.optim.LBFGS([adv_image], lr=c.lr, max_iter=c.max_iter)

            def closure():
                img_downup_test = model_downup(adv_image)
                img_denoise = model_deno(img_downup_test)
                sanitized_img = torch.clamp(img_denoise[0], 0, 1)
                outputs1 = decoder1(sanitized_img)
                outputs2 = decoder2(sanitized_img)

                # loss = message1_loss + message2_loss + 0.5 * image_distortion_loss
                loss = criterion_secret(outputs1, secret_message1) + criterion_secret(outputs2, secret_message2) 
                + 0.5 * criterion_stego(adv_image, cover)
                optimizer.zero_grad()
                loss.backward()
                return loss

            optimizer.step(closure)
            delta = torch.clamp(adv_image - cover, min=-c.eps, max=c.eps)
            adv_image = torch.clamp(cover + delta, min=0, max=1).detach().contiguous()

            #****************************** calculating BER1 & BER2 **************************************
            BER1 = len(torch.nonzero((decoder1(torch.clamp(model_deno(model_downup(adv_image))[0], 0, 1))>0).float().view(-1) 
                                     != secret_message1.view(-1))) / secret_message1.numel()
            BER2 = len(torch.nonzero((decoder2(torch.clamp(model_deno(model_downup(adv_image))[0], 0, 1))>0).float().view(-1) 
                                     != secret_message2.view(-1))) / secret_message2.numel()
            print('iters:', (k+1)*20, ' BER1:', BER1)
            print('iters:', (k+1)*20, ' BER2:', BER2)
            if BER1==0 and BER2==0: break

        with torch.no_grad():
            adv_image = torch.round(torch.clamp(adv_image*255, 0, 255))/255
            sanitized_img = torch.round(torch.clamp(model_deno(model_downup(adv_image))[0]*255, 0, 255))/255
            BER1 = len(torch.nonzero((decoder1(sanitized_img)>0).float().view(-1) 
                                     != secret_message1.view(-1))) / secret_message1.numel()
            BER2 = len(torch.nonzero((decoder2(sanitized_img)>0).float().view(-1) 
                                     != secret_message2.view(-1))) / secret_message2.numel()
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
                cover_save_path = os.path.join(image_save_dirs, 'cover', cover_image_path_list[i].split('/')[-1].split('.')[0]+'.png')
                stego_save_path = os.path.join(image_save_dirs, 'stego', cover_image_path_list[i].split('/')[-1].split('.')[0]+'.png')
                stego_resi_save_path = os.path.join(image_save_dirs, 'stego_resi', cover_image_path_list[i].split('/')[-1].split('.')[0]+'.png')
                sanit_save_path = os.path.join(image_save_dirs, 'sanit', cover_image_path_list[i].split('/')[-1].split('.')[0]+'.png')
                sanit_resi_save_path = os.path.join(image_save_dirs, 'sanit_resi', cover_image_path_list[i].split('/')[-1].split('.')[0]+'.png')
                mkdirs(os.path.join(image_save_dirs, 'cover'))
                mkdirs(os.path.join(image_save_dirs, 'stego'))
                mkdirs(os.path.join(image_save_dirs, 'stego_resi'))
                mkdirs(os.path.join(image_save_dirs, 'sanit'))
                mkdirs(os.path.join(image_save_dirs, 'sanit_resi'))
                logger.info('saving images...')
                Image.fromarray(cover_copy.astype(np.uint8)).save(cover_save_path)
                Image.fromarray(stego.astype(np.uint8)).save(stego_save_path)
                Image.fromarray(stego_resi.astype(np.uint8)).save(stego_resi_save_path)
                Image.fromarray(sanit.astype(np.uint8)).save(sanit_save_path)
                Image.fromarray(sanit_resi.astype(np.uint8)).save(sanit_resi_save_path)       
            break

logger.info('stego_psnr_mean: {:.2f}, stego_ssim_mean: {:.4f}'.format(np.array(stego_psnr_list).mean(), np.array(stego_ssim_list).mean()))
logger.info('santi_psnr_mean: {:.2f}, santi_ssim_mean: {:.4f}'.format(np.array(santi_psnr_list).mean(), np.array(santi_ssim_list).mean()))
logger.info('secret_recovery_BER1: {:.4f}'.format(np.array(secret_recovery_BER1_list).mean()))
logger.info('secret_recovery_BER2: {:.4f}'.format(np.array(secret_recovery_BER2_list).mean()))