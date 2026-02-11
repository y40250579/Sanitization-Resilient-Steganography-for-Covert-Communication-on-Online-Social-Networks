# python
gpu_id = '0'

steps =400
max_iter = 20
lr = 0.1
eps = 0.02

decoder_in_channels = 3
decoder_out_channels = 1
l1_stride = 2
l2_stride = 2
l3_stride = 2

pre_trained_sanitized_model_path = 'checkpoint/best_color.pth'
sanitized_model_inchannles = 3
cover_dataset_dir = r'C:\Users\Gpz\Desktop\code\guobiao\images\color\256\celeba'
cover_image_size = 256

save_images = True
residual_magnification = 5
max_opti_times = 5
min_stego_psnr = 25

# 损失权重
secret_weight =15
stego_weight = 15
sanit_weight = 12

# 是否每次尝试重置解码器
reset_decoder_each_try = True

# 若 suds 训练时使用 CIFAR 归一化，设置为 True
use_cifar_norm = False
cifar_mean = [0.4914, 0.4822, 0.4465]
cifar_std = [0.2470, 0.2435, 0.2616]


enc_key = "shared_key_for_review_exp"
max_images = 5
