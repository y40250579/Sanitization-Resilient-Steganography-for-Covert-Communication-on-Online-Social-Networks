import os
import pickle
import numpy as np
from PIL import Image

# ====== 路径配置 ======
# CIFAR-10 Python 数据集所在目录（确保里面有 data_batch_1 ~ data_batch_5）
data_dir = r"D:\anaconda\cifar-10-python\cifar-10-batches-py"

# 输出到你的实验目录
output_dir = r"C:\Users\Gpz\Desktop\code\datasets\cifar_color"
os.makedirs(output_dir, exist_ok=True)

# ====== 加载 CIFAR 批次数据 ======
def load_batch(filepath):
    with open(filepath, 'rb') as f:
        dict_data = pickle.load(f, encoding='bytes')
        images = dict_data[b'data']
        labels = dict_data[b'labels']
    # CIFAR 每张图为 32x32x3 (RGB)
    images = images.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return images, labels

# 只加载第一个批次 (data_batch_1)
batch_file = os.path.join(data_dir, "data_batch_1")
images, labels = load_batch(batch_file)

# ====== 保存前 30 张彩色图像 ======
num_to_save = 30
for idx in range(num_to_save):
    img = Image.fromarray(images[idx])
    save_path = os.path.join(output_dir, f"{idx+1:02d}.png")
    img.save(save_path)

print(f"✅ 已成功保存前 {num_to_save} 张 CIFAR-10 彩色图像到：\n{output_dir}")
