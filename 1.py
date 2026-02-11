# 1.py
import os
import glob
import numpy as np
import torch
from PIL import Image

from learnable_filter_dncnn import BlendedLearnableCleaner  # ✅ 使用方案B混合清洗器


# =======================
# PSNR 计算函数
# =======================
def calculate_psnr(img1, img2):
    """
    img1, img2: numpy 数组, 范围 0~255, shape = (H, W)
    """
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100.0
    PIXEL_MAX = 255.0
    return 20 * np.log10(PIXEL_MAX / np.sqrt(mse))


def load_gray_image(path, target_size=None):
    """
    读取单张灰度图，返回：
    - img_np: numpy, 0~255, (H, W)
    - img_tensor: torch, 0~1, (1, 1, H, W)
    """
    img = Image.open(path).convert('L')  # 灰度
    if target_size is not None:
        img = img.resize((target_size, target_size), Image.BILINEAR)
    img_np = np.array(img)
    img_tensor = torch.from_numpy(img_np / 255.0).float().unsqueeze(0).unsqueeze(0)
    return img_np, img_tensor


def main():
    # =======================
    # 路径与设备
    # =======================
    # 👉 这里改成你自己的测试图像目录
    image_dir = r"C:\Users\Gpz\Desktop\code\one_pic\celeba"
    # 👉 这里是你的权重路径
    filter_ckpt_path = r"checkpoint/530400_G.pth"
    dncnn_ckpt_path = r"checkpoint/DnCNN-S-50.pth"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Using device: {device}")

    # 收集要测试的图片
    img_list = sorted(
        glob.glob(os.path.join(image_dir, "*.jpg")) +
        glob.glob(os.path.join(image_dir, "*.png"))
    )
    if len(img_list) == 0:
        print(f"⚠️ 目录中未找到图片: {image_dir}")
        return

    print(f"✅ 共找到 {len(img_list)} 张测试图片。")

    # 如果你希望统一到某个尺寸（比如 256x256），就在这里设
    target_size = 256

    # 想测试的 alpha 值
    alpha_list = [0.2, 0.3, 0.4]

    for alpha in alpha_list:
        print("\n" + "=" * 60)
        print(f"====== 测试 BlendedLearnableCleaner, alpha = {alpha} ======")

        # =======================
        # 初始化混合清洗器
        # =======================
        cleaner = BlendedLearnableCleaner(
            filter_ckpt_path=filter_ckpt_path,
            dncnn_weight_path=dncnn_ckpt_path,
            alpha=alpha,
            channels=1,
            num_dncnn_layers=17,
            device=device,
        ).to(device)
        cleaner.eval()

        psnr_list = []

        # =======================
        # 遍历每一张图做 clean 测试
        # =======================
        for img_path in img_list:
            img_np, img_tensor = load_gray_image(img_path, target_size=target_size)
            img_tensor = img_tensor.to(device)

            with torch.no_grad():
                out = cleaner(img_tensor)
            out_np = out.squeeze().cpu().numpy() * 255.0
            out_np = np.clip(out_np, 0, 255)

            psnr = calculate_psnr(img_np, out_np)
            psnr_list.append(psnr)

            print(f"{img_path} clean PSNR: {psnr}")

        mean_psnr = float(np.mean(psnr_list))
        print(f"alpha = {alpha} 平均 clean_PSNR: {mean_psnr}")

    print("\n🏁 所有 alpha 测试完成。")


if __name__ == "__main__":
    main()
