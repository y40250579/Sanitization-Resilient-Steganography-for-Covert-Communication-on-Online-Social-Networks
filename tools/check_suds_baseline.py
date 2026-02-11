
# 文件: tools/check_suds_baseline.py
import os
import glob
import argparse
import numpy as np
from imageio.v2 import imread
from skimage.transform import resize

import torch
from torch import nn

import config as c
from suds_cifar_model import SUDS_VAE
from utils import calculate_psnr

# 兼容旧配置键
suds_in_ch = getattr(c, 'suds_in_channels', getattr(c, 'sanitized_model_inchannles', 1))
suds_ckpt = getattr(c, 'suds_checkpoint_path',
                    getattr(c, 'pre_trained_sanitized_model_path', './checkpoint/suds_cifar_128.pth'))

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def load_suds():
    suds = SUDS_VAE(in_channels=suds_in_ch,
                    latent_dim=getattr(c, 'suds_latent_dim', 128)).to(device).eval()
    if os.path.exists(suds_ckpt):
        ckpt = torch.load(suds_ckpt, map_location=device)
        sd = ckpt.get('state_dict', ckpt)
        suds.load_state_dict(sd)
        print(f'[info] SUDS checkpoint loaded: {suds_ckpt}')
    else:
        print(f'[warn] No SUDS checkpoint at: {suds_ckpt}')
    return suds

def _match_channels(x01: torch.Tensor, in_ch: int) -> torch.Tensor:
    return x01 if x01.shape[1] == in_ch else x01.repeat(1, in_ch, 1, 1)

def _to_gray_if_needed(y01: torch.Tensor, orig_ch: int) -> torch.Tensor:
    if orig_ch == 1 and y01.shape[1] == 3:
        w = torch.tensor([0.2989, 0.5870, 0.1140], device=y01.device).view(1, 3, 1, 1)
        y01 = (y01 * w).sum(dim=1, keepdim=True)
    return y01

def suds_apply_mode(suds: nn.Module, x01: torch.Tensor, mode: str) -> torch.Tensor:
    x01 = torch.clamp(x01, 0.0, 1.0)
    orig_ch = x01.shape[1]
    x_in = _match_channels(x01, suds_in_ch)
    if mode == 'tanh':
        out = suds(x_in * 2.0 - 1.0)
        if isinstance(out, (tuple, list)): out = out[0]
        y01 = torch.clamp((out + 1.0) * 0.5, 0.0, 1.0)
    elif mode == 'sigmoid':
        out = suds(x_in)
        if isinstance(out, (tuple, list)): out = out[0]
        y01 = torch.sigmoid(out)
    else:  # 'iden'
        out = suds(x_in)
        if isinstance(out, (tuple, list)): out = out[0]
        y01 = torch.clamp(out, 0.0, 1.0)
    return _to_gray_if_needed(y01, orig_ch=orig_ch)

@torch.no_grad()
def calibrate_mode(suds: nn.Module, sample_x01: torch.Tensor):
    modes = ['tanh', 'iden', 'sigmoid']
    psnrs = {}
    cover_np = (sample_x01.squeeze().cpu().numpy() * 255).astype(np.uint8)
    for m in modes:
        try:
            y = suds_apply_mode(suds, sample_x01, m)
            y_np = (y.squeeze().cpu().numpy() * 255).astype(np.uint8)
            psnrs[m] = calculate_psnr(cover_np, y_np)
        except Exception as e:
            psnrs[m] = -1.0
            print(f'[warn] mode={m} failed: {e}')
    best = max(psnrs.items(), key=lambda kv: kv[1])[0]
    return best, psnrs

def load_cover_tensor(path: str) -> torch.Tensor:
    # 按当前项目使用灰度 L，并统一到 [0,1]
    img = imread(path, pilmode='L') / 255.0
    img = resize(img, (c.cover_image_size, c.cover_image_size), anti_aliasing=True)
    x = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0).to(device)
    return x

def first_conv_in_channels(suds: nn.Module):
    for m in suds.modules():
        if isinstance(m, torch.nn.Conv2d):
            return m.in_channels
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max', type=int, default=8, help='评估的最大图片数')
    args = ap.parse_args()

    suds = load_suds()
    conv_in = first_conv_in_channels(suds)
    if conv_in is not None:
        print(f'[info] SUDS first Conv2d in_channels={conv_in}, configured suds_in_channels={suds_in_ch}')

    cover_paths = [
        p for p in sorted(glob.glob(os.path.join(c.cover_dataset_dir, '*')))
        if p.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]
    if not cover_paths:
        print(f'[error] No cover images in: {c.cover_dataset_dir}')
        return

    # 用首张图标定 I/O 模式
    x0 = load_cover_tensor(cover_paths[0])
    best_mode, psnrs = calibrate_mode(suds, x0)
    print(f'[info] Per-mode PSNR on the first cover: {psnrs}')
    print(f'[info] Choose best I/O mode: {best_mode}')

    # 统计前 N 张图的基线 PSNR
    psnr_list = []
    n = min(args.max, len(cover_paths))
    with torch.no_grad():
        for i in range(n):
            x = load_cover_tensor(cover_paths[i])
            y = suds_apply_mode(suds, x, best_mode)
            x_np = (x.squeeze().cpu().numpy() * 255).astype(np.uint8)
            y_np = (y.squeeze().cpu().numpy() * 255).astype(np.uint8)
            p = calculate_psnr(x_np, y_np)
            psnr_list.append(p)
            print(f'[eval] {i+1}/{n} {os.path.basename(cover_paths[i])}: PSNR={p:.2f} dB')
    mean_psnr = float(np.mean(psnr_list)) if psnr_list else 0.0
    print(f'[result] Best mode baseline mean PSNR over {n} images: {mean_psnr:.2f} dB')

if __name__ == '__main__':
    main()
