# python
# 文件: train_suds.py
import os
import glob
import math
import argparse
from typing import List

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
from torchvision import transforms

from suds_cifar_model import SUDS_VAE


class ImageFolderFlat(Dataset):
    def __init__(self, root: str, size: int = 32, in_ch: int = 3):
        exts = ('.png', '.jpg', '.jpeg', '.bmp', '.webp')
        self.files: List[str] = [p for p in sorted(glob.glob(os.path.join(root, '*')))
                                 if p.lower().endswith(exts)]
        if not self.files:
            raise RuntimeError(f'No images found in {root}')
        tfs = []
        if in_ch == 1:
            tfs.append(transforms.Grayscale(num_output_channels=1))
        tfs += [
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),  # => [0,1]
        ]
        self.tf = transforms.Compose(tfs)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')
        x = self.tf(img)  # [C,H,W] in [0,1]
        return x


def kl_div(mu, logvar):
    # KL(q(z|x) || N(0,1)) 的逐元素均值形式
    return 0.5 * torch.mean(mu.pow(2) + logvar.exp() - 1.0 - logvar)


@torch.no_grad()
def psnr_batch(x, y, eps=1e-10):
    # x,y in [0,1]
    mse = F.mse_loss(x, y, reduction='mean').item()
    if mse < eps:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def train_one_epoch(model, loader, opt, device, beta):
    model.train()
    total = 0.0
    for x in loader:
        x = x.to(device, non_blocking=True)
        recon, mu, logvar = model(x)
        recon_loss = F.mse_loss(recon, x, reduction='mean')
        kl = kl_div(mu, logvar)
        loss = recon_loss + beta * kl

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    for x in loader:
        x = x.to(device, non_blocking=True)
        recon, mu, logvar = model(x)
        recon_loss = F.mse_loss(recon, x, reduction='mean')
        kl = kl_div(mu, logvar)
        loss = recon_loss + kl
        total_loss += loss.item()
        total_psnr += psnr_batch(x, recon)
    return total_loss / len(loader), total_psnr / len(loader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default=r'C:\Users\Gpz\Desktop\code\datasets\cifar_color')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--beta', type=float, default=1.0)       # KL 权重
    parser.add_argument('--in-ch', type=int, default=3, choices=[1, 3])
    parser.add_argument('--size', type=int, default=32)
    parser.add_argument('--val-split', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=str, default='checkpoint/suds_model.pth')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ds = ImageFolderFlat(args.data, size=args.size, in_ch=args.in_ch)
    n_val = max(1, int(len(ds) * args.val_split))
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val],
                                    generator=torch.Generator().manual_seed(args.seed))

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=2, pin_memory=True)

    model = SUDS_VAE(in_channels=args.in_ch, latent_dim=128).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_psnr = -1.0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, opt, device, args.beta)
        val_loss, val_psnr = validate(model, val_loader, device)

        print(f'Epoch {epoch:03d} | train_loss={tr_loss:.6f} | '
              f'val_loss={val_loss:.6f} | val_psnr={val_psnr:.2f} dB')

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'in_channels': args.in_ch,
                'val_psnr': val_psnr,
                'args': vars(args),
            }, args.out)
            print(f'Saved best to {args.out} (val_psnr={val_psnr:.2f} dB)')

    print(f'Done. Best val_psnr={best_psnr:.2f} dB. '
          f'Checkpoint at {args.out}')


if __name__ == '__main__':
    main()
