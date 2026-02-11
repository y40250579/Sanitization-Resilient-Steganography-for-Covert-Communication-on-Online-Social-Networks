
import os, glob, math, argparse
from typing import List
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from improved_suds_ae import ImprovedSUDS_AE

class ImageFolderFlat(Dataset):
    def __init__(self, root: str, size: int = 32):
        exts = ('.png', '.jpg', '.jpeg', '.bmp', '.webp')
        self.files: List[str] = [p for p in sorted(glob.glob(os.path.join(root, '*')))
                                 if p.lower().endswith(exts)]
        if not self.files:
            raise RuntimeError(f'No images in {root}')
        self.tf = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),  # [0,1]
        ])
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')
        return self.tf(img)

@torch.no_grad()
def psnr(x, y, eps=1e-10):
    mse = F.mse_loss(x, y, reduction='mean').item()
    return 99.0 if mse < eps else 10.0*math.log10(1.0/mse)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=str, required=True)
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--base', type=int, default=96)   # 5000 张建议更宽
    ap.add_argument('--val-split', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', type=str, default='checkpoint/suds_model.pth')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ds = ImageFolderFlat(args.data, size=32)
    n_val = max(1, int(len(ds)*args.val_split))
    n_train = len(ds)-n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val],
                                    generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=2, pin_memory=True)

    model = ImprovedSUDS_AE(in_channels=3, base=args.base).to(device)
    opt = Adam(model.parameters(), lr=args.lr)
    sched = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr*0.1)

    best_psnr = -1.0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    for epoch in range(1, args.epochs+1):
        # train
        model.train()
        total = 0.0
        for x in train_loader:
            x = x.to(device, non_blocking=True)
            recon = model(x)
            mse = F.mse_loss(recon, x, reduction='mean')
            l1 = F.l1_loss(recon, x, reduction='mean')
            loss = 0.5*mse + 0.5*l1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()

        # val
        model.eval()
        vloss, vpsnr = 0.0, 0.0
        with torch.no_grad():
            for x in val_loader:
                x = x.to(device, non_blocking=True)
                recon = model(x)
                mse = F.mse_loss(recon, x, reduction='mean')
                l1 = F.l1_loss(recon, x, reduction='mean')
                vloss += (0.5*mse + 0.5*l1).item()
                vpsnr += psnr(x, recon)
        vloss /= len(val_loader)
        vpsnr /= len(val_loader)

        print(f'Epoch {epoch:03d} | train_loss={total/len(train_loader):.6f} | '
              f'val_loss={vloss:.6f} | val_psnr={vpsnr:.2f} dB')

        if vpsnr > best_psnr:
            best_psnr = vpsnr
            torch.save({'model_state_dict': model.state_dict()}, args.out)
            print(f'Saved best ({vpsnr:.2f} dB) -> {args.out}')

    print(f'Done. Best val_psnr={best_psnr:.2f} dB')

if __name__ == '__main__':
    main()
