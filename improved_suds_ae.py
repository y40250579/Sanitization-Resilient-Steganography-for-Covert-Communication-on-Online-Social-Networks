
import torch
import torch.nn as nn

class ImprovedSUDS_AE(nn.Module):
    def __init__(self, in_channels=3, base=64):
        super().__init__()
        # 编码（32->16->8->4），保留 skip
        self.e1 = nn.Sequential(
            nn.Conv2d(in_channels, base, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, 1, 1),
            nn.ReLU(inplace=True),
        )
        self.dn1 = nn.Conv2d(base, base, 4, 2, 1)         # 32->16
        self.e2 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base*2, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base*2, base*2, 3, 1, 1),
            nn.ReLU(inplace=True),
        )
        self.dn2 = nn.Conv2d(base*2, base*2, 4, 2, 1)     # 16->8
        self.e3 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(base*2, base*4, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base*4, base*4, 3, 1, 1),
            nn.ReLU(inplace=True),
        )
        self.dn3 = nn.Conv2d(base*4, base*4, 4, 2, 1)     # 8->4

        # 解码（4->8->16->32）+ 跳连接
        self.up1 = nn.ConvTranspose2d(base*4, base*4, 4, 2, 1)   # 4->8
        self.dec1 = nn.Sequential(
            nn.Conv2d(base*8, base*4, 3, 1, 1),
            nn.ReLU(True),
            nn.Conv2d(base*4, base*4, 3, 1, 1),
            nn.ReLU(True),
        )
        self.up2 = nn.ConvTranspose2d(base*4, base*2, 4, 2, 1)   # 8->16
        self.dec2 = nn.Sequential(
            nn.Conv2d(base*4, base*2, 3, 1, 1),
            nn.ReLU(True),
            nn.Conv2d(base*2, base*2, 3, 1, 1),
            nn.ReLU(True),
        )
        self.up3 = nn.ConvTranspose2d(base*2, base, 4, 2, 1)     # 16->32
        self.dec3 = nn.Sequential(
            nn.Conv2d(base*2, base, 3, 1, 1),
            nn.ReLU(True),
            nn.Conv2d(base, base//2, 3, 1, 1),
            nn.ReLU(True),
            nn.Conv2d(base//2, in_channels, 3, 1, 1),
        )

    def forward(self, x):
        s1 = self.e1(x)              # 32
        d1 = self.dn1(s1)            # 16
        s2 = self.e2(d1)             # 16
        d2 = self.dn2(s2)            # 8
        s3 = self.e3(d2)             # 8
        d3 = self.dn3(s3)            # 4

        u1 = self.up1(d3)            # 8
        r1 = self.dec1(torch.cat([u1, s3], dim=1))

        u2 = self.up2(r1)            # 16
        r2 = self.dec2(torch.cat([u2, s2], dim=1))

        u3 = self.up3(r2)            # 32
        out = self.dec3(torch.cat([u3, s1], dim=1))
        return torch.sigmoid(out)
