import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# SUDS_VAE 网络结构（适配灰度图输入，latent_dim=128）
# ============================================================
class SUDS_VAE(nn.Module):
    def __init__(self, in_channels=3, latent_dim=128):
        super(SUDS_VAE, self).__init__()

        # =============== 编码器部分 ===============
        self.enc_conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.enc_conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.enc_conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        # 全连接层（生成均值和方差）
        self.enc_fc1 = nn.Linear(128 * 4 * 4, latent_dim)
        self.enc_fc2 = nn.Linear(128 * 4 * 4, latent_dim)

        # =============== 解码器部分 ===============
        self.dec_fc1 = nn.Linear(latent_dim, 128 * 4 * 4)

        self.dec_conv1 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.dec_conv2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        # ✅ 注意：灰度版多一个 BN 层以匹配 MNIST 权重结构 (dec_conv3.1.*)
        self.dec_conv3 = nn.Sequential(
            nn.ConvTranspose2d(32, in_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.Sigmoid()  # 输出范围 [0,1]
        )

    # reparameterization trick
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        # 编码
        x = self.enc_conv1(x)
        x = self.enc_conv2(x)
        x = self.enc_conv3(x)
        x = x.view(x.size(0), -1)
        mu = self.enc_fc1(x)
        logvar = self.enc_fc2(x)
        z = self.reparameterize(mu, logvar)

        # 解码
        x = self.dec_fc1(z)
        x = x.view(-1, 128, 4, 4)
        x = self.dec_conv1(x)
        x = self.dec_conv2(x)
        x = self.dec_conv3(x)

        # ✅ 返回三个值：输出图像、均值、方差
        return x, mu, logvar


# ============================================================
# 用于测试网络结构
# ============================================================
if __name__ == '__main__':
    model = SUDS_VAE(in_channels=1, latent_dim=128)
    x = torch.randn(1, 1, 32, 32)   # 灰度图输入
    y = model(x)
    print("✅ 输出尺寸:", y.shape)  # 应该是 [1, 1, 32, 32]
