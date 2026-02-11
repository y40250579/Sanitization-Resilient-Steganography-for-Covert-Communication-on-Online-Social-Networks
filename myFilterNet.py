import torch
import torch.nn as nn
import torch.nn.functional as F


class pureUpsampling(nn.Module):
    def __init__(self, scale=2, mode='bilinear'):
        super(pureUpsampling, self).__init__()
        self.scale = scale
        self.mode = mode

    def forward(self, x):
        h, w = int(x.size(2) * self.scale), int(x.size(3) * self.scale)
        if self.mode == 'nearest':
            xout = F.interpolate(x, (h, w), mode=self.mode)
        else:
            xout = F.interpolate(x, (h,w), mode=self.mode, align_corners=True)

        return xout


class filterNet(nn.Module):
    def __init__(self):
        super(filterNet, self).__init__()
        # 512 --> 256
        self.down1 = nn.Sequential(
            nn.Conv2d(1, 4, 3,1,1),
            nn.MaxPool2d(2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(4),
        )

        # 256 --> 128
        self.down2 = nn.Sequential(
            nn.Conv2d(4, 16, 3,1,1),
            nn.MaxPool2d(2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(16),
        )


        # 128 --> 64
        self.down3 = nn.Sequential(
            nn.Conv2d(16, 32, 3,1,1),
            nn.MaxPool2d(2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(32),
        )


        # 64 --> 32
        self.down4 = nn.Sequential(
            nn.Conv2d(32, 64, 3,1,1),
            nn.MaxPool2d(2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(64),
        )


        self.filterProcess = nn.Sequential(
            nn.Conv2d(64, 128, 3,1,1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, 3,1,1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, 3,1,1),
            nn.LeakyReLU(0.2),   
        )

        
        self.myupsample = pureUpsampling()


        self.up4 = nn.Sequential(
            nn.Conv2d(128+32, 128, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2)
        )

        self.up3 = nn.Sequential(
            nn.Conv2d(128+16, 128, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2)
        )

        self.up2 = nn.Sequential(
            nn.Conv2d(128+4, 128, 3, 1, 1),
            nn.Conv2d(128, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2)
        )

        self.up1 = nn.Sequential(
            nn.Conv2d(128, 64, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 16, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, 1, 3, 1, 1),
            nn.LeakyReLU(0.2),
        )


    def forward(self, x):
        down_1 = self.down1(x)
        down_2 = self.down2(down_1)
        down_3 = self.down3(down_2)
        down_4 = self.down4(down_3)

        down_process = self.filterProcess(down_4)

        up_4 = self.myupsample(down_process) # 32 ---> 64
        up_4_cat = torch.cat((up_4, down_3), 1)
        up_4_final = self.up4(up_4_cat)

        up_3 = self.myupsample(up_4_final) # 64 ---> 128
        up_3_cat = torch.cat((up_3, down_2), 1)
        up_3_final = self.up3(up_3_cat)


        up_2 = self.myupsample(up_3_final) # 128 ---> 256
        up_2_cat = torch.cat((up_2, down_1), 1)
        up_2_final = self.up2(up_2_cat)

        up_1 = self.myupsample(up_2_final)
        up_1 = self.up1(up_1)

        return up_1


def main():
    net = filterNet()
    x = torch.rand(1, 1, 512, 512)
    y = net(x)
    print(y.size())


if __name__ == "__main__":
    main()