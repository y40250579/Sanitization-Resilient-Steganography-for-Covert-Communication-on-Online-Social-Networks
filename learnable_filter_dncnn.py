import os
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# 1. 你的 U-Net 样式滤波器：filterNet（从你之前代码拷贝）
# =========================================================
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
            xout = F.interpolate(x, (h, w), mode=self.mode, align_corners=True)
        return xout


class filterNet(nn.Module):
    def __init__(self):
        super(filterNet, self).__init__()
        # 512 --> 256
        self.down1 = nn.Sequential(
            nn.Conv2d(1, 4, 3, 1, 1),
            nn.MaxPool2d(2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(4),
        )

        # 256 --> 128
        self.down2 = nn.Sequential(
            nn.Conv2d(4, 16, 3, 1, 1),
            nn.MaxPool2d(2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(16),
        )

        # 128 --> 64
        self.down3 = nn.Sequential(
            nn.Conv2d(16, 32, 3, 1, 1),
            nn.MaxPool2d(2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(32),
        )

        # 64 --> 32
        self.down4 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.MaxPool2d(2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(64),
        )

        self.filterProcess = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, 3, 1, 1),
            nn.LeakyReLU(0.2),
        )

        self.myupsample = pureUpsampling()

        self.up4 = nn.Sequential(
            nn.Conv2d(128 + 32, 128, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2)
        )

        self.up3 = nn.Sequential(
            nn.Conv2d(128 + 16, 128, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2)
        )

        self.up2 = nn.Sequential(
            nn.Conv2d(128 + 4, 128, 3, 1, 1),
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

        up_4 = self.myupsample(down_process)  # 32 -> 64
        up_4_cat = torch.cat((up_4, down_3), 1)
        up_4_final = self.up4(up_4_cat)

        up_3 = self.myupsample(up_4_final)  # 64 -> 128
        up_3_cat = torch.cat((up_3, down_2), 1)
        up_3_final = self.up3(up_3_cat)

        up_2 = self.myupsample(up_3_final)  # 128 -> 256
        up_2_cat = torch.cat((up_2, down_1), 1)
        up_2_final = self.up2(up_2_cat)

        up_1 = self.myupsample(up_2_final)  # 256 -> 512
        up_1 = self.up1(up_1)

        return up_1


# =========================================================
# 2. 轻量版 DnCNN + 自适应权重加载（你之前高斯+DNCNN 那套）
# =========================================================
class DnCNN(nn.Module):
    """
    最小 DnCNN：输出噪声预测，输入/输出通道 = channels
    """
    def __init__(self, channels: int = 1, num_of_layers: int = 17, features: int = 64):
        super(DnCNN, self).__init__()
        layers = []
        layers.append(nn.Conv2d(channels, features, kernel_size=3, padding=1, bias=True))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(num_of_layers - 2):
            layers.append(nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(features))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(features, channels, kernel_size=3, padding=1, bias=True))
        self.dncnn = nn.Sequential(*layers)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dncnn(x)


def load_dncnn_weights_adapt(model: nn.Module, ckpt_path: str, device='cpu') -> bool:
    """自适应加载 DnCNN-S-50 权重（一模一样用你之前那套逻辑）"""
    if not ckpt_path or not os.path.exists(ckpt_path):
        print(f"⚠️ DnCNN checkpoint not found: `{ckpt_path}`")
        return False

    raw = torch.load(ckpt_path, map_location=device)
    if isinstance(raw, dict) and 'state_dict' in raw:
        state = raw['state_dict']
    elif isinstance(raw, dict):
        state = raw
    else:
        print("⚠️ DnCNN checkpoint 格式异常。")
        return False

    # 去掉 module. 前缀
    state = {k.replace('module.', ''): v for k, v in state.items()}

    try:
        model.load_state_dict(state, strict=False)
        print("✅ DnCNN load_state_dict(strict=False) succeeded.")
        return True
    except Exception as e:
        print("ℹ️ direct load failed, try adaptive fix:", e)

    model_state = model.state_dict()
    state_fixed = state.copy()
    conv_keys = [k for k, v in state_fixed.items() if hasattr(v, 'dim') and v.dim() == 4]
    if not conv_keys:
        print("⚠️ 未找到 conv 权重用于自适应修复。")
        return False

    first_k, last_k = conv_keys[0], conv_keys[-1]
    w_first = state_fixed[first_k]
    m_w_first = model_state.get(first_k)
    if m_w_first is not None and w_first.shape != m_w_first.shape:
        if w_first.shape[1] == 1 and m_w_first.shape[1] == 3:
            state_fixed[first_k] = w_first.repeat(1, 3, 1, 1)
            b = first_k.replace('.weight', '.bias')
            if b not in state_fixed:
                state_fixed[b] = torch.zeros(
                    state_fixed[first_k].shape[0],
                    dtype=w_first.dtype,
                    device=w_first.device
                )
            print(f"ℹ️ 修复 {first_k} 输入通道 1 -> 3")

    w_last = state_fixed[last_k]
    m_w_last = model_state.get(last_k)
    if m_w_last is not None and w_last.shape != m_w_last.shape:
        if w_last.shape[0] == 1 and m_w_last.shape[0] == 3:
            state_fixed[last_k] = w_last.repeat(3, 1, 1, 1)
            b = last_k.replace('.weight', '.bias')
            if b in state_fixed:
                state_fixed[b] = state_fixed[b].repeat(3)
            else:
                state_fixed[b] = torch.zeros(3, dtype=w_last.dtype, device=w_last.device)
            print(f"ℹ️ 修复 {last_k} 输出通道 1 -> 3")

    try:
        model.load_state_dict(state_fixed, strict=False)
        print("✅ DnCNN 自适应修复并加载成功（strict=False）。")
        return True
    except Exception as e2:
        print("❌ 自适应加载最终失败：", e2)
        return False


# =========================================================
# 3. 最终组合清洗器：filterNet(530400_G) + DnCNN(DnCNN-S-50)
# =========================================================
class LearnableFilterDncnnCleaner(nn.Module):
    """
    方案 B：
      - my_v_filter: 使用 530400_G.pth 中 my_v_filter.* 参数
      - dncnn: 使用 DnCNN-S-50.pth 预训练权重
    前向：
      x -> my_v_filter -> x_f
      x_f -> DnCNN (预测噪声 n)
      输出 sanitized = clamp(x_f - n, 0, 1)
    """
    def __init__(
        self,
        filter_ckpt_path: str,
        dncnn_weight_path: str,
        channels: int = 1,
        num_dncnn_layers: int = 17,
        device = None
    ):
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1) 可学习滤波器
        self.my_v_filter = filterNet().to(self.device)

        # 2) DnCNN（预测噪声）
        self.dncnn = DnCNN(channels=channels, num_of_layers=num_dncnn_layers).to(self.device)

        # 3) 加载 my_v_filter 参数
        print(f"🔍 Load pretrained filterNet from: {filter_ckpt_path}")
        if not os.path.exists(filter_ckpt_path):
            print(f"⚠️ filter checkpoint not found: {filter_ckpt_path}")
        else:
            ckpt = torch.load(filter_ckpt_path, map_location=self.device)
            if isinstance(ckpt, dict) and 'state_dict' in ckpt:
                ckpt = ckpt['state_dict']

            # 只取 my_v_filter.*，丢弃 model_filter.*
            v_filter_state = {
                k.replace("my_v_filter.", ""): v
                for k, v in ckpt.items()
                if k.startswith("my_v_filter.")
            }

            missing, unexpected = self.my_v_filter.load_state_dict(v_filter_state, strict=False)
            print("✅ my_v_filter 加载完成")
            if len(missing) > 0:
                print("  ⭕ 缺失参数（这些当初没存进 ckpt，将保持随机初始化）：")
                for name in missing:
                    print(f"   - {name}")
            if len(unexpected) > 0:
                print("  ⚠️ 发现未使用的参数键（忽略即可，例如旧的 model_filter.*）：")
                for name in unexpected[:10]:
                    print(f"   - {name}")
                if len(unexpected) > 10:
                    print(f"   ... 共 {len(unexpected)} 个未使用参数")

        # 4) 加载 DnCNN 权重（来自 DnCNN-S-50.pth）
        print(f"🔍 Load pretrained DnCNN from: {dncnn_weight_path}")
        ok = load_dncnn_weights_adapt(self.dncnn, dncnn_weight_path, device=self.device)
        if not ok:
            print("⚠️ DnCNN 权重加载失败，将使用随机初始化。")

        self.my_v_filter.eval()
        self.dncnn.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 1, H, W], 0~1
        返回清洗后的图像（0~1）
        """
        x = x.to(self.device)
        with torch.no_grad():
            x_f = self.my_v_filter(x)          # 先通过可学习滤波器
            noise_pred = self.dncnn(x_f)       # 再预测噪声
            sanitized = torch.clamp(x_f - noise_pred, 0.0, 1.0)
        return sanitized
class BlendedLearnableCleaner(nn.Module):
    """
    对 LearnableFilterDncnnCleaner 进行线性混合：
    S_blend(x) = (1-alpha)*x + alpha*S_strong(x)
    用来提高 clean_PSNR，避免过度破坏图像。
    """
    def __init__(
        self,
        filter_ckpt_path: str,
        dncnn_weight_path: str,
        alpha: float = 0.3,
        channels: int = 1,
        num_dncnn_layers: int = 17,
        device=None,
    ):
        super().__init__()
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.alpha = alpha

        # 底层强清洗器
        self.base_cleaner = LearnableFilterDncnnCleaner(
            filter_ckpt_path=filter_ckpt_path,
            dncnn_weight_path=dncnn_weight_path,
            channels=channels,
            num_dncnn_layers=num_dncnn_layers,
            device=device,
        ).to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 1, H, W], 0~1
        """
        y_strong = self.base_cleaner(x)
        # 线性混合：越接近 0 越“温柔”，越接近 1 越“暴力”
        y_blend = (1.0 - self.alpha) * x + self.alpha * y_strong
        return y_blend
