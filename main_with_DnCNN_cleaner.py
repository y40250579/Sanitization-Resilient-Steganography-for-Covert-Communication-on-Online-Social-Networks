# python
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class DnCNN(nn.Module):
    """
    最小化 DnCNN 实现（支持 channels\=1 或 3）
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

        # 初始化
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


def load_dncnn_weights_adapt(model: torch.nn.Module, ckpt_path: str, device='cpu') -> bool:
    """
    自适应加载 DnCNN 权重：
    - 处理 `module.` 前缀
    - 支持 checkpoint 包含 `state_dict`
    - 尝试 strict\=False 加载
    - 首/尾 conv 通道不匹配时复制通道
    返回 True 表示加载成功
    """
    if not ckpt_path or not os.path.exists(ckpt_path):
        print(f"⚠️ checkpoint not found: `{ckpt_path}`")
        return False

    raw = torch.load(ckpt_path, map_location=device)
    if isinstance(raw, dict) and 'state_dict' in raw:
        state = raw['state_dict']
    elif isinstance(raw, dict):
        state = raw
    else:
        print("⚠️ checkpoint 格式异常。")
        return False

    # 去掉 module. 前缀
    state = {k.replace('module.', ''): v for k, v in state.items()}

    # 先尝试直接加载（非严格）
    try:
        model.load_state_dict(state, strict=False)
        print("✅ load_state_dict with strict\=False succeeded.")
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

    # 修复第一个 conv 的输入通道（常见 checkpoint 为 in\_ch\=1，model 为 in\_ch\=3）
    w_first = state_fixed[first_k]
    m_w_first = model_state.get(first_k)
    if m_w_first is not None and w_first.shape != m_w_first.shape:
        if w_first.shape[1] == 1 and m_w_first.shape[1] == 3:
            state_fixed[first_k] = w_first.repeat(1, 3, 1, 1)
            b = first_k.replace('.weight', '.bias')
            if b not in state_fixed:
                state_fixed[b] = torch.zeros(state_fixed[first_k].shape[0], dtype=w_first.dtype, device=w_first.device)
            print(f"ℹ️ 修复 {first_k} 输入通道 1 \-> 3")

    # 修复最后一个 conv 的输出通道（若 checkpoint 输出为1而 model 要求3）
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
            print(f"ℹ️ 修复 {last_k} 输出通道 1 \-> 3")

    # 最终尝试加载修复后的 state
    try:
        model.load_state_dict(state_fixed, strict=False)
        print("✅ 自适应修复并加载成功（strict\=False）。")
        return True
    except Exception as e2:
        print("❌ 自适应加载最终失败：", e2)
        return False


class GaussianDnCNN(nn.Module):
    """
    高斯模糊 \+ DnCNN 清洗网络（支持梯度反传）
    初始化时调用 `load_dncnn_weights_adapt` 加载权重（若提供）
    """
    def __init__(self,
                 dncnn_weight_path: str = r'checkpoint/DnCNN-S-50.pth',
                 channels: int = 1,
                 kernel_size: int = 3,
                 sigma: float = 0.25,
                 num_of_layers: int = 17):
        super().__init__()
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.channels = channels
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.dncnn = DnCNN(channels=channels, num_of_layers=num_of_layers).to(self.device)

        if dncnn_weight_path:
            success = load_dncnn_weights_adapt(self.dncnn, dncnn_weight_path, device=self.device)
            if not success:
                print(f"⚠️ 加载 `{dncnn_weight_path}` 失败，使用随机初始化 DnCNN。")
        else:
            print("⚠️ 未提供 DnCNN 权重路径，使用随机初始化 DnCNN。")

        self.dncnn.eval()

    def gaussian_blur_torch(self, x: torch.Tensor) -> torch.Tensor:
        k = self.kernel_size
        s = self.sigma
        device = x.device
        ax = torch.arange(-(k // 2), k // 2 + 1, dtype=torch.float32, device=device)
        xx, yy = torch.meshgrid(ax, ax, indexing='xy')
        kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * s * s))
        kernel = kernel / kernel.sum()
        kernel = kernel.unsqueeze(0).unsqueeze(0)
        kernel = kernel.repeat(self.channels, 1, 1, 1)
        pad = k // 2
        return F.conv2d(x, kernel, padding=pad, groups=self.channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_blur = self.gaussian_blur_torch(x)
        noise_pred = self.dncnn(x_blur)
        sanitized_img = torch.clamp(x_blur - noise_pred, 0.0, 1.0)
        return sanitized_img


def make_sanitizer_from_config(cfg):
    """
    从配置对象构建 GaussianDnCNN：
    - 使用 `cfg.pre_trained_sanitized_model_path`
    - 使用 `cfg.sanitized_model_inchannles`
    - 可选 `cfg.sanitizer_kernel` 与 `cfg.sanitizer_sigma`
    """
    dncnn_path = getattr(cfg, 'pre_trained_sanitized_model_path', None)
    channels = int(getattr(cfg, 'sanitized_model_inchannles', 1))
    kernel = getattr(cfg, 'sanitizer_kernel', 5) if hasattr(cfg, 'sanitizer_kernel') else 5
    sigma = getattr(cfg, 'sanitizer_sigma', 0.8) if hasattr(cfg, 'sanitizer_sigma') else 0.8
    model = GaussianDnCNN(dncnn_weight_path=dncnn_path,
                          channels=channels,
                          kernel_size=kernel,
                          sigma=sigma).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval()
    return model


def example_usage():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Using device: {device}")
    dummy = torch.rand(1, 1, 64, 64).to(device)
    model = GaussianDnCNN(dncnn_weight_path="", channels=1, kernel_size=5, sigma=0.8).to(device)
    out = model(dummy)
    print("✅ Output shape:", out.shape)


if __name__ == "__main__":
    example_usage()

