# simple_dncnn_model_filter.py
import torch.nn as nn


def make_dncnn_model_filter():
    """
    构建与你的 530400_G.pth 中的 model_filter 完全一致的网络层数。
    总共有 48 层（0,2,5,8,11,...,44,47）
    """
    layers = []
    in_channels = 1
    out_channels = 1
    features = 64

    # 第 0 层 head：Conv + ReLU
    layers.append(nn.Conv2d(in_channels, features, 3, 1, 1))
    layers.append(nn.ReLU(inplace=True))

    # 中间 18 个 conv block（共 18 × 2 层）
    for _ in range(18):
        layers.append(nn.Conv2d(features, features, 3, 1, 1))
        layers.append(nn.ReLU(inplace=True))

    # 最后 tail 输出层
    layers.append(nn.Conv2d(features, out_channels, 3, 1, 1))

    return nn.Sequential(*layers)
