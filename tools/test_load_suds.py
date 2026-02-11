import os, torch
import config as c
from suds_cifar_model import SUDS_VAE

def main():
    ckpt_path = getattr(c, 'suds_checkpoint_path',
                 getattr(c, 'pre_trained_sanitized_model_path', ''))
    in_ch = getattr(c, 'suds_in_channels',
            getattr(c, 'sanitized_model_inchannles', 1))

    print(f"[dbg] cwd={os.getcwd()}")
    print(f"[dbg] ckpt_path={ckpt_path}")
    print(f"[dbg] is_abs={os.path.isabs(ckpt_path)} exists={os.path.exists(ckpt_path)}")
    if not os.path.isabs(ckpt_path):
        print(f"[dbg] abs(ckpt_path)={os.path.abspath(ckpt_path)}")

    if not ckpt_path or not os.path.exists(ckpt_path):
        parent = os.path.dirname(ckpt_path) or '.'
        try:
            print(f"[dbg] listdir({parent})={os.listdir(parent)}")
        except Exception as e:
            print(f"[dbg] listdir failed: {e}")
        print(f"[error] 未找到权重: {ckpt_path}")
        return

    model = SUDS_VAE(in_channels=in_ch,
                     latent_dim=getattr(c, 'suds_latent_dim', 128))
    ckpt = torch.load(ckpt_path, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[info] 加载完成: {ckpt_path}")
    print(f"[info] missing_keys={len(missing)} unexpected_keys={len(unexpected)}")

    means, stds = [], []
    for _, p in model.named_parameters():
        if p.requires_grad and p.dim() >= 2:
            means.append(float(p.mean()))
            stds.append(float(p.std()))
    if means and stds:
        pm, ps = sum(means)/len(means), sum(stds)/len(stds)
        print(f"[stat] param_mean≈{pm:.5f} param_std≈{ps:.5f}")
        if ps < 0.02:
            print("[warn] 参数标准差整体偏小，需确认是否真的训练过。")

if __name__ == '__main__':
    main()