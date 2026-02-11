import torch
import torch.nn as nn

from improved_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
)

class DMSUDSCIFAR(nn.Module):
    def __init__(self,
                 ckpt_path="models/diffusion_models/cifar10_uncond_50M_500K.pt",
                 device="cuda",
                 t=500):
        super().__init__()
        self.device = device
        self.timestep = t

        args = model_and_diffusion_defaults()
        args.update(
            image_size=32,
            num_channels=128,
            num_res_blocks=3,
            learn_sigma=True,
            dropout=0.3,
            diffusion_steps=4000,
            noise_schedule="cosine",
        )

        model, diffusion = create_model_and_diffusion(**args)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state)
        model.to(device).eval()

        self.model = model
        self.diffusion = diffusion

    @torch.no_grad()
    def forward(self, x):
        x = x.to(self.device)
        B = x.size(0)
        t = torch.full((B,), self.timestep, device=self.device, dtype=torch.long)

        noise = torch.randn_like(x)
        x_t = self.diffusion.q_sample(x, t, noise=noise)

        out = self.diffusion.p_mean_variance(
            self.model, x_t, t, clip_denoised=True
        )
        x0_pred = out["pred_xstart"]

        return x0_pred.clamp(0, 1)
