import torch 
import torch.nn as nn 
import torch.nn.functional as F
import math
import os
import time
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from src.config import (
    BASE_CH,
    DDPM_BETA_END,
    DDPM_BETA_START,
    DDPM_T,
    IN_CHANNELS,
    TIME_DIM,
)



class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000.0) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb



class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim=None):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_emb_proj = nn.Linear(time_emb_dim, out_ch) if time_emb_dim is not None else None
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip_conv = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t=None):
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        if self.time_emb_dim is not None and t is not None:
            time_emb = self.time_emb_proj(t)[:, :, None, None]
            h = h + time_emb

        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)

        return h + self.skip_conv(x)



class Down(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim=None):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.resblock = ResBlock(in_ch, out_ch, time_emb_dim)

    def forward(self, x, t=None):
        h = self.resblock(x, t)
        x_down = F.avg_pool2d(h, 2)
        return x_down, h


class Up(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim=None):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.resblock = ResBlock(in_ch, out_ch, time_emb_dim)


    def forward(self, x, skip, t=None):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = torch.cat([x, skip], dim=1)
        h = self.resblock(x, t)
        return h



class LightUNet(nn.Module):

    def __init__(self, in_ch=IN_CHANNELS, base_ch=BASE_CH, ch_mult=(1, 2, 4), time_emb_dim=TIME_DIM):

        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim)
        )

        self.init_conv = nn.Conv2d(in_ch, base_ch, kernel_size=3, padding=1)

        channels = [base_ch * m for m in ch_mult]
        self.downs = nn.ModuleList()

        in_c = base_ch
        skip_channels = []

        for out_c in channels:
            self.downs.append(Down(in_c, out_c, time_emb_dim))
            skip_channels.append(out_c)
            in_c = out_c

        self.mid_block1 = ResBlock(in_c, channels[-1], time_emb_dim)
        self.mid_block2 = ResBlock(channels[-1], channels[-1], time_emb_dim)


        self.ups = nn.ModuleList()
        for skip_c in reversed(skip_channels):
            self.ups.append(Up(in_c + skip_c, skip_c, time_emb_dim))
            in_c = skip_c

        self.final_norm = nn.GroupNorm(8, in_c)
        self.final_conv = nn.Conv2d(in_c, in_ch, kernel_size=3, padding=1)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        h = self.init_conv(x)
        skips = []
        
        for down in self.downs:
            h, skip = down(h, t_emb)
            skips.append(skip)

        h = self.mid_block1(h, t_emb)
        h = self.mid_block2(h, t_emb)

        for up in self.ups:
            skip = skips.pop()
            h = up(h, skip, t_emb)


        h = self.final_norm(h)
        h = F.silu(h)
        h = self.final_conv(h)
        return h




class DDPM(nn.Module):
    def __init__(self, model, T=DDPM_T, beta_start=DDPM_BETA_START, beta_end=DDPM_BETA_END):
        super().__init__()
        self.model = model
        self.T = T

        betas = torch.linspace(beta_start, beta_end, T)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer("sqrt_one_minus_alpha_bars", torch.sqrt(1.0 - alpha_bars))
        self.register_buffer("sigmas", torch.sqrt(betas))

    def forward(self, x_t, t_idx):
        return self.model(x_t, t_idx.float())

    def _to_image_shape(self, coeff: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return coeff.view(x.shape[0], 1, 1, 1)

    def noising(self, t_idx: torch.Tensor, x_0: torch.Tensor, eps: torch.Tensor = None) -> torch.Tensor:
        """Forward diffusion : q(x_t | x_0)."""
        a = self._to_image_shape(self.alpha_bars[t_idx], x_0)
        if eps is None:
            eps = torch.randn_like(x_0)

        x_t = torch.sqrt(a) * x_0 + torch.sqrt(1.0 - a) * eps
        return x_t

    @torch.no_grad()
    def denoising(self, t_idx: int, x_t: torch.Tensor, method: str = "DDPM", t_prev: int = None) -> torch.Tensor:
        """Un pas de reverse diffusion (même entier t_idx pour tout le batch)."""
        device = x_t.device
        t = torch.full((x_t.shape[0],), t_idx, device=device, dtype=torch.long)
        eps = self.forward(x_t=x_t, t_idx=t)

        alpha_t = self._to_image_shape(self.alphas[t], x_t)
        beta_t = self._to_image_shape(self.betas[t], x_t)
        alpha_bar_t = self._to_image_shape(self.alpha_bars[t], x_t)
        sigma_t = self._to_image_shape(self.sigmas[t], x_t)

        method = method.lower()
        if method == "ddpm":
            z = torch.randn_like(x_t) if t_idx > 0 else torch.zeros_like(x_t)
            hat_xt = (1.0 / torch.sqrt(alpha_t)) * (
                x_t - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * eps
            ) + sigma_t * z
            return hat_xt

        elif method == "ddim":
            x0_hat = (1.0 / torch.sqrt(alpha_bar_t)) * (
                x_t - torch.sqrt(1.0 - alpha_bar_t) * eps
            )
            #Optionnel mais utile sur images : clamp x0_hat dans [-1, 1] pour stabiliser
            x0_hat = torch.clamp(x0_hat, -1.0, 1.0)

            if t_prev is None:
                t_prev = t_idx - 1

            if t_prev >= 0:
                alpha_bar_prev = self.alpha_bars[t_prev].view(1, 1, 1, 1)
            else:
                alpha_bar_prev = torch.ones((1, 1, 1, 1), device=device)

            hat_xt = torch.sqrt(alpha_bar_prev) * x0_hat + torch.sqrt(1.0 - alpha_bar_prev) * eps
            return hat_xt

        else:
            raise ValueError("Unknown method: choose 'DDPM' or 'DDIM'")




    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        img_shape: tuple = (IN_CHANNELS, 64, 64),
        method: str = "DDPM",
        steps: int = None,
    ) -> torch.Tensor:
        """Génère n_samples images à partir de bruit pur (DDPM complet ou DDIM accéléré)."""
        device = self.betas.device
        x = torch.randn((n_samples, *img_shape), device=device)

        method = method.lower()
        if method == "ddpm":
            for t_idx in reversed(range(self.T)):
                x = self.denoising(t_idx=t_idx, x_t=x, method="ddpm")

        elif method == "ddim":
            if steps is None or steps >= self.T:
                # Parcours complet pas à pas
                for t_idx in reversed(range(self.T)):
                    x = self.denoising(t_idx=t_idx, x_t=x, method="ddim", t_prev=t_idx - 1)
            else:
                # Sous-séquence régulière de `steps` instants entre T-1 et 0
                times = torch.linspace(self.T - 1, 0, steps, dtype=torch.long).tolist()
                for i, t_idx in enumerate(times):
                    t_prev = times[i + 1] if i + 1 < len(times) else -1
                    x = self.denoising(t_idx=t_idx, x_t=x, method="ddim", t_prev=t_prev)

        else:
            raise ValueError("Unknown method: choose 'DDPM' or 'DDIM'")

        return torch.clamp(x, -1.0, 1.0)








def get_ddpm_model(
    in_ch=IN_CHANNELS,
    base_ch=BASE_CH,
    ch_mult=(1, 2, 4),
    time_emb_dim=TIME_DIM,
    T=DDPM_T,
    beta_start=DDPM_BETA_START,
    beta_end=DDPM_BETA_END,
):
    unet = LightUNet(in_ch=in_ch, base_ch=base_ch, ch_mult=ch_mult, time_emb_dim=time_emb_dim)
    return DDPM(model=unet, T=T, beta_start=beta_start, beta_end=beta_end)







if __name__ == "__main__":
    # Test du modèle LightUNet
    model = LightUNet(in_ch=3, base_ch=40, ch_mult=(1, 2, 4), time_emb_dim=128)
    x = torch.randn(1, 3, 64, 64)  # Batch de taille 1, image 64x64 avec 3 canaux
    t = torch.tensor([10])  # Exemple de pas de temps
    output = model(x, t)
    print(output.shape)  # Devrait être (1, 3, 64, 64)
    print("Nombre de paramètres du modèle:", sum(p.numel() for p in model.parameters() if p.requires_grad))