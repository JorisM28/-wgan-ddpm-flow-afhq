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


class FlowMatching(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model


    def forward(self, x_t, t):
        if t.ndim == 0:
            t = t.expand(x_t.shape[0])
        elif t.ndim > 1:
            t = t.view(-1)
        if t.shape[0] == 1 and x_t.shape[0] > 1:
            t = t.expand(x_t.shape[0])

        #mise à l'échélle pour sinusoidal embedding
        return self.model(x_t, t*999.0)


    def noising(self, time, clean, noise=None):
        x_1 = clean
        x_0 = noise
        if noise is None: 
            noise = torch.randn_like(clean)
        else :
            noise = noise

        t = time.view(-1, 1, 1, 1)
        x_t = (1.0 - t) * x_1 + t * x_0
        return x_t

    def flow(self, t, x_t, dt):
        t_tensor = torch.full(
            (x_t.shape[0],), t, device=x_t.device, dtype=x_t.dtype
        )
        v = self.forward(x_t, t_tensor)
        return x_t + dt * v

    @torch.no_grad()
    def sample(
        self,
        n_samples,
        img_shape,
        steps,
    ):
        device = next(self.model.parameters()).device
        x_t = torch.randn((n_samples, *img_shape), device=device)
        dt = 1.0 / steps

        for i in range(steps):
            t = i * dt
            x_t = self.flow(t, x_t, dt)
        return x_t



def get_flow_model(
    in_ch=IN_CHANNELS,
    base_ch=BASE_CH,
    ch_mult=(1, 2, 4),
    time_emb_dim=TIME_DIM,
):
    unet = LightUNet(
        in_ch=in_ch,
        base_ch=base_ch,
        ch_mult=ch_mult,
        time_emb_dim=time_emb_dim,
    )
    return FlowMatching(model=unet)