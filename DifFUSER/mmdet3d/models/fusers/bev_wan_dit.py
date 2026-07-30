# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Adapted for 2D BEV diffusion in DifFUSER (SDPA attention, no flash_attn dependency).
import math

import torch
import torch.cuda.amp as amp
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['BevWanDiT', 'BevWanVideoDiT']


def _gelu_module():
    try:
        return nn.GELU(approximate='tanh')
    except TypeError:
        return nn.GELU()


def sinusoidal_embedding_1d(dim, position):
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


@amp.autocast(enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


@amp.autocast(enabled=False)
def rope_apply(x, grid_sizes, freqs):
    if not freqs.is_complex():
        freqs = torch.view_as_complex(freqs.double())
    n, c = x.size(2), x.size(3) // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
                            dim=-1).reshape(seq_len, 1, -1)
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)
    return torch.stack(output).float()


def sdpa_attention(q, k, v):
    """q,k,v: [B, L, N, D] -> [B, L, N, D]"""
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    return out.transpose(1, 2).contiguous()


class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        return super().forward(x.float()).type_as(x)


class BevSelfAttention(nn.Module):

    def __init__(self, dim, num_heads, qk_norm=True, eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, grid_sizes, freqs):
        b, s, n, d = x.size(0), x.size(1), self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)
        q = rope_apply(q, grid_sizes, freqs)
        k = rope_apply(k, grid_sizes, freqs)
        x = sdpa_attention(q, k, v)
        x = x.flatten(2)
        x = self.o(x)
        return x


class BevCrossAttention(BevSelfAttention):

    def forward(self, x, context):
        b, n, d = x.size(0), self.num_heads, self.head_dim
        lq, lk = x.size(1), context.size(1)
        q = self.norm_q(self.q(x)).view(b, lq, n, d)
        k = self.norm_k(self.k(context)).view(b, lk, n, d)
        v = self.v(context).view(b, lk, n, d)
        x = sdpa_attention(q, k, v)
        x = x.flatten(2)
        x = self.o(x)
        return x


class BevWanAttentionBlock(nn.Module):

    def __init__(self,
                 dim,
                 ffn_dim,
                 num_heads,
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = BevSelfAttention(dim, num_heads, qk_norm, eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = BevCrossAttention(dim, num_heads, qk_norm, eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), _gelu_module(),
            nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(self, x, e, grid_sizes, freqs, context):
        assert e.dtype == torch.float32
        with amp.autocast(dtype=torch.float32):
            e = (self.modulation + e).chunk(6, dim=1)

        y = self.self_attn(
            self.norm1(x).float() * (1 + e[1]) + e[0], grid_sizes, freqs)
        with amp.autocast(dtype=torch.float32):
            x = x + y * e[2]

        x = x + self.cross_attn(self.norm3(x), context)
        y = self.ffn(self.norm2(x).float() * (1 + e[4]) + e[3])
        with amp.autocast(dtype=torch.float32):
            x = x + y * e[5]
        return x


class BevWanHead(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.patch_size = patch_size
        self.out_dim = out_dim
        linear_out = patch_size * patch_size * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, linear_out)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        assert e.dtype == torch.float32
        with amp.autocast(dtype=torch.float32):
            e = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
            x = self.head(self.norm(x) * (1 + e[1]) + e[0])
        return x


class BevWanDiT(nn.Module):
    """Wan-style 2D DiT denoiser for BEV features."""

    def __init__(self,
                 in_planes,
                 dim=384,
                 ffn_dim=1536,
                 freq_dim=256,
                 num_heads=8,
                 num_layers=2,
                 patch_size=4,
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6):
        super().__init__()
        self.in_planes = in_planes
        self.dim = dim
        self.freq_dim = freq_dim
        self.patch_size = patch_size
        self.out_dim = in_planes
        p = patch_size

        self.patch_embedding = nn.Conv2d(
            in_planes * 2, dim, kernel_size=p, stride=p)
        self.cond_embedding = nn.Conv2d(
            in_planes, dim, kernel_size=p, stride=p)

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        self.blocks = nn.ModuleList([
            BevWanAttentionBlock(dim, ffn_dim, num_heads, qk_norm,
                                   cross_attn_norm, eps)
            for _ in range(num_layers)
        ])
        self.head = BevWanHead(dim, in_planes, patch_size, eps)

        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
                          dim=1)
        # NCCL/DDP cannot broadcast complex buffers; store real/imag as float.
        self.register_buffer('freqs', torch.view_as_real(freqs).float())

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        nn.init.xavier_uniform_(self.cond_embedding.weight.flatten(1))
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        nn.init.zeros_(self.head.head.weight)
        if self.head.head.bias is not None:
            nn.init.zeros_(self.head.head.bias)

    def unpatchify(self, x, h_p, w_p):
        p = self.patch_size
        c = self.out_dim
        b, l, _ = x.shape
        assert l == h_p * w_p
        x = x.view(b, h_p, w_p, p, p, c)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        x = x.view(b, c, h_p * p, w_p * p)
        return x

    def forward(self, x_t, t, condition):
        """
        Args:
            x_t: [B, C_in, H, W] noisy features
            t: [B] or [1] diffusion timesteps
            condition: [B, C_in, H, W] clean multi-modal concat
        Returns:
            [B, C_in, H, W] prediction (x0 when used with pred_x0 objective)
        """
        b, _, h, w = x_t.shape
        p = self.patch_size
        assert h % p == 0 and w % p == 0

        if t.numel() == 1 and b > 1:
            t = t.expand(b)
        t = t.reshape(b)

        device = x_t.device
        freqs = self.freqs.to(device)

        x = self.patch_embedding(torch.cat([x_t, condition], dim=1))
        h_p, w_p = x.shape[2], x.shape[3]
        grid_sizes = torch.tensor(
            [[1, h_p, w_p]] * b, dtype=torch.long, device=device)
        x = x.flatten(2).transpose(1, 2)

        context = self.cond_embedding(condition)
        context = context.flatten(2).transpose(1, 2)

        with amp.autocast(dtype=torch.float32):
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, t).float())
            e0 = self.time_projection(e).unflatten(1, (6, self.dim))

        for block in self.blocks:
            x = block(x, e0, grid_sizes, freqs, context)

        x = self.head(x, e)
        x = self.unpatchify(x, h_p, w_p)
        return x.float() + condition.float()


class BevWanVideoHead(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (1, patch_size, patch_size)
        self.patch_size = tuple(patch_size)
        self.out_dim = out_dim
        linear_out = int(math.prod(self.patch_size)) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, linear_out)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        assert e.dtype == torch.float32
        with amp.autocast(dtype=torch.float32):
            e = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
            x = self.head(self.norm(x) * (1 + e[1]) + e[0])
        return x


class BevWanVideoDiT(nn.Module):
    """Wan-style 3D DiT denoiser for BEV sketch videos [B,C,F,H,W]."""

    def __init__(
        self,
        in_planes,
        dim=384,
        ffn_dim=1536,
        freq_dim=256,
        num_heads=8,
        num_layers=4,
        patch_size=(1, 2, 2),
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
    ):
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (1, patch_size, patch_size)
        self.in_planes = in_planes
        self.dim = dim
        self.freq_dim = freq_dim
        self.patch_size = tuple(patch_size)
        self.out_dim = in_planes
        pt, ph, pw = self.patch_size

        self.patch_embedding = nn.Conv3d(
            in_planes * 2, dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.cond_embedding = nn.Conv3d(
            in_planes, dim, kernel_size=self.patch_size, stride=self.patch_size
        )

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        self.blocks = nn.ModuleList(
            [
                BevWanAttentionBlock(
                    dim, ffn_dim, num_heads, qk_norm, cross_attn_norm, eps
                )
                for _ in range(num_layers)
            ]
        )
        self.head = BevWanVideoHead(dim, in_planes, self.patch_size, eps)

        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        freqs = torch.cat(
            [
                rope_params(1024, d - 4 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
            ],
            dim=1,
        )
        self.register_buffer("freqs", torch.view_as_real(freqs).float())
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        nn.init.xavier_uniform_(self.cond_embedding.weight.flatten(1))
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.zeros_(self.head.head.weight)
        if self.head.head.bias is not None:
            nn.init.zeros_(self.head.head.bias)

    def unpatchify(self, x, f_p, h_p, w_p):
        pt, ph, pw = self.patch_size
        c = self.out_dim
        b, l, _ = x.shape
        assert l == f_p * h_p * w_p
        x = x.view(b, f_p, h_p, w_p, pt, ph, pw, c)
        x = torch.einsum("bfhwpqrc->bcfphqwr", x)
        x = x.reshape(b, c, f_p * pt, h_p * ph, w_p * pw)
        return x

    def forward(self, x_t, t, condition, context_tokens=None):
        """
        Args:
            x_t: [B, C, F, H, W]
            t: [B] or [1]
            condition: [B, C, F, H, W]
            context_tokens: optional [B, L, dim] extra cross-attn context
        """
        b, _, f, h, w = x_t.shape
        pt, ph, pw = self.patch_size
        assert f % pt == 0 and h % ph == 0 and w % pw == 0

        if t.numel() == 1 and b > 1:
            t = t.expand(b)
        t = t.reshape(b)

        device = x_t.device
        freqs = self.freqs.to(device)

        x = self.patch_embedding(torch.cat([x_t, condition], dim=1))
        f_p, h_p, w_p = x.shape[2], x.shape[3], x.shape[4]
        grid_sizes = torch.tensor(
            [[f_p, h_p, w_p]] * b, dtype=torch.long, device=device
        )
        x = x.flatten(2).transpose(1, 2)

        context = self.cond_embedding(condition)
        context = context.flatten(2).transpose(1, 2)
        if context_tokens is not None:
            context = torch.cat([context_tokens, context], dim=1)

        with amp.autocast(dtype=torch.float32):
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, t).float()
            )
            e0 = self.time_projection(e).unflatten(1, (6, self.dim))

        for block in self.blocks:
            x = block(x, e0, grid_sizes, freqs, context)

        x = self.head(x, e)
        x = self.unpatchify(x, f_p, h_p, w_p)
        return x.float() + condition.float()
