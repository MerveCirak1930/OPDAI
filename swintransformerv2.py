"""
PyTorch implementation of Swin Transformer V2.

Ported from the MindSpore model in this project (post-norm Swin V2 with
log-spaced continuous relative position bias and cosine attention).
Parameter names match a PyTorch ``state_dict`` so MindSpore checkpoints can be
loaded after ``convert_weights.py`` renames ``gamma``/``beta`` and the
MindSpore CellList prefixes.
"""

from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = [
    "SwinTransformerV2",
    "swinv2_tiny_window8",
    "swinv2_tiny_window16",
    "swinv2_small_window8",
    "swinv2_small_window16",
    "swinv2_base_window8",
    "swinv2_base_window16",
    "swinv2_large_window16",
]


def to_2tuple(value):
    if isinstance(value, (tuple, list)):
        if len(value) == 1:
            return (int(value[0]), int(value[0]))
        return (int(value[0]), int(value[1]))
    return (int(value), int(value))


class DropPath(nn.Module):
    """Stochastic depth, per sample (timm-compatible)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.reshape(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).reshape(-1, window_size, window_size, c)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int, h: int, w: int) -> torch.Tensor:
    b = windows.shape[0] // (h * w // window_size // window_size)
    x = windows.reshape(b, h // window_size, w // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, -1)
    return x


class LogSpacedCPB(nn.Module):
    def __init__(
        self,
        window_size: Tuple[int, int],
        num_heads: int,
        pretrained_window_size: Tuple[int, int],
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads
        self.cpb_mlp0 = nn.Linear(2, 512, bias=True)
        self.cpb_mlp2 = nn.Linear(512, num_heads, bias=False)

        relative_coords_h = np.arange(-(self.window_size[0] - 1), self.window_size[0], dtype=float)
        relative_coords_w = np.arange(-(self.window_size[1] - 1), self.window_size[1], dtype=float)
        relative_coords_table = np.stack(np.meshgrid(relative_coords_h, relative_coords_w, indexing="ij"), axis=0)
        relative_coords_table = np.transpose(relative_coords_table, (1, 2, 0))
        relative_coords_table = np.expand_dims(relative_coords_table, axis=0)
        if pretrained_window_size[0] > 0:
            relative_coords_table[:, :, :, 0] /= pretrained_window_size[0] - 1
            relative_coords_table[:, :, :, 1] /= pretrained_window_size[1] - 1
        else:
            relative_coords_table[:, :, :, 0] /= self.window_size[0] - 1
            relative_coords_table[:, :, :, 1] /= self.window_size[1] - 1
        relative_coords_table *= 8
        relative_coords_table = (
            np.sign(relative_coords_table) * np.log2(np.abs(relative_coords_table) + 1.0) / np.log2(8)
        )
        self.register_buffer(
            "relative_coords_table",
            torch.tensor(relative_coords_table, dtype=torch.float32),
            persistent=True,
        )

        coords_h = np.arange(window_size[0])
        coords_w = np.arange(window_size[1])
        coords = np.stack(np.meshgrid(coords_h, coords_w, indexing="ij"), axis=0)
        coords_flatten = coords.reshape(coords.shape[0], -1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = np.transpose(relative_coords, (1, 2, 0))
        relative_coords[:, :, 0] += window_size[0] - 1
        relative_coords[:, :, 1] += window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * window_size[1] - 1
        relative_position_index = np.sum(relative_coords, axis=-1).astype(np.int32)
        self.register_buffer(
            "relative_position_index",
            torch.tensor(relative_position_index, dtype=torch.int32),
            persistent=True,
        )

    def forward(self) -> torch.Tensor:
        x = self.cpb_mlp0(self.relative_coords_table)
        x = F.relu(x)
        x = self.cpb_mlp2(x)
        x = x.reshape(-1, self.num_heads)
        index = self.relative_position_index.reshape(-1).long()
        relative_position_bias = x[index]
        relative_position_bias = relative_position_bias.reshape(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1,
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1)
        relative_position_bias = 16 * torch.sigmoid(relative_position_bias)
        return relative_position_bias.unsqueeze(0)


class WindowCosineAttention(nn.Module):
    def __init__(
        self,
        dim: Union[Tuple[int], int],
        window_size: Tuple[int, int],
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        pretrained_window_size: Tuple[int, int] = (0, 0),
    ) -> None:
        super().__init__()
        if isinstance(dim, tuple) and len(dim) == 1:
            dim = dim[0]
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads

        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones(num_heads, 1, 1)))
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.k_bias = nn.Parameter(torch.zeros(dim), requires_grad=False)
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.k_bias = None
            self.v_bias = None

        self.relative_position_bias = LogSpacedCPB(self.window_size, num_heads, pretrained_window_size)
        self.attn_drop = nn.Dropout(p=attn_drop)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.proj_drop = nn.Dropout(p=proj_drop)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b_, n, c = x.shape
        qkv = self.qkv(x)
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias, self.k_bias, self.v_bias))
            qkv = qkv + qkv_bias

        qkv = qkv.reshape(b_, n, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(dim=0)
        # Same order as the MindSpore cell: transpose K, then L2-normalize the last axis.
        k = k.transpose(-2, -1)
        q = F.normalize(q, p=2, dim=-1, eps=1e-12)
        k = F.normalize(k, p=2, dim=-1, eps=1e-12)
        attn = torch.matmul(q, k)

        logit_scale = torch.clamp(self.logit_scale, min=-1000.0, max=float(np.log(100.0)))
        attn = attn * torch.exp(logit_scale)
        attn = attn + self.relative_position_bias()

        if mask is not None:
            n_w = mask.shape[0]
            attn = attn.reshape(b_ // n_w, n_w, self.num_heads, n, n) + mask.reshape(1, n_w, 1, n, n)
            attn = attn.reshape(-1, self.num_heads, n, n)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = torch.matmul(attn, v).transpose(1, 2).reshape(b_, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=True)
        self.drop = nn.Dropout(p=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        input_resolution: Tuple[int, int],
        num_heads: int,
        window_size: int = 7,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        pretrained_window_size: int = 0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)

        self.attn = WindowCosineAttention(
            dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            pretrained_window_size=to_2tuple(pretrained_window_size),
        )
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=drop)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)

        if self.shift_size > 0:
            h, w = self.input_resolution
            img_mask = np.zeros((1, h, w, 1), dtype=np.float32)
            h_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            w_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            cnt = 0
            for hs in h_slices:
                for ws in w_slices:
                    img_mask[:, hs, ws, :] = cnt
                    cnt += 1
            mask_windows = window_partition(torch.from_numpy(img_mask), self.window_size)
            mask_windows = mask_windows.reshape(-1, self.window_size * self.window_size)
            attn_mask = mask_windows[:, None] - mask_windows[:, :, None]
            attn_mask = torch.where(attn_mask == 0, torch.zeros_like(attn_mask), torch.full_like(attn_mask, -100.0))
            self.register_buffer("attn_mask", attn_mask, persistent=True)
        else:
            self.attn_mask = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = self.input_resolution
        b, _, c = x.shape
        shortcut = x
        x = x.reshape(b, h, w, c)

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.reshape(-1, self.window_size * self.window_size, c)
        attn_windows = self.attn(x_windows, mask=self.attn_mask)
        attn_windows = attn_windows.reshape(-1, self.window_size, self.window_size, c)
        shifted_x = window_reverse(attn_windows, self.window_size, h, w)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        x = x.reshape(b, h * w, c)
        x = shortcut + self.drop_path(self.norm1(x))
        x = x + self.drop_path(self.norm2(self.mlp(x)))
        return x


class PatchMerging(nn.Module):
    def __init__(self, input_resolution: Tuple[int, int], dim: int) -> None:
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(2 * dim, eps=1e-5)
        self.h, self.w = input_resolution
        self.h_2, self.w_2 = self.h // 2, self.w // 2
        self.h2w2 = int(self.h * self.w // 4)
        self.dim_mul_4 = int(dim * 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = x.reshape(b, self.h_2, 2, self.w_2, 2, self.dim)
        x = x.permute(0, 1, 3, 4, 2, 5).reshape(b, self.h2w2, self.dim_mul_4)
        x = self.reduction(x)
        x = self.norm(x)
        return x


class BasicLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        input_resolution: Tuple[int, int],
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: Union[List[float], float] = 0.0,
        downsample: bool = False,
        pretrained_window_size: int = 0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    pretrained_window_size=pretrained_window_size,
                )
                for i in range(depth)
            ]
        )
        self.downsample = PatchMerging(input_resolution, dim=dim) if downsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class PatchEmbed(nn.Module):
    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 96,
        norm_layer: bool = True,
    ) -> None:
        super().__init__()
        image_size = to_2tuple(image_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [image_size[0] // patch_size[0], image_size[1] // patch_size[1]]
        self.image_size = image_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6) if norm_layer else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = self.proj(x).reshape(b, self.embed_dim, -1).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x


class SwinTransformerV2(nn.Module):
    """Swin Transformer V2 used by the DFGC-VRA training script.

    The competition network is built with ``embed_dim=192``, ``window_size=16``,
    ``depths=[2, 2, 18, 2]`` and ``num_heads=[6, 12, 24, 48]`` (SwinV2-Large).
    """

    def __init__(
        self,
        image_size: int = 256,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 1000,
        embed_dim: int = 96,
        depths: Optional[List[int]] = None,
        num_heads: Optional[List[int]] = None,
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        patch_norm: bool = True,
        pretrained_window_sizes: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        depths = [2, 2, 6, 2] if depths is None else list(depths)
        num_heads = [3, 6, 12, 24] if num_heads is None else list(num_heads)
        pretrained_window_sizes = [0, 0, 0, 0] if pretrained_window_sizes is None else list(pretrained_window_sizes)

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio

        self.patch_embed = PatchEmbed(
            image_size=image_size,
            patch_size=patch_size,
            in_chans=in_channels,
            embed_dim=embed_dim,
            norm_layer=patch_norm,
        )
        self.num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = np.linspace(0, drop_path_rate, sum(depths)).tolist()
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=int(embed_dim * 2**i_layer),
                input_resolution=(
                    patches_resolution[0] // (2**i_layer),
                    patches_resolution[1] // (2**i_layer),
                ),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                downsample=i_layer < self.num_layers - 1,
                pretrained_window_size=pretrained_window_sizes[i_layer],
            )
            self.layers.append(layer)

        self.norm = nn.LayerNorm(self.num_features, eps=1e-6)
        self.head = nn.Linear(self.num_features, self.num_classes)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, a=np.sqrt(5))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = self.pos_drop(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        x = x.transpose(1, 2).mean(dim=2)
        return x

    def forward_head(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        x = self.forward_head(x)
        return x


def _build(window_size, embed_dim, depths, num_heads, pretrained, num_classes, in_channels, checkpoint, kwargs):
    model = SwinTransformerV2(
        in_channels=in_channels,
        num_classes=num_classes,
        window_size=window_size,
        embed_dim=embed_dim,
        depths=depths,
        num_heads=num_heads,
        **kwargs,
    )
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
    elif pretrained:
        raise FileNotFoundError(
            "MindSpore pretrained URLs are not used. Pass checkpoint= to a converted .pth state_dict."
        )
    return model


def swinv2_tiny_window8(pretrained: bool = False, num_classes: int = 1000, in_channels: int = 3, checkpoint=None, **kwargs):
    return _build(8, 96, [2, 2, 6, 2], [3, 6, 12, 24], pretrained, num_classes, in_channels, checkpoint, kwargs)


def swinv2_tiny_window16(pretrained: bool = False, num_classes: int = 1000, in_channels: int = 3, checkpoint=None, **kwargs):
    return _build(16, 96, [2, 2, 6, 2], [3, 6, 12, 24], pretrained, num_classes, in_channels, checkpoint, kwargs)


def swinv2_small_window8(pretrained: bool = False, num_classes: int = 1000, in_channels: int = 3, checkpoint=None, **kwargs):
    return _build(8, 96, [2, 2, 18, 2], [3, 6, 12, 24], pretrained, num_classes, in_channels, checkpoint, kwargs)


def swinv2_small_window16(pretrained: bool = False, num_classes: int = 1000, in_channels: int = 3, checkpoint=None, **kwargs):
    return _build(16, 96, [2, 2, 18, 2], [3, 6, 12, 24], pretrained, num_classes, in_channels, checkpoint, kwargs)


def swinv2_base_window8(pretrained: bool = False, num_classes: int = 1000, in_channels: int = 3, checkpoint=None, **kwargs):
    return _build(8, 128, [2, 2, 18, 2], [4, 8, 16, 32], pretrained, num_classes, in_channels, checkpoint, kwargs)


def swinv2_base_window16(pretrained: bool = False, num_classes: int = 1000, in_channels: int = 3, checkpoint=None, **kwargs):
    return _build(16, 128, [2, 2, 18, 2], [4, 8, 16, 32], pretrained, num_classes, in_channels, checkpoint, kwargs)


def swinv2_large_window16(pretrained: bool = False, num_classes: int = 1, in_channels: int = 3, checkpoint=None, **kwargs):
    """Architecture used by train.py / test.py."""
    return _build(16, 192, [2, 2, 18, 2], [6, 12, 24, 48], pretrained, num_classes, in_channels, checkpoint, kwargs)
