import logging
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register
from mmseg.models.sam import ImageEncoderViT, MaskDecoder, TwoWayTransformer
from .sam3.build_sam3 import build_sam3_image_encoder_only

logger = logging.getLogger(__name__)
from .iou_loss import IOU
from typing import Any, Optional, Tuple





from torch.nn.init import trunc_normal_

def init_weights(layer):
    if type(layer) == nn.Conv2d:
        nn.init.normal_(layer.weight, mean=0.0, std=0.02)
        nn.init.constant_(layer.bias, 0.0)
    elif type(layer) == nn.Linear:
        nn.init.normal_(layer.weight, mean=0.0, std=0.02)
        nn.init.constant_(layer.bias, 0.0)
    elif type(layer) == nn.BatchNorm2d:
        # print(layer)
        nn.init.normal_(layer.weight, mean=1.0, std=0.02)
        nn.init.constant_(layer.bias, 0.0)

class BBCEWithLogitLoss(nn.Module):
    '''
    Balanced BCEWithLogitLoss
    '''
    def __init__(self):
        super(BBCEWithLogitLoss, self).__init__()

    def forward(self, pred, gt):
        eps = 1e-10
        count_pos = torch.sum(gt) + eps
        count_neg = torch.sum(1. - gt)
        ratio = count_neg / count_pos
        w_neg = count_pos / (count_pos + count_neg)

        bce1 = nn.BCEWithLogitsLoss(pos_weight=ratio)
        loss = w_neg * bce1(pred, gt)

        return loss

def _iou_loss(pred, target):
    pred = torch.sigmoid(pred)
    inter = (pred * target).sum(dim=(2, 3))
    union = (pred + target).sum(dim=(2, 3)) - inter
    iou = 1 - (inter / (union + 1e-6))

    return iou.mean()


def _boundary_band(mask, radius=3):
    mask = (mask > 0.5).float()
    k = int(radius) * 2 + 1
    dilated = F.max_pool2d(mask, kernel_size=k, stride=1, padding=int(radius))
    eroded = 1.0 - F.max_pool2d(1.0 - mask, kernel_size=k, stride=1, padding=int(radius))
    return (dilated - eroded).clamp(0.0, 1.0)


def _weighted_bce_with_logits(logits, target, weight):
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    return (loss * weight).sum() / (weight.sum() + 1e-6)


def _reliability_weighted_bce_iou_loss(logits, target, weight):
    """BCE+IoU with an explicit confidence weight, not a soft class target."""
    bce = _weighted_bce_with_logits(logits, target, weight)
    prob = torch.sigmoid(logits)
    dims = (2, 3)
    inter = (weight * prob * target).sum(dim=dims)
    union = (weight * (prob + target - prob * target)).sum(dim=dims)
    return bce + (1.0 - (inter + 1e-6) / (union + 1e-6)).mean()


def _scale_aware_pixel_weight(target, w_tiny=4.0, w_small=2.0, w_medium=1.0, w_large=1.0, w_bg=1.0):
    """Per-pixel weight based on local foreground density (proxy for component area).

    target: [B, 1, H, W] in {0, 1}.
    Buckets are decided by counting fg pixels in a 21x21 neighborhood:
      - n < 20    -> tiny
      - 20 <= n < 100 -> small
      - 100 <= n < 1000 -> medium
      - n >= 1000 -> large
    Background pixels get w_bg.
    Returns a weight map of the same shape as target.
    """
    fg = (target > 0.5).float()
    if fg.sum() == 0:
        return torch.full_like(target, w_bg)

    ksize = 21
    pad = ksize // 2
    kernel = torch.ones(1, 1, ksize, ksize, device=target.device, dtype=target.dtype)
    local_count = F.conv2d(fg, kernel, padding=pad)

    weight = torch.full_like(target, w_bg)
    is_fg = fg > 0.5
    tiny_mask = is_fg & (local_count < 20.0)
    small_mask = is_fg & (local_count >= 20.0) & (local_count < 100.0)
    medium_mask = is_fg & (local_count >= 100.0) & (local_count < 1000.0)
    large_mask = is_fg & (local_count >= 1000.0)

    weight = torch.where(tiny_mask, torch.full_like(weight, w_tiny), weight)
    weight = torch.where(small_mask, torch.full_like(weight, w_small), weight)
    weight = torch.where(medium_mask, torch.full_like(weight, w_medium), weight)
    weight = torch.where(large_mask, torch.full_like(weight, w_large), weight)
    return weight


def _scale_decoupled_component_masks(target, tiny_small_max_area=100):
    """Split binary target into tiny/small and medium/large components.

    The component area is measured at the tensor resolution passed in. This is
    intended for auxiliary heads: the 1/4 target is split at 1/4 resolution,
    and the 1/8 target is split at 1/8 resolution.
    """
    device = target.device
    dtype = target.dtype
    target_np = (target.detach() > 0.5).to(torch.uint8).cpu().numpy()
    tiny_small = np.zeros_like(target_np, dtype=np.float32)
    medium_large = np.zeros_like(target_np, dtype=np.float32)
    try:
        from scipy import ndimage
    except Exception:
        fg = (target > 0.5).float()
        return fg, torch.zeros_like(fg)

    structure = np.ones((3, 3), dtype=np.uint8)
    for b in range(target_np.shape[0]):
        labels, num = ndimage.label(target_np[b, 0], structure=structure)
        if num == 0:
            continue
        areas = np.bincount(labels.reshape(-1))
        for label_id in range(1, num + 1):
            component = labels == label_id
            if areas[label_id] <= tiny_small_max_area:
                tiny_small[b, 0][component] = 1.0
            else:
                medium_large[b, 0][component] = 1.0
    return (
        torch.from_numpy(tiny_small).to(device=device, dtype=dtype),
        torch.from_numpy(medium_large).to(device=device, dtype=dtype),
    )


def _masked_bce_iou_loss(logits, target, valid_mask, fg_weight=1.0):
    valid_mask = valid_mask.float()
    target = target.float()
    weight = valid_mask * (1.0 + max(float(fg_weight) - 1.0, 0.0) * target)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    loss = (bce * weight).sum() / (weight.sum() + 1e-6)
    if float((target * valid_mask).sum().detach().cpu()) <= 0.0:
        return loss
    prob = torch.sigmoid(logits) * valid_mask
    target_valid = target * valid_mask
    dims = (2, 3)
    inter = (prob * target_valid).sum(dim=dims)
    union = (prob + target_valid - prob * target_valid).sum(dim=dims)
    loss = loss + (1.0 - (inter + 1e-6) / (union + 1e-6)).mean()
    return loss


def _focal_loss_with_logits(logits, target, alpha=0.25, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    prob = torch.sigmoid(logits)
    pt = prob * target + (1.0 - prob) * (1.0 - target)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    return (alpha_t * (1.0 - pt).pow(gamma) * bce).mean()


def _tversky_loss(logits, target, alpha=0.3, beta=0.7, eps=1e-6):
    prob = torch.sigmoid(logits)
    dims = (2, 3)
    tp = (prob * target).sum(dim=dims)
    fp = (prob * (1.0 - target)).sum(dim=dims)
    fn = ((1.0 - prob) * target).sum(dim=dims)
    score = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    return (1.0 - score).mean()


def _lovasz_grad(gt_sorted):
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union.clamp_min(1e-6)
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def _lovasz_hinge_flat(logits, labels):
    if labels.numel() == 0:
        return logits.sum() * 0.0
    labels = labels.float()
    signs = 2.0 * labels - 1.0
    errors = 1.0 - logits * signs
    errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
    gt_sorted = labels[perm]
    grad = _lovasz_grad(gt_sorted)
    return torch.dot(F.relu(errors_sorted), grad.to(logits.device))


def _lovasz_hinge_loss(logits, target, per_image=True):
    logits = logits.squeeze(1)
    target = target.squeeze(1)
    if per_image:
        losses = []
        for logit, label in zip(logits, target):
            losses.append(_lovasz_hinge_flat(logit.reshape(-1), label.reshape(-1)))
        return torch.stack(losses).mean()
    return _lovasz_hinge_flat(logits.reshape(-1), target.reshape(-1))


def _focal_tversky_lovasz_loss(logits, target, focal_w=0.4, tversky_w=0.4, lovasz_w=0.2):
    return (
        focal_w * _focal_loss_with_logits(logits, target)
        + tversky_w * _tversky_loss(logits, target)
        + lovasz_w * _lovasz_hinge_loss(logits, target)
    )

class PositionEmbeddingRandom(nn.Module):
    """
    Positional encoding using random spatial frequencies.
    """

    def __init__(self, num_pos_feats: int = 64, scale: Optional[float] = None) -> None:
        super().__init__()
        if scale is None or scale <= 0.0:
            scale = 1.0
        self.register_buffer(
            "positional_encoding_gaussian_matrix",
            scale * torch.randn((2, num_pos_feats)),
        )

    def _pe_encoding(self, coords: torch.Tensor) -> torch.Tensor:
        """Positionally encode points that are normalized to [0,1]."""
        # assuming coords are in [0, 1]^2 square and have d_1 x ... x d_n x 2 shape
        coords = 2 * coords - 1
        coords = coords @ self.positional_encoding_gaussian_matrix
        coords = 2 * np.pi * coords
        # outputs d_1 x ... x d_n x C shape
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

    def forward(self, size: int) -> torch.Tensor:
        """Generate positional encoding for a grid of the specified size."""
        h, w = size, size
        device: Any = self.positional_encoding_gaussian_matrix.device
        grid = torch.ones((h, w), device=device, dtype=torch.float32)
        y_embed = grid.cumsum(dim=0) - 0.5
        x_embed = grid.cumsum(dim=1) - 0.5
        y_embed = y_embed / h
        x_embed = x_embed / w

        pe = self._pe_encoding(torch.stack([x_embed, y_embed], dim=-1))
        return pe.permute(2, 0, 1)  # C x H x W


def _local_prior_norm(channels):
    groups = 8 if channels % 8 == 0 else 4 if channels % 4 == 0 else 1
    return nn.GroupNorm(groups, channels)


class _LocalPriorConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, groups=1, dilation=1):
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=True,
            ),
            _local_prior_norm(out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class _LocalPriorDConvExpert(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        branch = max(out_channels // 4, 8)
        self.reduce = _LocalPriorConvBlock(in_channels, branch, kernel_size=1)
        self.conv3 = _LocalPriorConvBlock(branch, branch, kernel_size=3, groups=branch)
        self.conv5 = _LocalPriorConvBlock(branch, branch, kernel_size=5, groups=branch)
        self.conv7 = _LocalPriorConvBlock(branch, branch, kernel_size=7, groups=branch)
        self.out = _LocalPriorConvBlock(branch * 4, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.reduce(x)
        x1 = self.conv3(x)
        x2 = self.conv5(x + x1)
        x3 = self.conv7(x + x2)
        return self.out(torch.cat([x1, x2, x3, x], dim=1))


class _LocalPriorDilatedExpert(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        branch = max(out_channels // 4, 8)
        self.reduce = _LocalPriorConvBlock(in_channels, branch, kernel_size=1)
        self.conv3 = _LocalPriorConvBlock(branch, branch, kernel_size=3, dilation=3)
        self.conv5 = _LocalPriorConvBlock(branch, branch, kernel_size=3, dilation=5)
        self.conv7 = _LocalPriorConvBlock(branch, branch, kernel_size=3, dilation=7)
        self.out = _LocalPriorConvBlock(branch * 4, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.reduce(x)
        x1 = self.conv3(x)
        x2 = self.conv5(x + x1)
        x3 = self.conv7(x + x2)
        return self.out(torch.cat([x1, x2, x3, x], dim=1))


class _LocalPriorAsymExpert(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        branch = max(out_channels // 4, 8)
        self.reduce = _LocalPriorConvBlock(in_channels, branch, kernel_size=1)
        self.conv13 = nn.Sequential(
            nn.Conv2d(branch, branch, kernel_size=(1, 3), padding=(0, 1), bias=True),
            _local_prior_norm(branch),
            nn.GELU(),
            nn.Conv2d(branch, branch, kernel_size=(3, 1), padding=(1, 0), bias=True),
            _local_prior_norm(branch),
            nn.GELU(),
        )
        self.conv15 = nn.Sequential(
            nn.Conv2d(branch, branch, kernel_size=(1, 5), padding=(0, 2), bias=True),
            _local_prior_norm(branch),
            nn.GELU(),
            nn.Conv2d(branch, branch, kernel_size=(5, 1), padding=(2, 0), bias=True),
            _local_prior_norm(branch),
            nn.GELU(),
        )
        self.conv17 = nn.Sequential(
            nn.Conv2d(branch, branch, kernel_size=(1, 7), padding=(0, 3), bias=True),
            _local_prior_norm(branch),
            nn.GELU(),
            nn.Conv2d(branch, branch, kernel_size=(7, 1), padding=(3, 0), bias=True),
            _local_prior_norm(branch),
            nn.GELU(),
        )
        self.out = _LocalPriorConvBlock(branch * 4, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.reduce(x)
        x1 = self.conv13(x)
        x2 = self.conv15(x + x1)
        x3 = self.conv17(x + x2)
        return self.out(torch.cat([x1, x2, x3, x], dim=1))


class _LocalPriorFrequencyExpert(nn.Module):
    """Wavelet-inspired high-frequency expert without external dependencies."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        branch = max(out_channels // 4, 8)
        self.reduce = _LocalPriorConvBlock(in_channels, branch, kernel_size=1)
        self.conv3 = _LocalPriorConvBlock(branch, branch, kernel_size=3, groups=branch)
        self.conv5 = _LocalPriorConvBlock(branch, branch, kernel_size=5, groups=branch)
        self.conv7 = _LocalPriorConvBlock(branch, branch, kernel_size=7, groups=branch)
        self.out = _LocalPriorConvBlock(branch * 4, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.reduce(x)
        low = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        high = x - low
        x1 = self.conv3(high)
        x2 = self.conv5(high + x1)
        x3 = self.conv7(high + x2)
        return self.out(torch.cat([x1, x2, x3, x], dim=1))


class _LocalPriorMoE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.experts = nn.ModuleList([
            _LocalPriorDConvExpert(channels, channels),
            _LocalPriorDilatedExpert(channels, channels),
            _LocalPriorAsymExpert(channels, channels),
            _LocalPriorFrequencyExpert(channels, channels),
        ])
        self.gate = nn.Linear(channels, len(self.experts))
        self.last_gate_weights = None

    def forward(self, x):
        pooled = x.flatten(2).mean(dim=-1)
        weights = torch.softmax(self.gate(pooled), dim=1)
        self.last_gate_weights = weights.detach()
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
        return (weights[:, :, None, None, None] * expert_outputs).sum(dim=1)


class MuralLocalPriorAdapter(nn.Module):
    """LPMoE-inspired local branch with lightweight bi-directional fusion.

    The branch learns dynamic local mural priors from the input image, then
    interacts with SAM high-resolution features without touching the frozen
    image encoder internals.
    """

    def __init__(
        self,
        inplanes=64,
        feat_channels=(32, 64),
        scale=0.08,
        interaction_scale=0.04,
        max_levels=3,
    ):
        super().__init__()
        self.feat_channels = [int(ch) for ch in feat_channels]
        self.max_levels = int(max_levels)
        self.stem = nn.Sequential(
            _LocalPriorConvBlock(3, inplanes, kernel_size=3, stride=2),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.down_blocks = nn.ModuleList([
            _LocalPriorConvBlock(inplanes, inplanes, kernel_size=3, stride=2)
            for _ in range(max(self.max_levels - 1, 0))
        ])
        self.moe = _LocalPriorMoE(inplanes)
        self.local_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(inplanes, ch, kernel_size=1, bias=True),
                _local_prior_norm(ch),
                nn.GELU(),
            )
            for ch in self.feat_channels
        ])
        self.sam_to_local = nn.ModuleList([
            nn.Conv2d(ch, ch, kernel_size=1, bias=True)
            for ch in self.feat_channels
        ])
        self.local_refine_gate = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch * 2, ch, kernel_size=1, bias=True),
                nn.GELU(),
                nn.Conv2d(ch, ch, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
            for ch in self.feat_channels
        ])
        self.local_to_sam_gate = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch * 2, ch, kernel_size=1, bias=True),
                nn.GELU(),
                nn.Conv2d(ch, ch, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
            for ch in self.feat_channels
        ])
        self.level_scale = nn.Parameter(torch.full((len(self.feat_channels),), float(scale)))
        self.interaction_scale = nn.Parameter(torch.full((len(self.feat_channels),), float(interaction_scale)))
        self.last_gate_weights = None

    def forward(self, image, high_res_features, image_embed=None):
        if not high_res_features:
            return high_res_features, image_embed

        local_features = []
        x = self.stem(image)
        x = x + self.moe(x)
        local_features.append(x)
        for down in self.down_blocks:
            x = down(x)
            x = x + self.moe(x)
            local_features.append(x)
        self.last_gate_weights = self.moe.last_gate_weights

        fused = []
        for idx, feat in enumerate(high_res_features):
            if idx >= len(self.local_proj):
                fused.append(feat)
                continue
            local = local_features[min(idx, len(local_features) - 1)]
            local = self.local_proj[idx](local)
            local = F.interpolate(local, size=feat.shape[-2:], mode='bilinear', align_corners=False)
            local = local.to(device=feat.device, dtype=feat.dtype)

            sam_context = self.sam_to_local[idx](feat)
            refine_gate = self.local_refine_gate[idx](torch.cat([local, sam_context], dim=1))
            local = local + self.interaction_scale[idx] * refine_gate * sam_context

            gate = self.local_to_sam_gate[idx](torch.cat([feat, local], dim=1))
            fused.append(feat + self.level_scale[idx] * gate * local)
        return fused, image_embed


class _LocalPriorChannelMoE(nn.Module):
    """Channel-oriented adaptive scale enhancement from LPMoE, in conv form."""

    def __init__(self, channels):
        super().__init__()
        self.channel_conv = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)
        self.gate = nn.Linear(channels, 2)
        self.last_gate_weights = None

    def _attention(self, x):
        pooled = F.adaptive_avg_pool2d(x, 1) + F.adaptive_max_pool2d(x, 1)
        attn = self.channel_conv(pooled.squeeze(-1).transpose(-1, -2))
        attn = attn.transpose(-1, -2).unsqueeze(-1)
        return torch.sigmoid(attn)

    def forward(self, x):
        pooled = x.flatten(2).mean(dim=-1)
        weights = torch.softmax(self.gate(pooled), dim=1)
        self.last_gate_weights = weights.detach()
        attn = self._attention(x)
        channel_enhanced = x * attn
        reverse_enhanced = x * (1.0 - attn)
        return (
            weights[:, 0, None, None, None] * channel_enhanced
            + weights[:, 1, None, None, None] * reverse_enhanced
        )


class _LocalPriorConvFFN(nn.Module):
    def __init__(self, channels, ratio=0.5):
        super().__init__()
        hidden = max(16, int(channels * ratio))
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            _local_prior_norm(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=True),
            _local_prior_norm(hidden),
            nn.GELU(),
        )
        self.channel_moe = _LocalPriorChannelMoE(hidden)
        self.out = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)

    def forward(self, x):
        x = self.net(x)
        x = self.channel_moe(x)
        return self.out(x)


class _LocalPriorBiInteraction(nn.Module):
    """Aligned bidirectional interaction adapter approximating LPMoE Module2.

    Original LPMoE uses MSDeformAttn in both directions. For SAM3-Adapter we keep
    the same information flow, but use spatially aligned cosine gates so the
    module remains dependency-free and stable at high resolution.
    """

    def __init__(self, channels, main_scale=0.06, local_scale=0.04, ffn_ratio=0.5):
        super().__init__()
        self.main_norm = _local_prior_norm(channels)
        self.local_norm = _local_prior_norm(channels)
        self.main_to_local = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.local_to_main = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.local_gate = nn.Sequential(
            nn.Conv2d(channels * 2 + 1, channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.main_gate = nn.Sequential(
            nn.Conv2d(channels * 2 + 1, channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.local_ffn_norm = _local_prior_norm(channels)
        self.main_ffn_norm = _local_prior_norm(channels)
        self.local_ffn = _LocalPriorConvFFN(channels, ratio=ffn_ratio)
        self.main_ffn = _LocalPriorConvFFN(channels, ratio=ffn_ratio)
        self.local_scale = nn.Parameter(torch.full((1, channels, 1, 1), float(local_scale)))
        self.main_scale = nn.Parameter(torch.full((1, channels, 1, 1), float(main_scale)))
        self.local_ffn_scale = nn.Parameter(torch.full((1, channels, 1, 1), float(local_scale) * 0.5))
        self.main_ffn_scale = nn.Parameter(torch.full((1, channels, 1, 1), float(main_scale) * 0.5))

    @staticmethod
    def _cosine_map(a, b):
        a = F.normalize(a, dim=1, eps=1e-6)
        b = F.normalize(b, dim=1, eps=1e-6)
        return ((a * b).sum(dim=1, keepdim=True) + 1.0) * 0.5

    def forward(self, main, local):
        main_n = self.main_norm(main)
        local_n = self.local_norm(local)
        cosine = self._cosine_map(main_n, local_n)

        main_context = self.main_to_local(main_n)
        local_gate = self.local_gate(torch.cat([local_n, main_context, cosine], dim=1))
        local = local + self.local_scale * local_gate * main_context
        local = local + self.local_ffn_scale * self.local_ffn(self.local_ffn_norm(local))

        local_n = self.local_norm(local)
        cosine = self._cosine_map(main_n, local_n)
        local_context = self.local_to_main(local_n)
        main_gate = self.main_gate(torch.cat([main_n, local_context, cosine], dim=1))
        main = main + self.main_scale * main_gate * local_context
        main = main + self.main_ffn_scale * self.main_ffn(self.main_ffn_norm(main))
        return main, local


class MuralDeepLocalPriorAdapter(nn.Module):
    """Closer LPMoE reproduction for SAM3 high-res and image embeddings."""

    def __init__(
        self,
        inplanes=64,
        feat_channels=(32, 64),
        image_embed_channels=256,
        scale=0.06,
        interaction_scale=0.04,
        max_levels=4,
        ffn_ratio=0.5,
    ):
        super().__init__()
        self.level_channels = [int(ch) for ch in feat_channels] + [int(image_embed_channels)]
        self.max_levels = max(int(max_levels), len(self.level_channels))
        self.stem = nn.Sequential(
            _LocalPriorConvBlock(3, inplanes, kernel_size=3, stride=2),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.down_blocks = nn.ModuleList([
            _LocalPriorConvBlock(inplanes, inplanes, kernel_size=3, stride=2)
            for _ in range(max(self.max_levels - 1, 0))
        ])
        self.moe = _LocalPriorMoE(inplanes)
        self.level_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(inplanes, ch, kernel_size=1, bias=True),
                _local_prior_norm(ch),
                nn.GELU(),
            )
            for ch in self.level_channels
        ])
        self.level_embed = nn.ParameterList([
            nn.Parameter(torch.zeros(1, ch, 1, 1))
            for ch in self.level_channels
        ])
        self.interactions = nn.ModuleList([
            _LocalPriorBiInteraction(
                ch,
                main_scale=scale,
                local_scale=interaction_scale,
                ffn_ratio=ffn_ratio,
            )
            for ch in self.level_channels
        ])
        self.last_gate_weights = None

    def _local_pyramid(self, image):
        local_features = []
        gate_weights = []
        x = self.stem(image)
        x = x + self.moe(x)
        local_features.append(x)
        if self.moe.last_gate_weights is not None:
            gate_weights.append(self.moe.last_gate_weights)
        for down in self.down_blocks:
            x = down(x)
            x = x + self.moe(x)
            local_features.append(x)
            if self.moe.last_gate_weights is not None:
                gate_weights.append(self.moe.last_gate_weights)
        if gate_weights:
            self.last_gate_weights = torch.stack(gate_weights, dim=1).detach()
        else:
            self.last_gate_weights = None
        return local_features

    def forward(self, image, high_res_features, image_embed=None):
        if not high_res_features and image_embed is None:
            return high_res_features, image_embed

        local_features = self._local_pyramid(image)
        main_features = list(high_res_features)
        if image_embed is not None:
            main_features.append(image_embed)

        fused = []
        for idx, main in enumerate(main_features):
            if idx >= len(self.level_proj):
                fused.append(main)
                continue
            local = local_features[min(idx, len(local_features) - 1)]
            local = self.level_proj[idx](local)
            local = F.interpolate(local, size=main.shape[-2:], mode='bilinear', align_corners=False)
            local = local.to(device=main.device, dtype=main.dtype) + self.level_embed[idx].to(
                device=main.device,
                dtype=main.dtype,
            )
            main, _ = self.interactions[idx](main, local)
            fused.append(main)

        if image_embed is not None:
            return fused[:-1], fused[-1]
        return fused, image_embed


class ExpertPriorConstrainedAdapter(nn.Module):
    """Image-derived expert prior map with gated residual feature adaptation.

    The module turns mural-damage cues (edges, high-frequency change, local
    variance, and chromatic discontinuity) into a learnable prior map, then uses
    that map to constrain where residual feature adaptation is allowed.
    """

    def __init__(
        self,
        feat_channels=(32, 64),
        image_embed_channels=256,
        prior_hidden=16,
        adapter_hidden=32,
        scale=0.04,
        gate_floor=0.05,
    ):
        super().__init__()
        self.level_channels = [int(ch) for ch in feat_channels] + [int(image_embed_channels)]
        self.gate_floor = float(gate_floor)
        self.prior_head = nn.Sequential(
            nn.Conv2d(7, prior_hidden, kernel_size=3, padding=1, bias=True),
            _local_prior_norm(prior_hidden),
            nn.GELU(),
            nn.Conv2d(prior_hidden, prior_hidden, kernel_size=3, padding=1, bias=True),
            _local_prior_norm(prior_hidden),
            nn.GELU(),
            nn.Conv2d(prior_hidden, 1, kernel_size=1, bias=True),
        )
        self.residual_heads = nn.ModuleList()
        self.gate_heads = nn.ModuleList()
        for ch in self.level_channels:
            hidden = max(int(adapter_hidden), min(int(ch), 64))
            self.residual_heads.append(nn.Sequential(
                nn.Conv2d(int(ch) + 1, hidden, kernel_size=3, padding=1, bias=True),
                _local_prior_norm(hidden),
                nn.GELU(),
                nn.Conv2d(hidden, int(ch), kernel_size=3, padding=1, bias=True),
            ))
            self.gate_heads.append(nn.Sequential(
                nn.Conv2d(int(ch) + 1, hidden, kernel_size=3, padding=1, bias=True),
                _local_prior_norm(hidden),
                nn.GELU(),
                nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
            ))
        self.level_scale = nn.Parameter(torch.full((len(self.level_channels),), float(scale)))
        self.last_prior_logit = None
        self.last_prior_prob = None
        self.last_gate_penalty = None
        self.last_residual_penalty = None

    @staticmethod
    def _normalize_map(x):
        flat = x.flatten(2)
        x_min = flat.amin(dim=-1).view(x.shape[0], x.shape[1], 1, 1)
        x_max = flat.amax(dim=-1).view(x.shape[0], x.shape[1], 1, 1)
        return ((x - x_min) / (x_max - x_min + 1e-6)).clamp(0.0, 1.0)

    @staticmethod
    def _edge_map(image):
        gray = image.mean(dim=1, keepdim=True)
        dx = F.pad(torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1]), (0, 1, 0, 0))
        dy = F.pad(torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :]), (0, 0, 0, 1))
        return dx + dy

    def _expert_inputs(self, image):
        image_n = self._normalize_map(image.float())
        gray = image_n.mean(dim=1, keepdim=True)
        edge = self._normalize_map(self._edge_map(image_n))
        low = F.avg_pool2d(gray, kernel_size=7, stride=1, padding=3)
        high = self._normalize_map(torch.abs(gray - low))
        var = self._normalize_map(F.avg_pool2d((gray - low).pow(2), kernel_size=7, stride=1, padding=3))
        chroma = self._normalize_map(image_n.std(dim=1, keepdim=True, unbiased=False))
        return torch.cat([image_n, edge, high, var, chroma], dim=1)

    def _adapt_one(self, feat, prior_prob, level_idx):
        prior_s = F.interpolate(prior_prob, size=feat.shape[-2:], mode='bilinear', align_corners=False)
        prior_s = prior_s.to(device=feat.device, dtype=feat.dtype)
        adapt_in = torch.cat([feat, prior_s], dim=1)
        residual = self.residual_heads[level_idx](adapt_in)
        gate = torch.sigmoid(self.gate_heads[level_idx](adapt_in))
        prior_gate = self.gate_floor + (1.0 - self.gate_floor) * prior_s
        guided_gate = gate * prior_gate
        scale = self.level_scale[level_idx].to(device=feat.device, dtype=feat.dtype)
        out = feat + scale * guided_gate * residual
        bg = (1.0 - prior_s.detach()).clamp(0.0, 1.0)
        gate_penalty = (bg * guided_gate).mean()
        residual_penalty = (bg * (guided_gate * residual).abs()).mean()
        return out, gate_penalty, residual_penalty

    def forward(self, image, high_res_features, image_embed=None):
        if not high_res_features and image_embed is None:
            self.last_prior_logit = None
            self.last_prior_prob = None
            self.last_gate_penalty = None
            self.last_residual_penalty = None
            return high_res_features, image_embed

        prior_logit = self.prior_head(self._expert_inputs(image).to(device=image.device, dtype=image.dtype))
        prior_prob = torch.sigmoid(prior_logit)
        self.last_prior_logit = prior_logit
        self.last_prior_prob = prior_prob.detach()

        main_features = list(high_res_features)
        if image_embed is not None:
            main_features.append(image_embed)

        fused = []
        gate_penalties = []
        residual_penalties = []
        for idx, feat in enumerate(main_features):
            if idx >= len(self.residual_heads):
                fused.append(feat)
                continue
            out, gate_penalty, residual_penalty = self._adapt_one(feat, prior_prob, idx)
            fused.append(out)
            gate_penalties.append(gate_penalty)
            residual_penalties.append(residual_penalty)

        if gate_penalties:
            self.last_gate_penalty = torch.stack(gate_penalties).mean()
            self.last_residual_penalty = torch.stack(residual_penalties).mean()
        else:
            self.last_gate_penalty = None
            self.last_residual_penalty = None

        if image_embed is not None:
            return fused[:-1], fused[-1]
        return fused, image_embed


@register('sam')
class SAM(nn.Module):
    def __init__(self, inp_size=None, encoder_mode=None, loss=None,
        sam_mask_decoder_extra_args=None,
        use_high_res_features_in_sam=True,
        directly_add_no_mem_embed=True,
        iou_prediction_use_sigmoid=False,
        pred_obj_scores: bool = True,
        pred_obj_scores_mlp: bool = False,
        use_obj_ptrs_in_encoder=False,
        fixed_no_obj_ptr: bool = False,
        use_multimask_token_for_obj_ptr: bool = True,
        expert_prior: Optional[dict] = None,
                 ):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.embed_dim = encoder_mode['embed_dim']
        # self.image_encoder = ImageEncoder(
        #     trunk = Hiera(),
        #     neck = FpnNeck(),
        # )
        self.image_encoder = build_sam3_image_encoder_only()



        self._bb_feat_sizes = [
            (256, 256),
            (128, 128),
            (64, 64),
        ]
        self.prompt_embed_dim = encoder_mode['prompt_embed_dim']
        self.sam_mask_decoder_extra_args = sam_mask_decoder_extra_args
        self.use_high_res_features_in_sam = use_high_res_features_in_sam
        self.directly_add_no_mem_embed = directly_add_no_mem_embed
        self.num_feature_levels = 3 if use_high_res_features_in_sam else 1
        self.iou_prediction_use_sigmoid = iou_prediction_use_sigmoid
        self.pred_obj_scores = pred_obj_scores
        self.use_obj_ptrs_in_encoder = use_obj_ptrs_in_encoder
        self.pred_obj_scores_mlp = pred_obj_scores_mlp
        self.fixed_no_obj_ptr = fixed_no_obj_ptr
        self.use_multimask_token_for_obj_ptr = use_multimask_token_for_obj_ptr
        if self.fixed_no_obj_ptr:
            assert self.pred_obj_scores
            assert self.use_obj_ptrs_in_encoder
        if self.pred_obj_scores and self.use_obj_ptrs_in_encoder:
            self.no_obj_ptr = torch.nn.Parameter(torch.zeros(1, self.hidden_dim))
            trunc_normal_(self.no_obj_ptr, std=0.02)
        self.fixed_no_obj_ptr = fixed_no_obj_ptr
        if self.fixed_no_obj_ptr:
            assert self.pred_obj_scores
            assert self.use_obj_ptrs_in_encoder
        self.mask_decoder = MaskDecoder(
            num_multimask_outputs=1,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=self.prompt_embed_dim,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=self.prompt_embed_dim,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
            use_high_res_features=self.use_high_res_features_in_sam,
            iou_prediction_use_sigmoid=self.iou_prediction_use_sigmoid,
            pred_obj_scores=self.pred_obj_scores,
            pred_obj_scores_mlp=self.pred_obj_scores_mlp,
            use_multimask_token_for_obj_ptr=self.use_multimask_token_for_obj_ptr,
            **(self.sam_mask_decoder_extra_args or {}),
        )

        if 'evp' in encoder_mode['name']:
            for k, p in self.encoder.named_parameters():
                if "prompt" not in k and "mask_decoder" not in k and "prompt_encoder" not in k:
                    p.requires_grad = False



        self.loss_mode = loss
        if self.loss_mode == 'bce':
            self.criterionBCE = torch.nn.BCEWithLogitsLoss()

        elif self.loss_mode == 'bbce':
            self.criterionBCE = BBCEWithLogitLoss()

        elif self.loss_mode == 'iou':
            self.criterionBCE = torch.nn.BCEWithLogitsLoss()
            self.criterionIOU = IOU()

        elif self.loss_mode in ('ftl', 'focal_tversky_lovasz'):
            self.criterionBCE = torch.nn.BCEWithLogitsLoss()

        self.pe_layer = PositionEmbeddingRandom(encoder_mode['prompt_embed_dim'] // 2)
        self.inp_size = inp_size
        self.image_embedding_size = inp_size // encoder_mode['patch_size']
        self.no_mask_embed = nn.Embedding(1, encoder_mode['prompt_embed_dim'])
        self.expert_prior = expert_prior or {}

        reliability_cfg = self.expert_prior.get('pseudo_reliability_loss', {})
        self.use_encoded_pseudo_reliability = bool(reliability_cfg.get('enabled', False))
        self.pseudo_reliability_floor = float(reliability_cfg.get('floor', 0.20))
        self.pseudo_reliability_foreground_only = bool(reliability_cfg.get('foreground_only', False))
        self.pseudo_reliability_weight_iou = bool(reliability_cfg.get('weight_iou', True))

        sap_cfg = self.expert_prior.get('scale_aware_pixel_loss', {})
        self.use_scale_aware_pixel_loss = bool(sap_cfg.get('enabled', False))
        self.sap_w_tiny = float(sap_cfg.get('w_tiny', 4.0))
        self.sap_w_small = float(sap_cfg.get('w_small', 2.0))
        self.sap_w_medium = float(sap_cfg.get('w_medium', 1.0))
        self.sap_w_large = float(sap_cfg.get('w_large', 1.0))
        self.sap_w_bg = float(sap_cfg.get('w_bg', 1.0))
        ms_cfg = self.expert_prior.get('multi_scale_refine', {})
        self.use_multi_scale_refine = bool(ms_cfg.get('enabled', False))
        refine_channels = int(ms_cfg.get('channels', 16))
        if self.use_multi_scale_refine:
            self.refine_head = nn.Sequential(
                nn.Conv2d(1, refine_channels, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(refine_channels, refine_channels, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(refine_channels, 1, kernel_size=1),
            )
            self.refine_head.apply(init_weights)
        else:
            self.refine_head = None

        hdr_cfg = self.expert_prior.get('high_res_detail_refine', {})
        self.use_high_res_detail_refine = bool(hdr_cfg.get('enabled', False))
        self.detail_refine_use_edge = bool(hdr_cfg.get('use_edge', True))
        self.detail_refine_detach_coarse = bool(hdr_cfg.get('detach_coarse', False))
        self.detail_refine_max_alpha = float(hdr_cfg.get('max_alpha', 0.5))
        init_alpha = float(hdr_cfg.get('init_alpha', 0.1))
        init_alpha = min(max(init_alpha / max(self.detail_refine_max_alpha, 1e-6), 1e-4), 1.0 - 1e-4)
        detail_channels = int(hdr_cfg.get('channels', 24))
        detail_in_channels = 4 + (1 if self.detail_refine_use_edge else 0)
        if self.use_high_res_detail_refine:
            self.detail_refine_alpha_logit = nn.Parameter(
                torch.tensor(np.log(init_alpha / (1.0 - init_alpha)), dtype=torch.float32)
            )
            self.detail_refine_head = nn.Sequential(
                nn.Conv2d(detail_in_channels, detail_channels, kernel_size=3, padding=1),
                nn.GroupNorm(4, detail_channels),
                nn.GELU(),
                nn.Conv2d(detail_channels, detail_channels, kernel_size=3, padding=1),
                nn.GroupNorm(4, detail_channels),
                nn.GELU(),
                nn.Conv2d(detail_channels, 1, kernel_size=1),
            )
            self.detail_refine_head.apply(init_weights)
            nn.init.zeros_(self.detail_refine_head[-1].weight)
            nn.init.zeros_(self.detail_refine_head[-1].bias)
        else:
            self.detail_refine_alpha_logit = None
            self.detail_refine_head = None

        vp_cfg = self.expert_prior.get('visual_damage_prior', {})
        self.use_visual_damage_prior = bool(vp_cfg.get('enabled', False))
        self.visual_prior_scale = float(vp_cfg.get('scale', 1.0))
        self.visual_prior_mode = str(vp_cfg.get('mode', 'single'))
        self.visual_prior_channels = int(vp_cfg.get('in_channels', 1))
        visual_hidden = int(vp_cfg.get('hidden_channels', 64))
        sg_cfg = self.expert_prior.get('support_guided_prototype', {})
        self.use_support_guided_prototype = bool(sg_cfg.get('enabled', False))
        self.support_proto_temperature = float(sg_cfg.get('temperature', 0.15))
        self.support_proto_combine = str(sg_cfg.get('combine', 'max')).lower()
        self.support_proto_prior_weight = float(sg_cfg.get('prior_weight', 0.5))
        self.support_proto_support_weight = float(sg_cfg.get('support_weight', 1.0))
        self.current_support_prior = None
        ag_cfg = self.expert_prior.get('adaptive_prior_gate', {})
        self.use_adaptive_prior_gate = bool(ag_cfg.get('enabled', False))
        self.adaptive_gate_min_visual = float(ag_cfg.get('min_visual', 0.15))
        self.adaptive_gate_max_visual = float(ag_cfg.get('max_visual', 1.0))
        self.adaptive_gate_min_morph = float(ag_cfg.get('min_morph', 0.15))
        gate_hidden = int(ag_cfg.get('hidden_channels', 64))
        gate_init_bias = float(ag_cfg.get('init_bias', 0.0))
        self.current_visual_prior_gate = None
        self.current_morph_prior_gate = None

        udp_cfg = self.expert_prior.get('unified_damage_prior', {})
        self.use_unified_damage_prior = bool(udp_cfg.get('enabled', False))
        self.unified_visual_scale = float(udp_cfg.get('visual_scale', 1.0))
        self.unified_morph_scale = float(udp_cfg.get('morph_scale', 1.0))
        self.unified_gate_temperature = float(udp_cfg.get('temperature', 1.0))
        self.unified_competition_weight = float(udp_cfg.get('competition_weight', 0.0))
        unified_hidden = int(udp_cfg.get('hidden_channels', 64))
        self.current_unified_gate_competition = None
        self.current_unified_visual_gate = None
        self.current_unified_morph_gate = None

        sr_cfg = self.expert_prior.get('safe_residual_prior', {})
        self.use_safe_residual_prior = bool(sr_cfg.get('enabled', False))
        self.safe_residual_l1_weight = float(sr_cfg.get('l1_weight', 0.0))
        self.safe_residual_max_visual = float(sr_cfg.get('max_visual', 1.0))
        self.safe_residual_max_morph = float(sr_cfg.get('max_morph', 1.0))
        self.safe_residual_visual_enabled = bool(sr_cfg.get('visual', True))
        self.safe_residual_morph_enabled = bool(sr_cfg.get('morph', True))
        safe_init_visual = float(sr_cfg.get('init_visual', 0.02))
        safe_init_morph = float(sr_cfg.get('init_morph', 0.02))
        safe_hidden = int(sr_cfg.get('hidden_channels', 64))
        self.current_safe_visual_alpha = None
        self.current_safe_morph_alpha = None

        if self.use_visual_damage_prior:
            self.visual_prior_encoder = nn.Sequential(
                nn.Conv2d(self.visual_prior_channels, visual_hidden, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(visual_hidden, visual_hidden, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(visual_hidden, self.prompt_embed_dim, kernel_size=1),
            )
            if self.visual_prior_mode == 'gated_multi':
                self.visual_prior_channel_gate = nn.Parameter(torch.zeros(1, self.visual_prior_channels, 1, 1))
                self.visual_prior_spatial_gate = nn.Sequential(
                    nn.Conv2d(self.visual_prior_channels, visual_hidden, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(visual_hidden, 1, kernel_size=1),
                    nn.Sigmoid(),
                )
                self.visual_prior_spatial_gate.apply(init_weights)
            else:
                self.visual_prior_channel_gate = None
                self.visual_prior_spatial_gate = None
            self.visual_prior_encoder.apply(init_weights)
        else:
            self.visual_prior_encoder = None
            self.visual_prior_channel_gate = None
            self.visual_prior_spatial_gate = None

        if self.use_unified_damage_prior or self.use_safe_residual_prior:
            morph_hidden = unified_hidden if self.use_unified_damage_prior else safe_hidden
            self.morph_prior_encoder = nn.Sequential(
                nn.Conv2d(1, morph_hidden, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(morph_hidden, morph_hidden, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(morph_hidden, self.prompt_embed_dim, kernel_size=1),
            )
            self.morph_prior_encoder.apply(init_weights)
        else:
            self.morph_prior_encoder = None

        if self.use_unified_damage_prior:
            self.unified_prior_gate = nn.Sequential(
                nn.Conv2d(self.prompt_embed_dim * 3, unified_hidden, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(unified_hidden, 2, kernel_size=1),
            )
            self.unified_prior_gate.apply(init_weights)
        else:
            self.unified_prior_gate = None

        if self.use_safe_residual_prior:
            def _safe_logit(value):
                value = min(max(value, 1e-4), 1.0 - 1e-4)
                return float(np.log(value / (1.0 - value)))
            self.safe_visual_logit = nn.Parameter(torch.tensor(_safe_logit(safe_init_visual), dtype=torch.float32))
            self.safe_morph_logit = nn.Parameter(torch.tensor(_safe_logit(safe_init_morph), dtype=torch.float32))
        else:
            self.safe_visual_logit = None
            self.safe_morph_logit = None

        if self.use_adaptive_prior_gate:
            self.adaptive_prior_gate = nn.Sequential(
                nn.Linear(self.prompt_embed_dim, gate_hidden),
                nn.GELU(),
                nn.Linear(gate_hidden, 1),
            )
            self.adaptive_prior_gate.apply(init_weights)
            nn.init.constant_(self.adaptive_prior_gate[-1].bias, gate_init_bias)
        else:
            self.adaptive_prior_gate = None

        aux_cfg = self.expert_prior.get('aux_multiscale_supervision', {})
        self.use_aux_multiscale_supervision = bool(aux_cfg.get('enabled', False))
        self.aux_multiscale_weights = aux_cfg.get('weights', [0.05, 0.03])
        self.aux_multiscale_schedule = bool(aux_cfg.get('schedule_enabled', False))
        self.aux_multiscale_weights_start = aux_cfg.get('weights_start', self.aux_multiscale_weights)
        self.aux_multiscale_weights_end = aux_cfg.get('weights_end', self.aux_multiscale_weights)
        self.aux_boundary_weight = float(aux_cfg.get('boundary_weight', 0.0))
        self.aux_boundary_radius = int(aux_cfg.get('boundary_radius', 2))
        self.aux_boundary_indices = [int(i) for i in aux_cfg.get('boundary_indices', [0])]
        self.use_aux_half_scale = bool(aux_cfg.get('half_scale_enabled', False))
        self.aux_half_weight = float(aux_cfg.get('half_weight', 0.04))
        self.aux_shared_head = bool(aux_cfg.get('shared_head', False))
        sd_aux_cfg = aux_cfg.get('scale_decoupled', {})
        self.aux_scale_decoupled = bool(sd_aux_cfg.get('enabled', False))
        self.aux_scale_mode = str(sd_aux_cfg.get('mode', 'hard')).lower()
        self.aux_scale_tiny_small_max_area = int(sd_aux_cfg.get('tiny_small_max_area', 100))
        self.aux_scale_fg_weight = float(sd_aux_cfg.get('fg_weight', 2.0))
        self.aux_scale_bonus_weight = float(sd_aux_cfg.get('bonus_weight', 0.5))
        self.aux_scale_consistency_weight = float(sd_aux_cfg.get('consistency_weight', 0.0))
        self.current_epoch = 1
        self.epoch_max = 1
        self.aux_multiscale_logits = []
        self.aux_half_scale_logit = None
        if self.use_aux_multiscale_supervision:
            aux_channels = aux_cfg.get('channels', [self.prompt_embed_dim // 8, self.prompt_embed_dim // 4])
            if self.aux_shared_head:
                shared_ch = int(aux_cfg.get('shared_channels', 32))
                self.aux_multiscale_adapters = nn.ModuleList([
                    nn.Sequential(nn.Conv2d(int(ch), shared_ch, kernel_size=1), nn.GELU())
                    for ch in aux_channels
                ])
                self.aux_multiscale_head_shared = nn.Sequential(
                    nn.Conv2d(shared_ch, 16, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(16, 1, kernel_size=1),
                )
                self.aux_multiscale_adapters.apply(init_weights)
                self.aux_multiscale_head_shared.apply(init_weights)
                self.aux_multiscale_heads = None
            else:
                self.aux_multiscale_adapters = None
                self.aux_multiscale_head_shared = None
                self.aux_multiscale_heads = nn.ModuleList([
                    nn.Sequential(
                        nn.Conv2d(int(ch), 16, kernel_size=3, padding=1),
                        nn.GELU(),
                        nn.Conv2d(16, 1, kernel_size=1),
                    )
                    for ch in aux_channels
                ])
                self.aux_multiscale_heads.apply(init_weights)
            if self.use_aux_half_scale:
                self.aux_half_scale_head = nn.Sequential(
                    nn.Conv2d(int(aux_channels[0]), 16, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(16, 1, kernel_size=1),
                )
                self.aux_half_scale_head.apply(init_weights)
            else:
                self.aux_half_scale_head = None
        else:
            self.aux_multiscale_heads = None
            self.aux_multiscale_adapters = None
            self.aux_multiscale_head_shared = None
            self.aux_half_scale_head = None

        dp_cfg = self.expert_prior.get('damage_prototype', {})
        self.use_damage_prototype = bool(dp_cfg.get('enabled', False))
        self.damage_proto_weight = float(dp_cfg.get('weight', 0.05))
        self.damage_proto_temperature = float(dp_cfg.get('temperature', 0.2))
        self.damage_proto_momentum = float(dp_cfg.get('momentum', 0.9))
        self.damage_proto_min_pixels = int(dp_cfg.get('min_pixels', 4))
        self.damage_proto_update = bool(dp_cfg.get('update', True))
        self.damage_proto_bg_ratio = float(dp_cfg.get('bg_ratio', 1.0))
        self.damage_proto_mode = str(dp_cfg.get('mode', 'global'))
        self.damage_proto_density_kernel = int(dp_cfg.get('density_kernel', 5))
        self.damage_proto_density_threshold = float(dp_cfg.get('density_threshold', 0.35))
        if self.use_damage_prototype:
            self.register_buffer('damage_prototype', torch.zeros(1, self.prompt_embed_dim))
            self.register_buffer('background_prototype', torch.zeros(1, self.prompt_embed_dim))
            self.register_buffer('damage_prototype_initialized', torch.zeros(1))
            if self.damage_proto_mode == 'morphology':
                self.register_buffer('damage_small_prototype', torch.zeros(1, self.prompt_embed_dim))
                self.register_buffer('damage_large_prototype', torch.zeros(1, self.prompt_embed_dim))
                self.register_buffer('damage_morph_prototype_initialized', torch.zeros(1))


        pgff_cfg = self.expert_prior.get('prior_guided_feature_fusion', {})
        self.use_pgff = bool(pgff_cfg.get('enabled', False))
        self.pgff_in_channels = int(pgff_cfg.get('in_channels', 5))
        self.pgff_scale = float(pgff_cfg.get('scale', 0.25))
        self.pgff_channels = [int(x) for x in pgff_cfg.get('feat_channels', [32, 64])]
        if self.use_pgff:
            self.pgff_prior_proj = nn.ModuleList()
            self.pgff_gate_proj = nn.ModuleList()
            for ch in self.pgff_channels:
                self.pgff_prior_proj.append(nn.Sequential(
                    nn.Conv2d(self.pgff_in_channels, max(16, ch), kernel_size=3, padding=1),
                    nn.GroupNorm(4 if max(16, ch) % 4 == 0 else 1, max(16, ch)),
                    nn.GELU(),
                    nn.Conv2d(max(16, ch), ch, kernel_size=3, padding=1),
                ))
                self.pgff_gate_proj.append(nn.Sequential(
                    nn.Conv2d(ch * 2, ch, kernel_size=1),
                    nn.GELU(),
                    nn.Conv2d(ch, ch, kernel_size=1),
                    nn.Sigmoid(),
                ))
            self.pgff_prior_proj.apply(init_weights)
            self.pgff_gate_proj.apply(init_weights)

        lp_cfg = self.expert_prior.get('local_prior_adapter', {})
        self.use_local_prior_adapter = bool(lp_cfg.get('enabled', False))
        self.current_local_prior_gate_weights = None
        if self.use_local_prior_adapter:
            lp_mode = str(lp_cfg.get('mode', 'lite')).lower()
            if lp_mode in ('deep', 'module2', 'lpmoe_deep'):
                self.local_prior_adapter = MuralDeepLocalPriorAdapter(
                    inplanes=int(lp_cfg.get('inplanes', 64)),
                    feat_channels=[int(x) for x in lp_cfg.get('feat_channels', [32, 64])],
                    image_embed_channels=int(lp_cfg.get('image_embed_channels', self.prompt_embed_dim)),
                    scale=float(lp_cfg.get('scale', 0.06)),
                    interaction_scale=float(lp_cfg.get('interaction_scale', 0.04)),
                    max_levels=int(lp_cfg.get('max_levels', 4)),
                    ffn_ratio=float(lp_cfg.get('ffn_ratio', 0.5)),
                )
            else:
                self.local_prior_adapter = MuralLocalPriorAdapter(
                    inplanes=int(lp_cfg.get('inplanes', 64)),
                    feat_channels=[int(x) for x in lp_cfg.get('feat_channels', [32, 64])],
                    scale=float(lp_cfg.get('scale', 0.08)),
                    interaction_scale=float(lp_cfg.get('interaction_scale', 0.04)),
                    max_levels=int(lp_cfg.get('max_levels', 3)),
                )
            self.local_prior_adapter.apply(init_weights)
        else:
            self.local_prior_adapter = None

        epc_cfg = self.expert_prior.get('expert_prior_constrained_adapter', {})
        self.use_expert_prior_constrained_adapter = bool(epc_cfg.get('enabled', False))
        self.epc_prior_loss_weight = float(epc_cfg.get('prior_loss_weight', 0.05))
        self.epc_boundary_loss_weight = float(epc_cfg.get('boundary_loss_weight', 0.02))
        self.epc_boundary_radius = int(epc_cfg.get('boundary_radius', 2))
        self.epc_gate_loss_weight = float(epc_cfg.get('gate_loss_weight', 0.01))
        self.epc_residual_loss_weight = float(epc_cfg.get('residual_loss_weight', 0.01))
        if self.use_expert_prior_constrained_adapter:
            self.expert_prior_constrained_adapter = ExpertPriorConstrainedAdapter(
                feat_channels=[int(x) for x in epc_cfg.get('feat_channels', [32, 64])],
                image_embed_channels=int(epc_cfg.get('image_embed_channels', self.prompt_embed_dim)),
                prior_hidden=int(epc_cfg.get('prior_hidden_channels', 16)),
                adapter_hidden=int(epc_cfg.get('adapter_hidden_channels', 32)),
                scale=float(epc_cfg.get('scale', 0.04)),
                gate_floor=float(epc_cfg.get('gate_floor', 0.05)),
            )
            self.expert_prior_constrained_adapter.apply(init_weights)
            nn.init.zeros_(self.expert_prior_constrained_adapter.prior_head[-1].weight)
            nn.init.constant_(self.expert_prior_constrained_adapter.prior_head[-1].bias, -2.0)
        else:
            self.expert_prior_constrained_adapter = None

        hq_cfg = self.expert_prior.get('hq_feature_refine', {})
        self.use_hq_feature_refine = bool(hq_cfg.get('enabled', False))
        self.hq_refine_scale = float(hq_cfg.get('scale', 0.2))
        self.hq_refine_channels = [int(x) for x in hq_cfg.get('feat_channels', [32, 64])]
        hq_hidden = int(hq_cfg.get('hidden_channels', 32))
        if self.use_hq_feature_refine:
            self.hq_feature_proj = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(ch, hq_hidden, kernel_size=1),
                    nn.GroupNorm(4 if hq_hidden % 4 == 0 else 1, hq_hidden),
                    nn.GELU(),
                )
                for ch in self.hq_refine_channels
            ])
            self.hq_refine_head = nn.Sequential(
                nn.Conv2d(1 + hq_hidden * len(self.hq_refine_channels), hq_hidden, kernel_size=3, padding=1),
                nn.GroupNorm(4 if hq_hidden % 4 == 0 else 1, hq_hidden),
                nn.GELU(),
                nn.Conv2d(hq_hidden, 1, kernel_size=1),
            )
            self.hq_feature_proj.apply(init_weights)
            self.hq_refine_head.apply(init_weights)
            nn.init.zeros_(self.hq_refine_head[-1].weight)
            nn.init.zeros_(self.hq_refine_head[-1].bias)

        dd_cfg = self.expert_prior.get('detail_preserving_decoder', {})
        self.use_detail_preserving_decoder = bool(dd_cfg.get('enabled', False))
        self.detail_decoder_scale = float(dd_cfg.get('scale', 0.25))
        self.detail_decoder_use_edge = bool(dd_cfg.get('use_edge', True))
        self.detail_decoder_use_rgb = bool(dd_cfg.get('use_rgb', False))
        self.detail_decoder_detach_coarse = bool(dd_cfg.get('detach_coarse', False))
        self.detail_decoder_zero_init = bool(dd_cfg.get('zero_init', False))
        self.detail_decoder_feat_channels = [int(x) for x in dd_cfg.get('feat_channels', [32, 64])]
        dd_hidden = int(dd_cfg.get('hidden_channels', 48))
        if self.use_detail_preserving_decoder:
            self.detail_decoder_proj = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(ch, dd_hidden, kernel_size=1),
                    nn.GroupNorm(4 if dd_hidden % 4 == 0 else 1, dd_hidden),
                    nn.GELU(),
                )
                for ch in self.detail_decoder_feat_channels
            ])
            detail_decoder_in = 1 + dd_hidden * len(self.detail_decoder_feat_channels)
            detail_decoder_in += 1 if self.detail_decoder_use_edge else 0
            detail_decoder_in += 3 if self.detail_decoder_use_rgb else 0
            self.detail_decoder_head = nn.Sequential(
                nn.Conv2d(detail_decoder_in, dd_hidden, kernel_size=3, padding=1),
                nn.GroupNorm(4 if dd_hidden % 4 == 0 else 1, dd_hidden),
                nn.GELU(),
                nn.Conv2d(dd_hidden, dd_hidden, kernel_size=3, padding=1),
                nn.GroupNorm(4 if dd_hidden % 4 == 0 else 1, dd_hidden),
                nn.GELU(),
                nn.Conv2d(dd_hidden, max(dd_hidden // 2, 8), kernel_size=3, padding=1),
                nn.GroupNorm(4 if max(dd_hidden // 2, 8) % 4 == 0 else 1, max(dd_hidden // 2, 8)),
                nn.GELU(),
                nn.Conv2d(max(dd_hidden // 2, 8), 1, kernel_size=1),
            )
            self.detail_decoder_proj.apply(init_weights)
            self.detail_decoder_head.apply(init_weights)
            if self.detail_decoder_zero_init:
                nn.init.zeros_(self.detail_decoder_head[-1].weight)
                nn.init.zeros_(self.detail_decoder_head[-1].bias)
        else:
            self.detail_decoder_proj = None
            self.detail_decoder_head = None



    def apply_prior_guided_feature_fusion(self, high_res_features, prior_map):
        if (not self.use_pgff) or prior_map is None:
            return high_res_features
        prior_map = prior_map.to(high_res_features[0].device).float()
        if prior_map.dim() == 3:
            prior_map = prior_map.unsqueeze(1)
        if prior_map.shape[1] != self.pgff_in_channels:
            if prior_map.shape[1] == 1 and self.pgff_in_channels > 1:
                prior_map = prior_map.repeat(1, self.pgff_in_channels, 1, 1)
            else:
                prior_map = prior_map[:, :self.pgff_in_channels]
        fused = []
        for feat, prior_proj, gate_proj in zip(high_res_features, self.pgff_prior_proj, self.pgff_gate_proj):
            prior_s = F.interpolate(prior_map, size=feat.shape[-2:], mode='bilinear', align_corners=False)
            prior_feat = prior_proj(prior_s)
            gate = gate_proj(torch.cat([feat, prior_feat], dim=1))
            fused.append(feat + self.pgff_scale * gate * prior_feat)
        return fused

    def apply_local_prior_adapter(self, high_res_features, image, image_embed=None):
        if self.local_prior_adapter is None or not high_res_features:
            self.current_local_prior_gate_weights = None
            return high_res_features, image_embed
        image = image.to(device=high_res_features[0].device, dtype=high_res_features[0].dtype)
        fused, image_embed = self.local_prior_adapter(image, high_res_features, image_embed=image_embed)
        self.current_local_prior_gate_weights = self.local_prior_adapter.last_gate_weights
        return fused, image_embed

    def apply_expert_prior_constrained_adapter(self, high_res_features, image_embed, image):
        if self.expert_prior_constrained_adapter is None or not high_res_features:
            return high_res_features, image_embed
        image = image.to(device=high_res_features[0].device, dtype=high_res_features[0].dtype)
        return self.expert_prior_constrained_adapter(image, high_res_features, image_embed=image_embed)

    def apply_hq_feature_refine(self, logits, high_res_features):
        if not self.use_hq_feature_refine:
            return logits
        details = [logits]
        for feat, proj in zip(high_res_features, self.hq_feature_proj):
            details.append(F.interpolate(proj(feat), size=logits.shape[-2:], mode='bilinear', align_corners=False))
        residual = self.hq_refine_head(torch.cat(details, dim=1))
        return logits + self.hq_refine_scale * residual


    def apply_detail_preserving_decoder(self, logits, high_res_features, image):
        if not self.use_detail_preserving_decoder:
            return logits
        if not high_res_features:
            return logits
        base_size = high_res_features[0].shape[-2:]
        coarse_logits = logits.detach() if self.detail_decoder_detach_coarse else logits
        detail_parts = [
            F.interpolate(coarse_logits, size=base_size, mode='bilinear', align_corners=False)
        ]
        for feat, proj in zip(high_res_features, self.detail_decoder_proj):
            detail_parts.append(F.interpolate(proj(feat), size=base_size, mode='bilinear', align_corners=False))
        if self.detail_decoder_use_edge:
            detail_parts.append(F.interpolate(self.image_edge_map(image), size=base_size, mode='bilinear', align_corners=False))
        if self.detail_decoder_use_rgb:
            detail_parts.append(F.interpolate(image.to(dtype=logits.dtype), size=base_size, mode='bilinear', align_corners=False))
        residual = self.detail_decoder_head(torch.cat(detail_parts, dim=1))
        residual = F.interpolate(residual, size=logits.shape[-2:], mode='bilinear', align_corners=False)
        return logits + self.detail_decoder_scale * residual

    def set_input(self, input, gt_mask):
        self.input = input.to(self.device)
        self.gt_mask = gt_mask.to(self.device)

    def get_dense_pe(self) -> torch.Tensor:
        """
        Returns the positional encoding used to encode point prompts,
        applied to a dense set of points the shape of the image encoding.

        Returns:
          torch.Tensor: Positional encoding with shape
            1x(embed_dim)x(embedding_h)x(embedding_w)
        """
        return self.pe_layer(self.image_embedding_size).unsqueeze(0)


    def forward(self, input, gt_mask=None, prior_map=None, support_input=None, support_mask=None):
        # bs = 2
         # 1. 接收数据
        self.input = input.to(self.device)
        if gt_mask is not None:
            self.gt_mask = gt_mask.to(self.device)
            
        bs = self.input.shape[0]

        # bs = self.input.shape[0]
        # Embed prompts
        sparse_embeddings = torch.empty((bs, 0, self.prompt_embed_dim), device=self.input.device)
        dense_embeddings = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
            bs, -1, self.image_embedding_size, self.image_embedding_size
        )

        self.features = self.image_encoder(self.input)
        if self.use_high_res_features_in_sam:
            # precompute projected level 0 and level 1 features in SAM decoder
            # to avoid running it again on every SAM click
            self.features["backbone_fpn"][0] = self.mask_decoder.conv_s0(
                self.features["backbone_fpn"][0]
            )
            self.features["backbone_fpn"][1] = self.mask_decoder.conv_s1(
                self.features["backbone_fpn"][1]
            )
        self.features = self.features.copy()
        assert len(self.features["backbone_fpn"]) == len(self.features["vision_pos_enc"])
        assert len(self.features["backbone_fpn"]) >= self.num_feature_levels

        feature_maps = self.features["backbone_fpn"][-self.num_feature_levels :]
        vision_pos_embeds = self.features["vision_pos_enc"][-self.num_feature_levels :]

        feat_sizes = [(x.shape[-2], x.shape[-1]) for x in vision_pos_embeds]
        # flatten NxCxHxW to HWxNxC
        vision_feats = [x.flatten(2).permute(2, 0, 1) for x in feature_maps]
        # vision_pos_embeds = [x.flatten(2).permute(2, 0, 1) for x in vision_pos_embeds]

        # _, vision_feats, _, _ = self.features, vision_feats, vision_pos_embeds, feat_sizes

        if self.directly_add_no_mem_embed:
            # vision_feats[-1] = vision_feats[-1] + torch.nn.Parameter(torch.zeros(1, 1, 256).to('cuda'))
            vision_feats[-1] = vision_feats[-1] + torch.zeros(1, 1, 256, device=self.device)

        # feats = [
        #     feat.permute(1, 2, 0).view(2, -1, *feat_size)
        #     for feat, feat_size in zip(vision_feats[::-1], self._bb_feat_sizes[::-1])
        # ][::-1]
        feats = [feat.permute(1, 2, 0).view(bs, -1, *feat_size) # 显式使用 bs 而不是 2
                    for feat, feat_size in zip(vision_feats[::-1], feat_sizes[::-1])
                ][::-1]

        self._features = {"image_embed": feats[-1], "high_res_feats": feats[:-1]}
        # high_res_features = [
        #     feat_level[-1].unsqueeze(0)
        #     for feat_level in self._features["high_res_feats"]
        # ]
        high_res_features = self._features["high_res_feats"]
        high_res_features = self.apply_prior_guided_feature_fusion(high_res_features, prior_map)
        image_embed = self._features["image_embed"]
        high_res_features, image_embed = self.apply_expert_prior_constrained_adapter(
            high_res_features,
            image_embed,
            self.input,
        )
        high_res_features, image_embed = self.apply_local_prior_adapter(high_res_features, self.input, image_embed)
        self.aux_multiscale_logits = self.compute_aux_multiscale_logits(high_res_features)

        H_feat, W_feat = image_embed.shape[-2], image_embed.shape[-1]
        support_prior = self.build_support_guided_prior(
            image_embed,
            support_input=support_input,
            support_mask=support_mask,
        )
        dense_prior_map = self.merge_support_prior(prior_map, support_prior)

        # 1. 准备 Sparse Embeddings (空)
        sparse_embeddings = torch.empty((bs, 0, self.prompt_embed_dim), device=self.input.device)
        
        # 2. 准备 Dense Embeddings (并动态调整尺寸)
        dense_embeddings = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
            bs, -1, self.image_embedding_size, self.image_embedding_size
        )
        # 如果尺寸不一致，进行插值缩放
        if dense_embeddings.shape[-2] != H_feat or dense_embeddings.shape[-1] != W_feat:
            dense_embeddings = F.interpolate(
                dense_embeddings, 
                size=(H_feat, W_feat), 
                mode='bilinear', 
                align_corners=False
            )
        self.update_adaptive_prior_gate(image_embed)
        if self.use_safe_residual_prior:
            dense_embeddings = self.apply_safe_residual_prior(dense_embeddings, image_embed, dense_prior_map, (H_feat, W_feat))
        elif self.use_unified_damage_prior:
            dense_embeddings = self.apply_unified_damage_prior(dense_embeddings, image_embed, dense_prior_map, (H_feat, W_feat))
        else:
            dense_embeddings = self.apply_visual_damage_prior(dense_embeddings, dense_prior_map, (H_feat, W_feat))

        # 3. 准备 Positional Encodings (并动态调整尺寸)
        image_pe = self.get_dense_pe()
        if image_pe.shape[-2] != H_feat or image_pe.shape[-1] != W_feat:
            image_pe = F.interpolate(
                image_pe, 
                size=(H_feat, W_feat), 
                mode='bilinear', 
                align_corners=False
            )
            
        # Predict masks
        low_res_masks, iou_predictions,sam_output_tokens,object_score_logits, = self.mask_decoder(
            image_embeddings=image_embed,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=True,
            repeat_image=False,  # the image is already batched
            high_res_features=high_res_features,
        )

        # Upscale the masks to the original image resolution
        self.pred_mask  = self.postprocess_masks(low_res_masks, self.inp_size, self.inp_size)
        self.pred_mask = self.apply_hq_feature_refine(self.pred_mask, high_res_features)
        self.pred_mask = self.apply_detail_preserving_decoder(self.pred_mask, high_res_features, self.input)
        if self.refine_head is not None:
            self.pred_mask = self.pred_mask + self.refine_head(self.pred_mask)
        self.pred_mask = self.apply_high_res_detail_refine(self.pred_mask, self.input)
        # masks = torch.stack([
        #     self.postprocess_masks(low_res_masks[i], self.inp_size)
        # for i in range(low_res_masks.shape[0])
        # ])
        # low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)
        # if not return_logits:
        # if not False:
        #     # masks = masks > self.mask_threshold
        #     masks = masks > 0.0
              # 【新增】直接返回 Loss
        if gt_mask is not None:
            loss_target = self.gt_mask
            reliability_weight = None
            if self.use_encoded_pseudo_reliability:
                # Encoded target: background=(1-r)/2, foreground=(1+r)/2.
                # Exact 0/1 human labels decode to unit reliability.
                loss_target = (self.gt_mask >= 0.5).to(self.gt_mask.dtype)
                reliability_weight = (2.0 * (self.gt_mask - 0.5).abs()).clamp(
                    min=self.pseudo_reliability_floor,
                    max=1.0,
                )
                if self.pseudo_reliability_foreground_only:
                    reliability_weight = torch.where(
                        loss_target > 0.5,
                        reliability_weight,
                        torch.ones_like(reliability_weight),
                    )
            if self.loss_mode in ('ftl', 'focal_tversky_lovasz'):
                loss_G = _focal_tversky_lovasz_loss(self.pred_mask, loss_target)
            else:
                if self.use_scale_aware_pixel_loss:
                    pixel_w = _scale_aware_pixel_weight(
                        loss_target,
                        w_tiny=self.sap_w_tiny,
                        w_small=self.sap_w_small,
                        w_medium=self.sap_w_medium,
                        w_large=self.sap_w_large,
                        w_bg=self.sap_w_bg,
                    )
                    if reliability_weight is not None:
                        pixel_w = pixel_w * reliability_weight
                    loss_G = _weighted_bce_with_logits(self.pred_mask, loss_target, pixel_w)
                    if self.loss_mode == 'iou':
                        prob = torch.sigmoid(self.pred_mask)
                        inter = (pixel_w * prob * loss_target).sum(dim=(2, 3))
                        union = (pixel_w * (prob + loss_target - prob * loss_target)).sum(dim=(2, 3))
                        loss_G = loss_G + (1.0 - (inter + 1e-6) / (union + 1e-6)).mean()
                elif reliability_weight is not None:
                    loss_G = _weighted_bce_with_logits(
                        self.pred_mask, loss_target, reliability_weight
                    )
                    if self.loss_mode == 'iou':
                        if self.pseudo_reliability_weight_iou:
                            prob = torch.sigmoid(self.pred_mask)
                            inter = (reliability_weight * prob * loss_target).sum(dim=(2, 3))
                            union = (reliability_weight * (prob + loss_target - prob * loss_target)).sum(dim=(2, 3))
                            loss_G = loss_G + (1.0 - (inter + 1e-6) / (union + 1e-6)).mean()
                        else:
                            loss_G = loss_G + _iou_loss(self.pred_mask, loss_target)
                else:
                    loss_G = self.criterionBCE(self.pred_mask, loss_target)
                    if self.loss_mode == 'iou':
                        loss_G += _iou_loss(self.pred_mask, loss_target)
            loss_G = loss_G + self.expert_prior_loss(self.pred_mask, loss_target)
            loss_G = loss_G + self.aux_multiscale_supervision_loss(loss_target)
            loss_G = loss_G + self.expert_prior_constrained_adapter_loss(loss_target)
            loss_G = loss_G + self.damage_prototype_loss(image_embed, loss_target)
            loss_G = loss_G + self.unified_prior_loss(image_embed)
            loss_G = loss_G + self.safe_residual_prior_loss(image_embed)
            self.loss_G = loss_G 
            return loss_G  # 返回给 DDP
        else:
            return self.pred_mask
        # self.pred_mask = masks
    

    def infer(self, input, prior_map=None, support_input=None, support_mask=None):
        bs = input.shape[0]

        # Run Encoder
        self.features = self.image_encoder(input)
        if self.use_high_res_features_in_sam:
            self.features["backbone_fpn"][0] = self.mask_decoder.conv_s0(
                self.features["backbone_fpn"][0]
            )
            self.features["backbone_fpn"][1] = self.mask_decoder.conv_s1(
                self.features["backbone_fpn"][1]
            )
        self.features = self.features.copy()
        
        feature_maps = self.features["backbone_fpn"][-self.num_feature_levels :]
        vision_pos_embeds = self.features["vision_pos_enc"][-self.num_feature_levels :]
        feat_sizes = [(x.shape[-2], x.shape[-1]) for x in vision_pos_embeds]
        vision_feats = [x.flatten(2).permute(2, 0, 1) for x in feature_maps]

        if self.directly_add_no_mem_embed:
            vision_feats[-1] = vision_feats[-1] + torch.zeros(1, 1, 256, device=input.device)

        feats = [
            feat.permute(1, 2, 0).view(bs, -1, *feat_size)
            for feat, feat_size in zip(vision_feats[::-1], feat_sizes[::-1])
        ][::-1]

        self._features = {"image_embed": feats[-1], "high_res_feats": feats[:-1]}
        high_res_features = self._features["high_res_feats"]
        high_res_features = self.apply_prior_guided_feature_fusion(high_res_features, prior_map)
        image_embed = self._features["image_embed"]
        high_res_features, image_embed = self.apply_expert_prior_constrained_adapter(
            high_res_features,
            image_embed,
            input,
        )
        high_res_features, image_embed = self.apply_local_prior_adapter(high_res_features, input, image_embed)

        H_feat, W_feat = image_embed.shape[-2], image_embed.shape[-1]
        support_prior = self.build_support_guided_prior(
            image_embed,
            support_input=support_input,
            support_mask=support_mask,
        )
        dense_prior_map = self.merge_support_prior(prior_map, support_prior)
        
        # Resize Embeddings
        sparse_embeddings = torch.empty((bs, 0, self.prompt_embed_dim), device=input.device)
        dense_embeddings = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
            bs, -1, self.image_embedding_size, self.image_embedding_size
        )
        if dense_embeddings.shape[-2] != H_feat or dense_embeddings.shape[-1] != W_feat:
            dense_embeddings = F.interpolate(dense_embeddings, size=(H_feat, W_feat), mode='bilinear', align_corners=False)
        self.update_adaptive_prior_gate(image_embed)
        if self.use_safe_residual_prior:
            dense_embeddings = self.apply_safe_residual_prior(dense_embeddings, image_embed, dense_prior_map, (H_feat, W_feat))
        elif self.use_unified_damage_prior:
            dense_embeddings = self.apply_unified_damage_prior(dense_embeddings, image_embed, dense_prior_map, (H_feat, W_feat))
        else:
            dense_embeddings = self.apply_visual_damage_prior(dense_embeddings, dense_prior_map, (H_feat, W_feat))

        image_pe = self.get_dense_pe()
        if image_pe.shape[-2] != H_feat or image_pe.shape[-1] != W_feat:
            image_pe = F.interpolate(image_pe, size=(H_feat, W_feat), mode='bilinear', align_corners=False)

        low_res_masks, _, _, _, = self.mask_decoder(
            image_embeddings=image_embed,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=True,
            repeat_image=False,
            high_res_features=high_res_features,
        )

        masks = self.postprocess_masks(low_res_masks, self.inp_size, self.inp_size)
        masks = self.apply_hq_feature_refine(masks, high_res_features)
        masks = self.apply_detail_preserving_decoder(masks, high_res_features, input)
        if self.refine_head is not None:
            masks = masks + self.refine_head(masks)
        masks = self.apply_high_res_detail_refine(masks, input)
        return masks


    def aux_multiscale_current_weights(self):
        if not self.aux_multiscale_schedule:
            return self.aux_multiscale_weights
        denom = max(float(getattr(self, 'epoch_max', 1) - 1), 1.0)
        t = min(max(float(getattr(self, 'current_epoch', 1) - 1) / denom, 0.0), 1.0)
        start = [float(x) for x in self.aux_multiscale_weights_start]
        end = [float(x) for x in self.aux_multiscale_weights_end]
        return [(1.0 - t) * a + t * b for a, b in zip(start, end)]

    def compute_aux_multiscale_logits(self, high_res_features):
        if not self.use_aux_multiscale_supervision:
            self.aux_half_scale_logit = None
            return []
        logits = []
        if self.aux_shared_head:
            for adapter, feat in zip(self.aux_multiscale_adapters, high_res_features):
                logits.append(self.aux_multiscale_head_shared(adapter(feat)))
        else:
            for head, feat in zip(self.aux_multiscale_heads, high_res_features):
                logits.append(head(feat))
        if self.aux_half_scale_head is not None and len(high_res_features) > 0:
            self.aux_half_scale_logit = self.aux_half_scale_head(high_res_features[0])
        else:
            self.aux_half_scale_logit = None
        return logits


    def aux_multiscale_supervision_loss(self, target):
        if not self.use_aux_multiscale_supervision or not self.aux_multiscale_logits:
            return target.new_tensor(0.0)
        total = target.new_tensor(0.0)
        weights = self.aux_multiscale_current_weights()
        for idx, aux_logit in enumerate(self.aux_multiscale_logits):
            weight = float(weights[idx]) if idx < len(weights) else float(weights[-1])
            target_s = F.interpolate(target.float(), size=aux_logit.shape[-2:], mode='nearest')
            if self.aux_scale_decoupled:
                tiny_small, medium_large = _scale_decoupled_component_masks(
                    target_s,
                    tiny_small_max_area=self.aux_scale_tiny_small_max_area,
                )
                if idx == 0:
                    target_group = tiny_small
                    ignored_group = medium_large
                else:
                    target_group = medium_large
                    ignored_group = tiny_small
                valid_mask = (1.0 - ignored_group).clamp(0.0, 1.0)
                if self.aux_scale_mode == 'hybrid':
                    total = total + weight * (
                        F.binary_cross_entropy_with_logits(aux_logit, target_s) + _iou_loss(aux_logit, target_s)
                    )
                    total = total + weight * self.aux_scale_bonus_weight * _masked_bce_iou_loss(
                        aux_logit,
                        target_group,
                        valid_mask,
                        fg_weight=self.aux_scale_fg_weight,
                    )
                else:
                    total = total + weight * _masked_bce_iou_loss(
                        aux_logit,
                        target_group,
                        valid_mask,
                        fg_weight=self.aux_scale_fg_weight,
                    )
                if self.aux_scale_consistency_weight > 0 and hasattr(self, 'pred_mask'):
                    teacher = torch.sigmoid(
                        F.interpolate(self.pred_mask.detach(), size=aux_logit.shape[-2:], mode='bilinear', align_corners=False)
                    )
                    student = torch.sigmoid(aux_logit)
                    consistency = ((student - teacher).pow(2) * valid_mask).sum() / (valid_mask.sum() + 1e-6)
                    total = total + self.aux_scale_consistency_weight * consistency
            else:
                total = total + weight * (F.binary_cross_entropy_with_logits(aux_logit, target_s) + _iou_loss(aux_logit, target_s))
            if self.aux_boundary_weight > 0 and idx in self.aux_boundary_indices:
                boundary = _boundary_band(target_s, radius=self.aux_boundary_radius)
                if boundary.sum() > 0:
                    total = total + self.aux_boundary_weight * _weighted_bce_with_logits(aux_logit, target_s, boundary)
        if self.aux_half_scale_logit is not None and self.aux_half_weight > 0:
            half_h = max(target.shape[-2] // 2, 1)
            half_w = max(target.shape[-1] // 2, 1)
            pred_half = F.interpolate(self.aux_half_scale_logit, size=(half_h, half_w), mode='bilinear', align_corners=False)
            target_half = F.interpolate(target.float(), size=(half_h, half_w), mode='nearest')
            total = total + self.aux_half_weight * (F.binary_cross_entropy_with_logits(pred_half, target_half) + _iou_loss(pred_half, target_half))
        return total


    def image_edge_map(self, image):
        gray = image.mean(dim=1, keepdim=True)
        dx = F.pad(torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1]), (0, 1, 0, 0))
        dy = F.pad(torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :]), (0, 0, 0, 1))
        edge = dx + dy
        edge = edge / (edge.flatten(1).amax(dim=1).view(-1, 1, 1, 1) + 1e-6)
        return edge.clamp(0.0, 1.0)


    def apply_high_res_detail_refine(self, coarse_logits, image):
        if self.detail_refine_head is None:
            return coarse_logits
        ref_logits = coarse_logits.detach() if self.detail_refine_detach_coarse else coarse_logits
        detail_inputs = [image.to(dtype=coarse_logits.dtype), ref_logits]
        if self.detail_refine_use_edge:
            detail_inputs.append(self.image_edge_map(image).to(dtype=coarse_logits.dtype))
        detail_input = torch.cat(detail_inputs, dim=1)
        residual = self.detail_refine_head(detail_input)
        alpha = self.detail_refine_max_alpha * torch.sigmoid(self.detail_refine_alpha_logit).to(
            device=coarse_logits.device,
            dtype=coarse_logits.dtype,
        )
        return coarse_logits + alpha * residual


    def _encode_image_embed_only(self, image):
        features = self.image_encoder(image)
        features = features.copy()
        feature_maps = features["backbone_fpn"][-self.num_feature_levels :]
        vision_pos_embeds = features["vision_pos_enc"][-self.num_feature_levels :]
        feat_sizes = [(x.shape[-2], x.shape[-1]) for x in vision_pos_embeds]
        vision_feats = [x.flatten(2).permute(2, 0, 1) for x in feature_maps]
        if self.directly_add_no_mem_embed:
            vision_feats[-1] = vision_feats[-1] + torch.zeros(1, 1, 256, device=image.device)
        bs = image.shape[0]
        feats = [
            feat.permute(1, 2, 0).view(bs, -1, *feat_size)
            for feat, feat_size in zip(vision_feats[::-1], feat_sizes[::-1])
        ][::-1]
        return feats[-1]


    def build_support_guided_prior(self, query_embed, support_input=None, support_mask=None):
        self.current_support_prior = None
        if (not self.use_support_guided_prototype) or support_input is None or support_mask is None:
            return None
        support_input = support_input.to(query_embed.device, dtype=query_embed.dtype)
        support_mask = support_mask.to(query_embed.device, dtype=query_embed.dtype)
        if support_input.dim() == 4:
            support_input = support_input.unsqueeze(1)
        if support_mask.dim() == 4:
            support_mask = support_mask.unsqueeze(1)
        bsz, kshot = support_input.shape[:2]
        if bsz != query_embed.shape[0]:
            if bsz == 1:
                support_input = support_input.expand(query_embed.shape[0], -1, -1, -1, -1)
                support_mask = support_mask.expand(query_embed.shape[0], -1, -1, -1, -1)
                bsz = query_embed.shape[0]
            else:
                return None
        flat_support = support_input.reshape(bsz * kshot, *support_input.shape[2:])
        with torch.no_grad():
            support_embed = self._encode_image_embed_only(flat_support)
        c, h, w = support_embed.shape[1:]
        support_embed = support_embed.view(bsz, kshot, c, h, w)
        support_mask_s = F.interpolate(
            support_mask.reshape(bsz * kshot, 1, *support_mask.shape[-2:]).float(),
            size=(h, w),
            mode='nearest',
        ).view(bsz, kshot, 1, h, w)
        support_mask_s = (support_mask_s > 0.5).to(dtype=support_embed.dtype)
        bg_mask_s = 1.0 - support_mask_s
        fg_den = support_mask_s.sum(dim=(1, 3, 4)).clamp_min(1.0)
        bg_den = bg_mask_s.sum(dim=(1, 3, 4)).clamp_min(1.0)
        fg_proto = (support_embed * support_mask_s).sum(dim=(1, 3, 4)) / fg_den
        bg_proto = (support_embed * bg_mask_s).sum(dim=(1, 3, 4)) / bg_den
        q = F.normalize(query_embed, dim=1)
        fg = F.normalize(fg_proto, dim=1).view(bsz, c, 1, 1)
        bg = F.normalize(bg_proto, dim=1).view(bsz, c, 1, 1)
        fg_sim = (q * fg).sum(dim=1, keepdim=True)
        bg_sim = (q * bg).sum(dim=1, keepdim=True)
        sim = torch.cat([bg_sim, fg_sim], dim=1) / max(self.support_proto_temperature, 1e-6)
        support_prior = F.softmax(sim, dim=1)[:, 1:2].clamp(0.0, 1.0)
        self.current_support_prior = support_prior.detach()
        return support_prior


    def merge_support_prior(self, prior_map, support_prior):
        if support_prior is None:
            return prior_map
        if prior_map is None:
            return support_prior
        prior_map = prior_map.to(support_prior.device, dtype=support_prior.dtype)
        if prior_map.dim() == 3:
            prior_map = prior_map.unsqueeze(1)
        if prior_map.shape[1] != 1:
            prior_map = prior_map[:, :1]
        if prior_map.shape[-2:] != support_prior.shape[-2:]:
            prior_map = F.interpolate(prior_map, size=support_prior.shape[-2:], mode='bilinear', align_corners=False)
        prior_map = prior_map.clamp(0.0, 1.0)
        if self.support_proto_combine == 'support':
            return support_prior
        if self.support_proto_combine == 'blend':
            return (
                self.support_proto_prior_weight * prior_map
                + self.support_proto_support_weight * support_prior
            ).div(max(self.support_proto_prior_weight + self.support_proto_support_weight, 1e-6)).clamp(0.0, 1.0)
        return torch.maximum(prior_map, support_prior)


    def prepare_visual_prior_embed(self, prior_map, ref, feat_size):
        if self.visual_prior_encoder is None or prior_map is None:
            return None
        prior_map = prior_map.to(ref.device, dtype=ref.dtype)
        if prior_map.dim() == 3:
            prior_map = prior_map.unsqueeze(1)
        if prior_map.shape[1] != self.visual_prior_channels:
            if prior_map.shape[1] == 1 and self.visual_prior_channels > 1:
                prior_map = prior_map.repeat(1, self.visual_prior_channels, 1, 1)
            elif prior_map.shape[1] > self.visual_prior_channels:
                prior_map = prior_map[:, :self.visual_prior_channels]
            else:
                pad = prior_map.new_zeros(
                    prior_map.shape[0],
                    self.visual_prior_channels - prior_map.shape[1],
                    prior_map.shape[2],
                    prior_map.shape[3],
                )
                prior_map = torch.cat([prior_map, pad], dim=1)
        if prior_map.shape[-2:] != feat_size:
            prior_map = F.interpolate(prior_map, size=feat_size, mode='bilinear', align_corners=False)
        prior_map = prior_map.clamp(0.0, 1.0)
        if self.visual_prior_mode == 'gated_multi' and self.visual_prior_channel_gate is not None:
            channel_gate = torch.sigmoid(self.visual_prior_channel_gate)
            spatial_gate = self.visual_prior_spatial_gate(prior_map)
            prior_map = prior_map * channel_gate * spatial_gate
        return self.visual_prior_encoder(prior_map)


    def build_morph_prior_map(self, image_embed):
        if self.morph_prior_encoder is None or not self.use_damage_prototype:
            return None
        if self.damage_proto_mode != 'morphology':
            if self.damage_prototype_initialized.item() < 0.5:
                return None
            damage_proto = F.normalize(self.damage_prototype.detach(), dim=1)
        else:
            if self.damage_morph_prototype_initialized.item() < 0.5:
                return None
            damage_proto = torch.cat([
                F.normalize(self.damage_small_prototype.detach(), dim=1),
                F.normalize(self.damage_large_prototype.detach(), dim=1),
            ], dim=0)
        if self.damage_prototype_initialized.item() < 0.5:
            return None
        bg_proto = F.normalize(self.background_prototype.detach(), dim=1)
        feat_n = F.normalize(image_embed, dim=1)
        dmg_sim = torch.einsum('bchw,kc->bkhw', feat_n, damage_proto)
        bg_sim = torch.einsum('bchw,kc->bkhw', feat_n, bg_proto)
        morph_score = dmg_sim.max(dim=1, keepdim=True).values - bg_sim.max(dim=1, keepdim=True).values
        morph_map = torch.sigmoid(morph_score / max(self.damage_proto_temperature, 1e-6))
        return morph_map.clamp(0.0, 1.0)


    def apply_unified_damage_prior(self, dense_embeddings, image_embed, prior_map, feat_size):
        self.current_unified_gate_competition = None
        self.current_unified_visual_gate = None
        self.current_unified_morph_gate = None
        visual_embed = self.prepare_visual_prior_embed(prior_map, dense_embeddings, feat_size)
        morph_map = self.build_morph_prior_map(image_embed)
        morph_embed = self.morph_prior_encoder(morph_map) if morph_map is not None else None

        if visual_embed is None and morph_embed is None:
            return dense_embeddings
        if visual_embed is None:
            visual_embed = dense_embeddings.new_zeros(dense_embeddings.shape)
        if morph_embed is None:
            morph_embed = dense_embeddings.new_zeros(dense_embeddings.shape)

        gate_logits = self.unified_prior_gate(torch.cat([image_embed, visual_embed, morph_embed], dim=1))
        gate = F.softmax(gate_logits / max(self.unified_gate_temperature, 1e-6), dim=1)
        visual_gate = gate[:, 0:1]
        morph_gate = gate[:, 1:2]
        self.current_unified_visual_gate = visual_gate.detach()
        self.current_unified_morph_gate = morph_gate.detach()
        self.current_unified_gate_competition = (visual_gate * morph_gate).mean()
        prior_embed = self.unified_visual_scale * visual_gate * visual_embed + self.unified_morph_scale * morph_gate * morph_embed
        return dense_embeddings + prior_embed


    def apply_safe_residual_prior(self, dense_embeddings, image_embed, prior_map, feat_size):
        self.current_safe_visual_alpha = dense_embeddings.new_tensor(0.0)
        self.current_safe_morph_alpha = dense_embeddings.new_tensor(0.0)
        visual_embed = self.prepare_visual_prior_embed(prior_map, dense_embeddings, feat_size)
        morph_map = self.build_morph_prior_map(image_embed)
        morph_embed = self.morph_prior_encoder(morph_map) if morph_map is not None else None
        out = dense_embeddings
        if self.safe_residual_visual_enabled and visual_embed is not None:
            alpha_v = self.safe_residual_max_visual * torch.sigmoid(self.safe_visual_logit.to(dense_embeddings.device))
            self.current_safe_visual_alpha = alpha_v
            out = out + alpha_v.to(dtype=dense_embeddings.dtype) * visual_embed
        if self.safe_residual_morph_enabled and morph_embed is not None:
            alpha_m = self.safe_residual_max_morph * torch.sigmoid(self.safe_morph_logit.to(dense_embeddings.device))
            self.current_safe_morph_alpha = alpha_m
            out = out + alpha_m.to(dtype=dense_embeddings.dtype) * morph_embed
        return out


    def apply_visual_damage_prior(self, dense_embeddings, prior_map, feat_size):
        prior_embed = self.prepare_visual_prior_embed(prior_map, dense_embeddings, feat_size)
        if prior_embed is None:
            return dense_embeddings
        visual_gate = self.get_visual_prior_gate(dense_embeddings)
        while visual_gate.dim() < prior_embed.dim():
            visual_gate = visual_gate.unsqueeze(-1)
        return dense_embeddings + self.visual_prior_scale * visual_gate * prior_embed


    def unified_prior_loss(self, ref):
        if (
            not self.use_unified_damage_prior
            or self.unified_competition_weight <= 0.0
            or self.current_unified_gate_competition is None
        ):
            return ref.new_tensor(0.0)
        return self.unified_competition_weight * self.current_unified_gate_competition


    def safe_residual_prior_loss(self, ref):
        if not self.use_safe_residual_prior or self.safe_residual_l1_weight <= 0.0:
            return ref.new_tensor(0.0)
        total = ref.new_tensor(0.0)
        if self.current_safe_visual_alpha is not None:
            total = total + self.current_safe_visual_alpha.to(device=ref.device, dtype=ref.dtype)
        if self.current_safe_morph_alpha is not None:
            total = total + self.current_safe_morph_alpha.to(device=ref.device, dtype=ref.dtype)
        return self.safe_residual_l1_weight * total


    def update_adaptive_prior_gate(self, image_embed):
        if self.adaptive_prior_gate is None:
            self.current_visual_prior_gate = None
            self.current_morph_prior_gate = None
            return
        pooled = image_embed.mean(dim=(-2, -1))
        alpha = torch.sigmoid(self.adaptive_prior_gate(pooled))
        visual_gate = self.adaptive_gate_min_visual + (self.adaptive_gate_max_visual - self.adaptive_gate_min_visual) * alpha
        morph_gate = self.adaptive_gate_min_morph + (1.0 - self.adaptive_gate_min_morph) * (1.0 - alpha)
        self.current_visual_prior_gate = visual_gate
        self.current_morph_prior_gate = morph_gate


    def get_visual_prior_gate(self, ref):
        if self.current_visual_prior_gate is None:
            return ref.new_tensor(1.0)
        return self.current_visual_prior_gate.to(device=ref.device, dtype=ref.dtype)


    def get_morph_prior_gate(self, ref):
        if self.current_morph_prior_gate is None:
            return ref.new_tensor(1.0)
        return self.current_morph_prior_gate.mean().to(device=ref.device, dtype=ref.dtype)


    def damage_prototype_loss(self, feat, target):
        if not self.use_damage_prototype or target is None:
            return feat.new_tensor(0.0)
        if self.damage_proto_mode == 'morphology':
            loss = self.damage_morphology_prototype_loss(feat, target)
        else:
            loss = self.damage_global_prototype_loss(feat, target)
        return self.get_morph_prior_gate(feat) * loss


    def _proto_reduce_mean(self, feat_hw, mask):
        count = mask.sum().to(dtype=feat_hw.dtype)
        feat_sum = (feat_hw * mask.unsqueeze(-1).to(feat_hw.dtype)).sum(dim=(0, 1, 2), keepdim=False).view(1, -1)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(feat_sum, op=torch.distributed.ReduceOp.SUM)
        if int(count.item()) < self.damage_proto_min_pixels:
            return None, count
        return F.normalize(feat_sum / count.clamp_min(1.0), dim=1), count


    def damage_global_prototype_loss(self, feat, target):
        target_small = F.interpolate(target.float(), size=feat.shape[-2:], mode='nearest')
        fg_mask = (target_small > 0.5).squeeze(1)
        bg_mask = ~fg_mask
        feat_n = F.normalize(feat, dim=1)
        feat_hw = feat_n.permute(0, 2, 3, 1)

        fg_mean, fg_count = self._proto_reduce_mean(feat_hw, fg_mask)
        bg_mean, bg_count = self._proto_reduce_mean(feat_hw, bg_mask)
        if fg_mean is None or bg_mean is None:
            return feat.new_tensor(0.0)

        with torch.no_grad():
            if self.damage_prototype_initialized.item() < 0.5:
                self.damage_prototype.copy_(fg_mean.detach())
                self.background_prototype.copy_(bg_mean.detach())
                self.damage_prototype_initialized.fill_(1.0)
            elif self.training and self.damage_proto_update:
                m = self.damage_proto_momentum
                self.damage_prototype.mul_(m).add_(fg_mean.detach(), alpha=1.0 - m)
                self.background_prototype.mul_(m).add_(bg_mean.detach(), alpha=1.0 - m)
                self.damage_prototype.copy_(F.normalize(self.damage_prototype, dim=1))
                self.background_prototype.copy_(F.normalize(self.background_prototype, dim=1))

        proto = torch.cat([
            F.normalize(self.damage_prototype.detach(), dim=1),
            F.normalize(self.background_prototype.detach(), dim=1),
        ], dim=0)
        return self._prototype_ce_loss(feat_hw, fg_mask, bg_mask, proto, [0, 1])


    def damage_morphology_prototype_loss(self, feat, target):
        target_small = F.interpolate(target.float(), size=feat.shape[-2:], mode='nearest')
        fg_mask = (target_small > 0.5).squeeze(1)
        bg_mask = ~fg_mask
        feat_n = F.normalize(feat, dim=1)
        feat_hw = feat_n.permute(0, 2, 3, 1)

        k = max(3, self.damage_proto_density_kernel)
        if k % 2 == 0:
            k += 1
        density = F.avg_pool2d(target_small, kernel_size=k, stride=1, padding=k // 2).squeeze(1)
        small_mask = fg_mask & (density < self.damage_proto_density_threshold)
        large_mask = fg_mask & (density >= self.damage_proto_density_threshold)
        if int(small_mask.sum().item()) < self.damage_proto_min_pixels:
            small_mask = fg_mask
        if int(large_mask.sum().item()) < self.damage_proto_min_pixels:
            large_mask = fg_mask

        small_mean, small_count = self._proto_reduce_mean(feat_hw, small_mask)
        large_mean, large_count = self._proto_reduce_mean(feat_hw, large_mask)
        bg_mean, bg_count = self._proto_reduce_mean(feat_hw, bg_mask)
        if small_mean is None or large_mean is None or bg_mean is None:
            return feat.new_tensor(0.0)

        with torch.no_grad():
            if self.damage_morph_prototype_initialized.item() < 0.5:
                self.damage_small_prototype.copy_(small_mean.detach())
                self.damage_large_prototype.copy_(large_mean.detach())
                self.background_prototype.copy_(bg_mean.detach())
                self.damage_morph_prototype_initialized.fill_(1.0)
                self.damage_prototype_initialized.fill_(1.0)
                self.damage_prototype.copy_(F.normalize(0.5 * (small_mean + large_mean), dim=1))
            elif self.training and self.damage_proto_update:
                m = self.damage_proto_momentum
                self.damage_small_prototype.mul_(m).add_(small_mean.detach(), alpha=1.0 - m)
                self.damage_large_prototype.mul_(m).add_(large_mean.detach(), alpha=1.0 - m)
                self.background_prototype.mul_(m).add_(bg_mean.detach(), alpha=1.0 - m)
                self.damage_small_prototype.copy_(F.normalize(self.damage_small_prototype, dim=1))
                self.damage_large_prototype.copy_(F.normalize(self.damage_large_prototype, dim=1))
                self.background_prototype.copy_(F.normalize(self.background_prototype, dim=1))
                self.damage_prototype.copy_(F.normalize(0.5 * (self.damage_small_prototype + self.damage_large_prototype), dim=1))

        proto = torch.cat([
            F.normalize(self.damage_small_prototype.detach(), dim=1),
            F.normalize(self.damage_large_prototype.detach(), dim=1),
            F.normalize(self.background_prototype.detach(), dim=1),
        ], dim=0)

        loss = self._prototype_ce_loss(feat_hw, small_mask, bg_mask, proto, [0, 2])
        loss = loss + self._prototype_ce_loss(feat_hw, large_mask, bg_mask, proto, [1, 2])
        sep_small_bg = torch.clamp((proto[0:1] * proto[2:3]).sum(dim=1) + 0.2, min=0.0).mean()
        sep_large_bg = torch.clamp((proto[1:2] * proto[2:3]).sum(dim=1) + 0.2, min=0.0).mean()
        return 0.5 * loss + self.damage_proto_weight * 0.05 * (sep_small_bg + sep_large_bg)


    def _prototype_ce_loss(self, feat_hw, fg_mask, bg_mask, proto, labels):
        fg_feat = feat_hw[fg_mask]
        bg_feat = feat_hw[bg_mask]
        if fg_feat.numel() == 0 or bg_feat.numel() == 0:
            return feat_hw.new_tensor(0.0)

        temp = max(self.damage_proto_temperature, 1e-6)
        fg_logits = fg_feat @ proto.t() / temp
        bg_logits = bg_feat @ proto.t() / temp
        fg_loss = F.cross_entropy(fg_logits, torch.full((fg_logits.shape[0],), labels[0], dtype=torch.long, device=fg_logits.device))

        max_bg = int(max(self.damage_proto_min_pixels, fg_logits.shape[0] * self.damage_proto_bg_ratio))
        if bg_logits.shape[0] > max_bg:
            idx = torch.randperm(bg_logits.shape[0], device=bg_logits.device)[:max_bg]
            bg_logits = bg_logits[idx]
        bg_loss = F.cross_entropy(bg_logits, torch.full((bg_logits.shape[0],), labels[1], dtype=torch.long, device=bg_logits.device))
        return self.damage_proto_weight * 0.5 * (fg_loss + bg_loss)


    def expert_prior_constrained_adapter_loss(self, target):
        adapter = self.expert_prior_constrained_adapter
        if adapter is None or adapter.last_prior_logit is None:
            return target.new_tensor(0.0)

        prior_logit = adapter.last_prior_logit
        target_s = F.interpolate(target.float(), size=prior_logit.shape[-2:], mode='nearest')
        total = prior_logit.new_tensor(0.0)

        if self.epc_prior_loss_weight > 0:
            total = total + self.epc_prior_loss_weight * (
                F.binary_cross_entropy_with_logits(prior_logit, target_s)
                + _iou_loss(prior_logit, target_s)
            )

        if self.epc_boundary_loss_weight > 0:
            boundary = _boundary_band(target_s, radius=self.epc_boundary_radius)
            if boundary.sum() > 0:
                total = total + self.epc_boundary_loss_weight * _weighted_bce_with_logits(
                    prior_logit,
                    target_s,
                    boundary,
                )

        if self.epc_gate_loss_weight > 0 and adapter.last_gate_penalty is not None:
            total = total + self.epc_gate_loss_weight * adapter.last_gate_penalty.to(
                device=prior_logit.device,
                dtype=prior_logit.dtype,
            )

        if self.epc_residual_loss_weight > 0 and adapter.last_residual_penalty is not None:
            total = total + self.epc_residual_loss_weight * adapter.last_residual_penalty.to(
                device=prior_logit.device,
                dtype=prior_logit.dtype,
            )

        return total


    def expert_prior_loss(self, logits, target):
        if not self.expert_prior:
            return logits.new_tensor(0.0)

        total = logits.new_tensor(0.0)
        b_cfg = self.expert_prior.get('boundary_loss', {})
        if b_cfg.get('enabled', False):
            radius = int(b_cfg.get('radius', 3))
            weight_value = float(b_cfg.get('weight', 0.2))
            boundary = _boundary_band(target, radius=radius)
            if boundary.sum() > 0:
                total = total + weight_value * _weighted_bce_with_logits(logits, target, boundary)

        s_cfg = self.expert_prior.get('small_region_loss', {})
        if s_cfg.get('enabled', False):
            weight_value = float(s_cfg.get('weight', 0.2))
            target_ratio = float(s_cfg.get('target_ratio', 0.02))
            max_factor = float(s_cfg.get('max_factor', 5.0))
            fg = (target > 0.5).float()
            fg_ratio = fg.flatten(1).mean(dim=1).view(-1, 1, 1, 1)
            factor = (target_ratio / (fg_ratio + 1e-6)).clamp(min=1.0, max=max_factor)
            pixel_weight = 1.0 + fg * factor
            total = total + weight_value * _weighted_bce_with_logits(logits, target, pixel_weight)

        m_cfg = self.expert_prior.get('multi_scale_refine', {})
        if m_cfg.get('enabled', False):
            weight_value = float(m_cfg.get('loss_weight', 0.1))
            scales = m_cfg.get('scales', [0.5, 0.25])
            ms_loss = logits.new_tensor(0.0)
            for scale in scales:
                h = max(1, int(logits.shape[-2] * float(scale)))
                w = max(1, int(logits.shape[-1] * float(scale)))
                pred_s = F.interpolate(logits, size=(h, w), mode='bilinear', align_corners=False)
                target_s = F.interpolate(target, size=(h, w), mode='nearest')
                ms_loss = ms_loss + F.binary_cross_entropy_with_logits(pred_s, target_s) + _iou_loss(pred_s, target_s)
            total = total + weight_value * ms_loss / max(1, len(scales))

        return total


    def postprocess_masks(
        self,
        masks: torch.Tensor,
        input_size: int,      # 注意：这里传进来的是 int (1008)
        original_size: int,
    ) -> torch.Tensor:
        # 直接插值到目标尺寸 (1008, 1008)
        masks = F.interpolate(
            masks,
            (input_size, input_size),
            mode="bilinear",
            align_corners=False,
        )
        return masks
    
    # def postprocess_masks(
    #     self,
    #     masks: torch.Tensor,
    #     input_size: Tuple[int, ...],
    #     original_size: Tuple[int, ...],
    # ) -> torch.Tensor:
    #     """
    #     Remove padding and upscale masks to the original image size.

    #     Arguments:
    #       masks (torch.Tensor): Batched masks from the mask_decoder,
    #         in BxCxHxW format.
    #       input_size (tuple(int, int)): The size of the image input to the
    #         model, in (H, W) format. Used to remove padding.
    #       original_size (tuple(int, int)): The original size of the image
    #         before resizing for input to the model, in (H, W) format.

    #     Returns:
    #       (torch.Tensor): Batched masks in BxCxHxW format, where (H, W)
    #         is given by original_size.
    #     """
        
    #     masks = F.interpolate(
    #         masks,
    #         (self.image_encoder.img_size, self.image_encoder.img_size),
    #         mode="bilinear",
    #         align_corners=False,
    #     )
    #     masks = masks[..., : input_size, : input_size]
    #     masks = F.interpolate(masks, original_size, mode="bilinear", align_corners=False)
    #     return masks

    def postprocess_masks2(self, masks: torch.Tensor, orig_hw) -> torch.Tensor:
        """
        Perform PostProcessing on output masks.
        """
        from .sam2.utils.misc import get_connected_components

        masks = masks.float()
        # if self.max_hole_area > 0:
        if self.max_hole_area > 0:
            # Holes are those connected components in background with area <= self.fill_hole_area
            # (background regions are those with mask scores <= self.mask_threshold)
            mask_flat = masks.flatten(0, 1).unsqueeze(1)  # flatten as 1-channel image
            labels, areas = get_connected_components(mask_flat <= self.mask_threshold)
            is_hole = (labels > 0) & (areas <= self.max_hole_area)
            is_hole = is_hole.reshape_as(masks)
            # We fill holes with a small positive mask score (10.0) to change them to foreground.
            masks = torch.where(is_hole, self.mask_threshold + 10.0, masks)

        if self.max_sprinkle_area > 0:
            labels, areas = get_connected_components(mask_flat > self.mask_threshold)
            is_hole = (labels > 0) & (areas <= self.max_sprinkle_area)
            is_hole = is_hole.reshape_as(masks)
            # We fill holes with negative mask score (-10.0) to change them to background.
            masks = torch.where(is_hole, self.mask_threshold - 10.0, masks)

        masks = F.interpolate(masks, orig_hw, mode="bilinear", align_corners=False)
        return masks
    def backward_G(self):
        """Calculate GAN and L1 loss for the generator"""
        if self.loss_mode in ('ftl', 'focal_tversky_lovasz'):
            self.loss_G = _focal_tversky_lovasz_loss(self.pred_mask, self.gt_mask)
        else:
            self.loss_G = self.criterionBCE(self.pred_mask, self.gt_mask)
            if self.loss_mode == 'iou':
                self.loss_G += _iou_loss(self.pred_mask, self.gt_mask)

        self.loss_G.backward()

    def optimize_parameters(self):
        self.forward()
        self.optimizer.zero_grad()  # set G's gradients to zero
        self.backward_G()  # calculate graidents for G
        self.optimizer.step()  # udpate G's weights

    def set_requires_grad(self, nets, requires_grad=False):
        """Set requies_grad=Fasle for all the networks to avoid unnecessary computations
        Parameters:
            nets (network list)   -- a list of networks
            requires_grad (bool)  -- whether the networks require gradients or not
        """
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad
