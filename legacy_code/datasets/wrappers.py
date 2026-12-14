
import functools
import os
import random
import math
import hashlib
from PIL import Image, ImageFilter

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision

from datasets import register
import cv2
from math import pi
from torchvision.transforms import InterpolationMode
from datasets.transform_custom import *

import torch.nn.functional as F
def to_mask(mask):
    return transforms.ToTensor()(
        transforms.Grayscale(num_output_channels=1)(
            transforms.ToPILImage()(mask)))


def resize_fn(img, size):
    return transforms.ToTensor()(
        transforms.Resize(size)(
            transforms.ToPILImage()(img)))


_DAMAGE_PRIOR_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_DAMAGE_PRIOR_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def _normalize_map(x):
    x = x - x.amin(dim=(-2, -1), keepdim=True)
    return x / (x.amax(dim=(-2, -1), keepdim=True) + 1e-6)




def build_style_view_from_normalized(img_tensor, strength=0.35):
    """Photometric style perturbation with geometry preserved for source invariance training."""
    mean = _DAMAGE_PRIOR_MEAN.to(img_tensor.device, img_tensor.dtype)
    std = _DAMAGE_PRIOR_STD.to(img_tensor.device, img_tensor.dtype)
    rgb = (img_tensor * std + mean).clamp(0.0, 1.0)

    brightness = 1.0 + random.uniform(-strength, strength)
    contrast = 1.0 + random.uniform(-strength, strength)
    saturation = 1.0 + random.uniform(-strength, strength)
    gamma = random.uniform(max(0.5, 1.0 - strength), 1.0 + strength)

    gray = (0.299 * rgb[0:1] + 0.587 * rgb[1:2] + 0.114 * rgb[2:3])
    out = rgb * brightness
    out = (out - out.mean(dim=(-2, -1), keepdim=True)) * contrast + out.mean(dim=(-2, -1), keepdim=True)
    out = gray + (out - gray) * saturation
    out = out.clamp(0.0, 1.0).pow(gamma)
    if random.random() < 0.35:
        out = out + torch.randn_like(out) * random.uniform(0.0, 0.035 * strength / 0.35)
    if random.random() < 0.25:
        out = gray.repeat(3, 1, 1) * random.uniform(0.65, 0.95) + out * random.uniform(0.05, 0.35)
    out = out.clamp(0.0, 1.0)
    return (out - mean) / std


def build_damage_prior_from_normalized(img_tensor, multi_channel=False, fft_channel=False):
    """Build handcrafted damage prior maps from a normalized RGB tensor."""
    mean = _DAMAGE_PRIOR_MEAN.to(img_tensor.device, img_tensor.dtype)
    std = _DAMAGE_PRIOR_STD.to(img_tensor.device, img_tensor.dtype)
    rgb = (img_tensor * std + mean).clamp(0.0, 1.0)
    gray_3d = 0.299 * rgb[0:1] + 0.587 * rgb[1:2] + 0.114 * rgb[2:3]
    gray = gray_3d.unsqueeze(0)

    local_mean = F.avg_pool2d(gray, kernel_size=31, stride=1, padding=15)
    contrast = _normalize_map((gray - local_mean).abs()).squeeze(0)

    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=img_tensor.device, dtype=img_tensor.dtype).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=img_tensor.device, dtype=img_tensor.dtype).view(1, 1, 3, 3)
    gx = F.conv2d(gray, sobel_x, padding=1)
    gy = F.conv2d(gray, sobel_y, padding=1)
    edge = _normalize_map(torch.sqrt(gx * gx + gy * gy + 1e-6)).squeeze(0)

    chroma = (rgb.max(dim=0, keepdim=True).values - rgb.min(dim=0, keepdim=True).values).clamp(0.0, 1.0)
    low_chroma = _normalize_map(1.0 - chroma)
    color_residual = _normalize_map((rgb - gray_3d).abs().mean(dim=0, keepdim=True))

    channel_list = [
        contrast,
        edge,
        low_chroma,
        color_residual,
    ]
    if fft_channel:
        gray2 = gray.squeeze(0).squeeze(0)
        fft = torch.fft.fft2(gray2.float())
        fft_shift = torch.fft.fftshift(fft)
        h, w = gray2.shape
        yy = torch.arange(h, device=gray2.device, dtype=gray2.dtype).view(h, 1) - (h - 1) / 2.0
        xx = torch.arange(w, device=gray2.device, dtype=gray2.dtype).view(1, w) - (w - 1) / 2.0
        radius = torch.sqrt(xx * xx + yy * yy)
        cutoff = 0.18 * min(h, w)
        high_mask = (radius >= cutoff).to(fft_shift.dtype)
        high = torch.fft.ifft2(torch.fft.ifftshift(fft_shift * high_mask)).real.abs().to(dtype=img_tensor.dtype)
        channel_list.append(_normalize_map(high.view(1, 1, h, w)).squeeze(0))
    channels = torch.cat(channel_list, dim=0).clamp(0.0, 1.0)
    if multi_channel:
        return channels

    prior = 0.35 * channels[0:1] + 0.30 * channels[1:2] + 0.20 * channels[2:3] + 0.15 * channels[3:4]
    return _normalize_map(prior).clamp(0.0, 1.0)


@register('val')
class ValDataset(Dataset):
    def __init__(self, dataset, inp_size=None, augment=False, multi_channel_prior=False, fft_prior=False):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.multi_channel_prior = multi_channel_prior
        self.fft_prior = fft_prior

        self.img_transform = transforms.Compose([
                transforms.Resize((inp_size, inp_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
        self.mask_transform = transforms.Compose([
                transforms.Resize((inp_size, inp_size), interpolation=Image.NEAREST),
                transforms.ToTensor(),
            ])
        self.rgb_transform = transforms.Compose([
                transforms.Resize((inp_size, inp_size), interpolation=Image.NEAREST),
                transforms.ToTensor(),
            ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, mask = self.dataset[idx]

        # 1. 获取原始大小
        w, h = img.size
        original_shape = (h, w)

        # 2. 暴力查找文件名
        name = str(idx) # 默认值
        if hasattr(self.dataset, 'get_name'):
            try:
                name = self.dataset.get_name(idx)
                found = True
            except Exception:
                found = False
        else:
            found = False
        
        # 常见的存储文件名的变量名
        potential_attrs = ['ids', 'names', 'image_path', 'img_list', 'imgs', 'samples']
        
        for attr in potential_attrs:
            if hasattr(self.dataset, attr):
                data_list = getattr(self.dataset, attr)
                # 确保列表长度足够
                if len(data_list) > idx:
                    item = data_list[idx]
                    # 如果是元组 (path, class_index)，取 path
                    if isinstance(item, tuple):
                        item = item[0]
                    
                    # 提取文件名
                    if isinstance(item, str):
                        name = os.path.splitext(os.path.basename(item))[0]
                        found = True
                        break
        
        # 【调试代码】如果不显示名字，请取消下面这两行的注释，看看终端打印了什么属性
        # if not found and idx == 0:
        #     print(f"DEBUG: Dataset attributes: {dir(self.dataset)}")

        inp = self.img_transform(img)
        return {
            'inp': inp,
            'gt': self.mask_transform(mask),
            'inp_rgb': self.rgb_transform(img),
            'prior': build_damage_prior_from_normalized(inp, multi_channel=self.multi_channel_prior, fft_channel=self.fft_prior),
            'name': name,            
            'shape': original_shape 
        }
    
    # def __getitem__(self, idx):
    #     img, mask = self.dataset[idx]
    #     w, h = img.size
    #     # 我们保存为 (H, W) 格式，方便后续处理
    #     original_shape = (h, w)
    #     name = str(idx) # 默认使用索引
         
    #     # 尝试从底层 dataset 中查找常见的文件名列表变量
    #     if hasattr(self.dataset, 'ids'):
    #         name = self.dataset.ids[idx]
    #     elif hasattr(self.dataset, 'names'):
    #         name = self.dataset.names[idx]
    #     elif hasattr(self.dataset, 'image_path'):
    #          # 如果存的是路径列表
    #         name = os.path.splitext(os.path.basename(self.dataset.image_path[idx]))[0]
        
    #     # 确保 name 是字符串，且不带后缀
    #     if isinstance(name, str):
    #         name = os.path.splitext(name)[0]


    #     return {
    #         'inp': self.img_transform(img),
    #         'gt': self.mask_transform(mask),
    #         'inp_rgb': self.rgb_transform(img),
    #         'name': name,           
    #         'shape': original_shape 
    #     }



def _mask_foreground_ratio(mask):
    arr = np.asarray(mask.convert('L'))
    return float((arr > 127).mean())


def _build_foreground_donors(dataset, min_fg_ratio):
    donors = []
    for i in range(len(dataset)):
        try:
            _, mask = dataset[i]
            ratio = _mask_foreground_ratio(mask)
        except Exception:
            continue
        if ratio >= float(min_fg_ratio):
            donors.append(i)
    return donors


def _foreground_copy_paste(base_img, base_mask, donor_img, donor_mask,
                           dilate=9, blur=7, max_patch_ratio=0.75):
    base_np = np.asarray(base_img).copy()
    base_m = np.asarray(base_mask.convert('L')).copy()
    donor_np = np.asarray(donor_img).copy()
    donor_m = (np.asarray(donor_mask.convert('L')) > 127).astype(np.uint8)
    ys, xs = np.where(donor_m > 0)
    if len(xs) == 0:
        return base_img, base_mask
    h0, w0 = base_m.shape[:2]
    pad = random.randint(16, 96)
    x1 = max(int(xs.min()) - pad, 0)
    x2 = min(int(xs.max()) + pad + 1, donor_m.shape[1])
    y1 = max(int(ys.min()) - pad, 0)
    y2 = min(int(ys.max()) + pad + 1, donor_m.shape[0])
    ph, pw = y2 - y1, x2 - x1
    if ph < 8 or pw < 8 or ph > int(h0 * max_patch_ratio) or pw > int(w0 * max_patch_ratio):
        return base_img, base_mask
    dx = random.randint(0, max(w0 - pw, 0))
    dy = random.randint(0, max(h0 - ph, 0))
    patch_img = donor_np[y1:y2, x1:x2]
    patch_mask = donor_m[y1:y2, x1:x2]
    k = max(1, int(dilate))
    kernel = np.ones((k, k), np.uint8)
    alpha = cv2.dilate(patch_mask, kernel, iterations=1).astype(np.float32)
    b = max(1, int(blur))
    if b % 2 == 0:
        b += 1
    alpha = cv2.GaussianBlur(alpha, (b, b), 0)
    alpha = np.clip(alpha[..., None], 0.0, 1.0)
    roi = base_np[dy:dy+ph, dx:dx+pw].astype(np.float32)
    base_np[dy:dy+ph, dx:dx+pw] = (patch_img.astype(np.float32) * alpha + roi * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
    roi_m = base_m[dy:dy+ph, dx:dx+pw]
    roi_m[patch_mask > 0] = 255
    base_m[dy:dy+ph, dx:dx+pw] = roi_m
    return Image.fromarray(base_np), Image.fromarray(base_m)

@register('train')
class TrainDataset(Dataset):
    def __init__(self, dataset, size_min=None, size_max=None, inp_size=None,
                 augment=False, gt_resize=None, multi_channel_prior=False,
                 fft_prior=False, style_consistency=False, style_strength=0.35,
                 lesion_aware_crop=False, lesion_crop_prob=0.75, lesion_crop_min_fg=1,
                 foreground_copy_paste=False, copy_paste_prob=0.5,
                 copy_paste_min_fg_ratio=0.10, copy_paste_dilate=9,
                 copy_paste_blur=7):
        self.dataset = dataset
        self.size_min = size_min
        if size_max is None:
            size_max = size_min
        self.size_max = size_max
        self.augment = augment
        self.gt_resize = gt_resize
        self.multi_channel_prior = multi_channel_prior
        self.fft_prior = fft_prior
        self.style_consistency = style_consistency
        self.style_strength = float(style_strength)
        self.lesion_aware_crop = bool(lesion_aware_crop)
        self.lesion_crop_prob = float(lesion_crop_prob)
        self.lesion_crop_min_fg = int(lesion_crop_min_fg)
        self.foreground_copy_paste = bool(foreground_copy_paste)
        self.copy_paste_prob = float(copy_paste_prob)
        self.copy_paste_min_fg_ratio = float(copy_paste_min_fg_ratio)
        self.copy_paste_dilate = int(copy_paste_dilate)
        self.copy_paste_blur = int(copy_paste_blur)
        self.copy_paste_donors = []
        if self.foreground_copy_paste:
            self.copy_paste_donors = _build_foreground_donors(self.dataset, self.copy_paste_min_fg_ratio)
            print(f"Foreground copy-paste donors: {len(self.copy_paste_donors)}/{len(self.dataset)} (min_fg={self.copy_paste_min_fg_ratio})")

        self.inp_size = inp_size
        if self.lesion_aware_crop:
            crop_transform = LesionAwareRandomScaleCrop(
                base_size=self.inp_size,
                crop_size=self.inp_size,
                lesion_prob=self.lesion_crop_prob,
                min_fg_pixels=self.lesion_crop_min_fg,
            )
        else:
            crop_transform = RandomScaleCrop(base_size=self.inp_size, crop_size=self.inp_size)
        self.transform = transforms.Compose([
                RandomHorizontalFlip(),
                crop_transform,
                RandomGaussianBlur(),
                Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensor(),
            ])
        self.inverse_transform = transforms.Compose([
                transforms.Normalize(mean=[0., 0., 0.],
                                     std=[1/0.229, 1/0.224, 1/0.225]),
                transforms.Normalize(mean=[-0.485, -0.456, -0.406],
                                     std=[1, 1, 1])
            ])
        self.mask_transform = transforms.Compose([
                transforms.Resize((self.inp_size, self.inp_size)),
                transforms.ToTensor(),
            ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, mask = self.dataset[idx]

        # random filp
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        img = transforms.Resize((1280, 1280))(img)
        mask = transforms.Resize((1280, 1280), interpolation=InterpolationMode.NEAREST)(mask)
        if self.foreground_copy_paste and self.copy_paste_donors and random.random() < self.copy_paste_prob:
            donor_idx = random.choice(self.copy_paste_donors)
            donor_img, donor_mask = self.dataset[donor_idx]
            if random.random() < 0.5:
                donor_img = donor_img.transpose(Image.FLIP_LEFT_RIGHT)
                donor_mask = donor_mask.transpose(Image.FLIP_LEFT_RIGHT)
            donor_img = transforms.Resize((1280, 1280))(donor_img)
            donor_mask = transforms.Resize((1280, 1280), interpolation=InterpolationMode.NEAREST)(donor_mask)
            img, mask = _foreground_copy_paste(
                img, mask, donor_img, donor_mask,
                dilate=self.copy_paste_dilate,
                blur=self.copy_paste_blur,
            )
        sample = {"image": img, "label": mask}
        sample = self.transform(sample)
        inp = sample["image"]
        item = {
            'inp': inp,
            'gt': sample["label"][None],
            'prior': build_damage_prior_from_normalized(inp, multi_channel=self.multi_channel_prior, fft_channel=self.fft_prior)
        }
        if self.style_consistency:
            inp_style = build_style_view_from_normalized(inp, strength=self.style_strength)
            item['inp_style'] = inp_style
            item['prior_style'] = build_damage_prior_from_normalized(inp_style, multi_channel=self.multi_channel_prior, fft_channel=self.fft_prior)
        return item


def _find_processed_image_mask(dataset, sid):
    image_path = None
    for ext in sorted(['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']):
        p = dataset.root_path / dataset.dataset / 'images' / f'{sid}{ext}'
        if p.exists():
            image_path = p
            break
    mask_path = dataset.root_path / dataset.dataset / 'masks' / f'{sid}.png'
    if image_path is None or not image_path.exists():
        raise FileNotFoundError(f'Missing support image for id {sid}')
    if not mask_path.exists():
        raise FileNotFoundError(f'Missing support mask for id {sid}')
    return image_path, mask_path


@register('episodic-train')
class EpisodicTrainDataset(Dataset):
    def __init__(self, dataset, inp_size=None, augment=False, episodes_per_epoch=None,
                 multi_channel_prior=False, fft_prior=False):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.episodes_per_epoch = int(episodes_per_epoch or len(dataset))
        self.multi_channel_prior = multi_channel_prior
        self.fft_prior = fft_prior
        self.transform = transforms.Compose([
                RandomHorizontalFlip(),
                RandomScaleCrop(base_size=self.inp_size, crop_size=self.inp_size),
                RandomGaussianBlur(),
                Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensor(),
            ])

    def __len__(self):
        return self.episodes_per_epoch

    def _transform_pair(self, img, mask):
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        img = transforms.Resize((1280, 1280))(img)
        mask = transforms.Resize((1280, 1280), interpolation=InterpolationMode.NEAREST)(mask)
        sample = self.transform({"image": img, "label": mask})
        inp = sample["image"]
        return inp, sample["label"][None]

    def __getitem__(self, idx):
        q_idx = idx % len(self.dataset)
        s_idx = random.randrange(len(self.dataset))
        if len(self.dataset) > 1:
            while s_idx == q_idx:
                s_idx = random.randrange(len(self.dataset))
        q_img, q_mask = self.dataset[q_idx]
        s_img, s_mask = self.dataset[s_idx]
        q_inp, q_gt = self._transform_pair(q_img, q_mask)
        s_inp, s_gt = self._transform_pair(s_img, s_mask)
        return {
            'inp': q_inp,
            'gt': q_gt,
            'prior': build_damage_prior_from_normalized(q_inp, multi_channel=self.multi_channel_prior, fft_channel=self.fft_prior),
            'support_inp': s_inp.unsqueeze(0),
            'support_gt': s_gt.unsqueeze(0),
        }


@register('fss-val')
class FewShotValDataset(Dataset):
    def __init__(self, dataset, inp_size=None, augment=False, support_split='train',
                 support_k=1, support_seed=2041, multi_channel_prior=False,
                 fft_prior=False):
        self.dataset = dataset
        self.inp_size = inp_size
        self.multi_channel_prior = multi_channel_prior
        self.fft_prior = fft_prior
        self.img_transform = transforms.Compose([
                transforms.Resize((inp_size, inp_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
        self.mask_transform = transforms.Compose([
                transforms.Resize((inp_size, inp_size), interpolation=Image.NEAREST),
                transforms.ToTensor(),
            ])
        self.rgb_transform = transforms.Compose([
                transforms.Resize((inp_size, inp_size), interpolation=Image.NEAREST),
                transforms.ToTensor(),
            ])
        split_path = self.dataset.root_path / self.dataset.dataset / 'splits' / f'{support_split}.txt'
        support_ids = [line.strip() for line in split_path.read_text().splitlines() if line.strip()]
        rng = random.Random(int(support_seed))
        support_k = min(int(support_k), len(support_ids))
        self.support_ids = rng.sample(support_ids, support_k)
        support_items = []
        for sid in self.support_ids:
            image_path, mask_path = _find_processed_image_mask(self.dataset, sid)
            img = Image.open(image_path).convert('RGB')
            mask = Image.open(mask_path).convert('L')
            inp = self.img_transform(img)
            support_items.append((inp, self.mask_transform(mask)))
        self.support_inp = torch.stack([x[0] for x in support_items], dim=0)
        self.support_gt = torch.stack([x[1] for x in support_items], dim=0)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, mask = self.dataset[idx]
        w, h = img.size
        original_shape = (h, w)
        name = str(idx)
        if hasattr(self.dataset, 'get_name'):
            name = self.dataset.get_name(idx)
        inp = self.img_transform(img)
        return {
            'inp': inp,
            'gt': self.mask_transform(mask),
            'inp_rgb': self.rgb_transform(img),
            'prior': build_damage_prior_from_normalized(inp, multi_channel=self.multi_channel_prior, fft_channel=self.fft_prior),
            'support_inp': self.support_inp,
            'support_gt': self.support_gt,
            'name': name,
            'shape': original_shape,
        }
