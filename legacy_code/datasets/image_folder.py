import os
import json
import csv
from pathlib import Path
from PIL import Image

import pickle
import imageio
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import random
from datasets import register


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@register('image-folder')
class ImageFolder(Dataset):
    def __init__(self, path,  split_file=None, split_key=None, first_k=None, size=None,
                 repeat=1, cache='none', mask=False):
        self.repeat = repeat
        self.cache = cache
        self.path = path
        self.Train = False
        self.split_key = split_key

        self.size = size
        self.mask = mask
        if self.mask:
            self.img_transform = transforms.Compose([
                transforms.Resize((self.size, self.size), interpolation=Image.NEAREST),
                transforms.ToTensor(),
            ])
        else:
            self.img_transform = transforms.Compose([
                transforms.Resize((self.size, self.size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])

        if split_file is None:
            filenames = sorted(os.listdir(path))
        else:
            with open(split_file, 'r') as f:
                filenames = json.load(f)[split_key]
        if first_k is not None:
            filenames = filenames[:first_k]

        self.filenames = list(filenames)
        self.files = []

        for filename in filenames:
            file = os.path.join(path, filename)
            self.append_file(file)

    def append_file(self, file):
        if self.cache == 'none':
            self.files.append(file)
        elif self.cache == 'in_memory':
            self.files.append(self.img_process(file))

    def __len__(self):
        return len(self.files) * self.repeat

    def __getitem__(self, idx):
        x = self.files[idx % len(self.files)]

        if self.cache == 'none':
            return self.img_process(x)
        elif self.cache == 'in_memory':
            return x

    def img_process(self, file):
        if self.mask:
            return Image.open(file).convert('L')
        else:
            return Image.open(file).convert('RGB')

    def get_name(self, idx):
        idx = idx % len(self.filenames)
        return os.path.splitext(self.filenames[idx])[0]

@register('paired-image-folders')
class PairedImageFolders(Dataset):

    def __init__(self, root_path_1, root_path_2, **kwargs):
        self.dataset_1 = ImageFolder(root_path_1, **kwargs)
        self.dataset_2 = ImageFolder(root_path_2, **kwargs, mask=True)
        self.files = self.dataset_1.files
        self.filenames = self.dataset_1.filenames

    def __len__(self):
        return len(self.dataset_1)

    def __getitem__(self, idx):
        return self.dataset_1[idx], self.dataset_2[idx]

    def get_name(self, idx):
        return self.dataset_1.get_name(idx)


@register('processed-paired')
class ProcessedPairedDataset(Dataset):
    def __init__(self, root_path, dataset, split, manifest='all_manifest.csv', **kwargs):
        self.root_path = Path(root_path)
        self.dataset = dataset
        self.split = split
        self.cache = kwargs.get('cache', 'none')
        self.split_key = kwargs.get('split_key', split)

        split_path = self.root_path / dataset / 'splits' / f'{split}.txt'
        if not split_path.exists():
            raise FileNotFoundError(f'Missing split file: {split_path}')

        ids = [line.strip() for line in split_path.read_text().splitlines() if line.strip()]
        manifest_path = self.root_path / manifest
        manifest_rows = {}
        if manifest_path.exists():
            with manifest_path.open(newline='') as f:
                for row in csv.DictReader(f):
                    if row.get('dataset') == dataset:
                        manifest_rows[row['id']] = row

        self.samples = []
        for sid in ids:
            image_path = None
            mask_path = None
            row = manifest_rows.get(sid)
            if row is not None:
                image_path = Path(row['image'])
                mask_path = Path(row['mask'])
            if image_path is None or not image_path.exists():
                for ext in sorted(IMG_EXTS):
                    p = self.root_path / dataset / 'images' / f'{sid}{ext}'
                    if p.exists():
                        image_path = p
                        break
            if mask_path is None or not mask_path.exists():
                mask_path = self.root_path / dataset / 'masks' / f'{sid}.png'
            if image_path is None or not image_path.exists():
                raise FileNotFoundError(f'Missing image for id {sid} in {dataset}/{split}')
            if not mask_path.exists():
                raise FileNotFoundError(f'Missing mask for id {sid} in {dataset}/{split}')
            self.samples.append((sid, image_path, mask_path))

        self.filenames = [f'{sid}.png' for sid, _, _ in self.samples]
        self.files = [str(image_path) for _, image_path, _ in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        _, image_path, mask_path = self.samples[idx]
        img = Image.open(image_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        return img, mask

    def get_name(self, idx):
        return self.samples[idx][0]
