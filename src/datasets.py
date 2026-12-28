from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

CLASSES = ("NORMAL", "PNEUMONIA")
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

def load_splits(root=Path('.')):
    directory = Path(root) / 'results' / 'splits'
    frames = tuple(pd.read_csv(directory / f'{name}.csv') for name in ('train', 'validation', 'test'))
    for frame in frames:
        if not {'Class', 'Filename'}.issubset(frame.columns):
            raise ValueError('Split manifest must contain Class and Filename')
        if not frame['Class'].isin(CLASSES).all() or frame.duplicated(['Class', 'Filename']).any():
            raise ValueError('Unexpected label or duplicate image in manifest')
    if set(zip(frames[0].Class, frames[0].Filename)) & set(zip(frames[1].Class, frames[1].Filename)):
        raise ValueError('Train/validation overlap')
    return frames

class PneumoniaDataset(Dataset):
    def __init__(self, dataframe, root_dir, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.root_dir = Path(root_dir)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        with Image.open(self.root_dir / row['Class'] / row['Filename']) as img:
            image = img.copy()
        return self.transform(image) if self.transform else image, CLASS_TO_IDX[row['Class']]

class SegmentedPneumoniaDataset(PneumoniaDataset):
    def __init__(self, dataframe, root_dir, mask_dir, transform=None):
        super().__init__(dataframe, root_dir, transform)
        self.mask_dir = Path(mask_dir)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        with Image.open(self.root_dir / row['Class'] / row['Filename']) as img:
            image = img.convert('L')
        path = self.mask_dir / row['Class'] / Path(row['Filename']).with_suffix('.png')
        with Image.open(path) as img:
            mask = img.convert('L')
        values = np.asarray(mask)
        if values.shape != (512, 512) or not np.isin(values, [0, 255]).all():
            raise ValueError(f'Invalid binary mask: {path}')
        coverage = (values > 0).mean()
        if 0.10 <= coverage <= 0.75:
            mask = mask.resize(image.size, Image.Resampling.NEAREST)
            image = Image.composite(image, Image.new('L', image.size, 0), mask)
        return self.transform(image) if self.transform else image, CLASS_TO_IDX[row['Class']]

class RandomBorderMask:
    def __init__(self, p=0.5, min_width=8, max_width=24):
        self.p, self.min_width, self.max_width = p, min_width, max_width

    def __call__(self, image):
        if torch.rand(()).item() >= self.p:
            return image
        w = torch.randint(self.min_width, self.max_width + 1, (1,)).item()
        image = image.clone()
        fill = image.mean(dim=(1, 2), keepdim=True)
        image[:, :, :w] = fill
        image[:, :, -w:] = fill
        return image

def make_transform(training=False, robust=False):
    steps = [transforms.Grayscale(3), transforms.Resize((224, 224))]
    if training:
        steps += [transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05),
                  interpolation=transforms.InterpolationMode.BILINEAR, fill=0),
                  transforms.ColorJitter(brightness=0.1, contrast=0.1)]
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    if training and robust:
        steps.append(RandomBorderMask())
    return transforms.Compose(steps)

def make_loader(frame, root_dir, training=False, robust=False, mask_dir=None, batch_size=16, seed=42):
    transform = make_transform(training, robust)
    ds = (PneumoniaDataset(frame, root_dir, transform) if mask_dir is None else
          SegmentedPneumoniaDataset(frame, root_dir, mask_dir, transform))
    sampler = None
    if training:
        labels = torch.tensor(frame['Class'].map(CLASS_TO_IDX).to_numpy(), dtype=torch.long)
        counts = torch.bincount(labels, minlength=2)
        if (counts == 0).any():
            raise ValueError('Both training classes required')
        weights = (1.0 / counts.float())[labels]
        sampler = WeightedRandomSampler(weights, len(ds), replacement=True,
                                       generator=torch.Generator().manual_seed(seed))
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, shuffle=False, num_workers=0)
