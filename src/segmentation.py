from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm

def load_segmenter(device):
    import torchxrayvision as xrv
    return xrv.baseline_models.chestx_det.PSPNet().to(device).eval()

def segment_batch(model, paths, device):
    images = []
    for path in paths:
        with Image.open(path) as im:
            images.append(np.asarray(im.convert('L').resize((512,512), Image.Resampling.BILINEAR), dtype=np.float32)/255)
    x = (torch.from_numpy(np.stack(images)).unsqueeze(1) * 2048 - 1024).to(device)
    with torch.inference_mode():
        p = model(x).sigmoid()
    left, right = [model.targets.index(name) for name in ('Left Lung','Right Lung')]
    return ((p[:,left] > 0.5) | (p[:,right] > 0.5)).cpu().numpy()

def generate_masks(model, dataframe, root_dir, mask_dir, device, batch_size=1):
    pending = []
    for _, row in dataframe.iterrows():
        rel = Path(row['Class']) / row['Filename']
        dest = Path(mask_dir) / rel.with_suffix('.png')
        if not dest.exists():
            pending.append((Path(root_dir)/rel, dest))
    for start in tqdm(range(0,len(pending),batch_size)):
        batch = pending[start:start+batch_size]
        masks = segment_batch(model, [p for p,d in batch], device)
        for (_, dest), mask in zip(batch, masks):
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix('.tmp.png')
            Image.fromarray(mask.astype(np.uint8)*255).save(temp)
            temp.replace(dest)

def mask_quality(frame, mask_dir):
    records = []
    for _, row in frame.iterrows():
        path = Path(mask_dir)/row['Class']/Path(row['Filename']).with_suffix('.png')
        with Image.open(path) as im:
            mask = np.array(im)
        if mask.shape != (512,512) or not np.isin(mask,[0,255]).all():
            raise ValueError(f'Invalid mask {path}')
        coverage = (mask > 0).mean()
        records.append({'Class':row['Class'],'Filename':row['Filename'],'Coverage':coverage,'Fallback':not 0.10 <= coverage <= 0.75})
    return pd.DataFrame(records)

def mask_features(frame, mask_dir):
    features, labels = [], []
    for _, row in frame.iterrows():
        path = Path(mask_dir)/row['Class']/Path(row['Filename']).with_suffix('.png')
        with Image.open(path) as im:
            features.append((np.asarray(im.convert('L').resize((16,16),Image.Resampling.BOX), dtype=np.float32)/255).flatten())
        labels.append(int(row['Class']=='PNEUMONIA'))
    return np.array(features), np.array(labels)
