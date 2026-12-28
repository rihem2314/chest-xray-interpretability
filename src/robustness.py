import pandas as pd
import torch
from tqdm.auto import tqdm

def occlude(images, width=22):
    if not 0 < width < images.shape[-1] // 2:
        raise ValueError('Invalid mask width')
    fill = images.mean(dim=(2, 3), keepdim=True)
    border, center = images.clone(), images.clone()
    middle = images.shape[-1] // 2
    border[..., :width] = fill
    border[..., -width:] = fill
    center[..., middle-width:middle+width] = fill
    return border, center

def evaluate_occlusion(model, loader, device, name):
    model.eval()
    records = []
    with torch.inference_mode():
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device)
            border, center = occlude(images)
            probs = [model(x).softmax(1)[:, 1].cpu().tolist() for x in (images, border, center)]
            for label, p, b, c in zip(labels.tolist(), *probs):
                records.append({'Model': name, 'Label': label, 'Original': p, 'Border': b, 'Center': c})
    df = pd.DataFrame(records)
    for region in ('Border', 'Center'):
        df[f'{region}_Change'] = df[region] - df.Original
        df[f'{region}_Sensitivity'] = df[f'{region}_Change'].abs()
        df[f'{region}_Flip'] = (df[region] > 0.5) != (df.Original > 0.5)
    for condition in ('Original', 'Border', 'Center'):
        df[f'{condition}_Correct'] = (df[condition] > 0.5).astype(int) == df.Label
    return df
