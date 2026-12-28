"""Reconstruct development manifests if original exports are unavailable.
The historical run used filesystem iteration order, which was not recorded.
This deterministic reconstruction may produce different fold membership.
"""
from pathlib import Path
import argparse
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    args = p.parse_args()
    root = args.root
    out = root / 'results' / 'splits'
    data = root / 'data' / 'chest_xray'
    names = ('train', 'validation', 'test')
    if any((out / f'{name}.csv').exists() for name in names):
        raise SystemExit('Existing manifest(s) found. Keep the original exports; no overwrite performed.')
    def manifest(split, metadata=False):
        records = []
        for label in ('NORMAL', 'PNEUMONIA'):
            for path in sorted((data / split / label).glob('*.jpeg')):
                row = {'Filename': path.name, 'Class': label}
                if metadata:
                    with Image.open(path) as im:
                        w,h = im.size
                        row.update(Width=w, Height=h, Mode=im.mode, AspectRatio=w/h, Pixels=w*h)
                records.append(row)
        return pd.DataFrame(records)
    original = manifest('train', True)
    test = manifest('test')
    if len(original) != 5216 or len(test) != 624:
        raise ValueError(f'Unexpected dataset size: {len(original)} train, {len(test)} test')
    pattern = r'^(person\d+|(?:NORMAL2-)?IM-\d+)[_-]'
    original['GroupCandidate'] = original.Filename.str.extract(pattern, expand=False)
    test_groups = test.Filename.str.extract(pattern, expand=False)
    if original.GroupCandidate.isna().any() or test_groups.isna().any():
        raise ValueError('Unrecognized candidate identifier')
    dev = original.loc[~original.GroupCandidate.isin(set(test_groups))].copy()
    fold = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr, va = next(fold.split(dev[['Width','Height','AspectRatio']], dev.Class, groups=dev.GroupCandidate))
    out.mkdir(parents=True, exist_ok=True)
    for name, df in zip(names, (dev.iloc[tr],dev.iloc[va],test)):
        df.to_csv(out/f'{name}.csv', index=False)
        print(name, len(df))
    print('Reconstructed manifests are not guaranteed to match historical checkpoints. Retrain on these splits.')

if __name__ == '__main__':
    main()
