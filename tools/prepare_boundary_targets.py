"""Build binary morphological boundary targets for both experiment datasets."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


DATA_ROOT = Path(__file__).resolve().parents[1] / 'data'
SPLITS = {'SUIM': Path('splits'), 'USEG': Path('ImageSets/Segmentation')}


def build_targets(dataset, split_dir):
    source = DATA_ROOT / dataset
    target = source / 'boundary'
    target.mkdir(exist_ok=True)
    kernel = np.ones((3, 3), dtype=np.uint8)
    samples = set()
    for split in ('train.txt', 'val.txt'):
        samples.update((source / split_dir / split).read_text(encoding='utf-8-sig').split())
    for sample in sorted(samples):
        filename = f'{sample}.png'
        with Image.open(source / 'Segmentation' / filename) as image:
            mask = (np.asarray(image) > 0).astype(np.uint8)
        boundary = cv2.dilate(mask, kernel) - cv2.erode(mask, kernel)
        Image.fromarray(boundary * 255).save(target / filename)
    print(dataset, len(samples), 'boundary targets')


if __name__ == '__main__':
    for name, path in SPLITS.items():
        build_targets(name, path)
