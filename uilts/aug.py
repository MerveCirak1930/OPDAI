import random

import albumentations as A
import cv2
import numpy as np
from PIL import Image


def group1_aug_train(img):
    """PIL in, PIL out. Same two coin-flips as the original imgaug pipeline."""
    img = np.array(img)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)

    if np.random.randint(2):
        shift = np.random.uniform(-40, 40, size=(1, 1, img.shape[2])).astype(np.float32)
        img = np.clip(img.astype(np.float32) + shift, 0, 255)
        gamma = float(np.random.uniform(0.5, 1.5))
        img = np.clip((img / 255.0) ** gamma * 255.0, 0, 255).astype(np.uint8)
    else:
        img = img.astype(np.uint8)

    if np.random.randint(2):
        scale = float(np.random.random() * (1.05 - 0.9) + 0.9)
        translate_percent = float(np.random.random() * (0.08 - (-0.08)) + (-0.08))
        rotate = float(np.random.random() * (15 - (-15)) + (-15))
        aug = A.Affine(
            scale=scale,
            translate_percent={"x": translate_percent, "y": translate_percent},
            rotate=rotate,
            border_mode=cv2.BORDER_REFLECT_101,
            p=1.0,
        )
        img = aug(image=img)["image"]

    return Image.fromarray(img)


def random_erasing(img, scale=(0.01, 0.05), ratio=(0.5, 0.5), value=0, prob=0.5, max_attempts=10):
    """MindSpore vision.RandomErasing on an HWC uint8 array."""
    if random.random() > prob:
        return img
    h, w = img.shape[:2]
    area = h * w
    out = img.copy()
    for _ in range(max_attempts):
        target = random.uniform(scale[0], scale[1]) * area
        aspect = random.uniform(ratio[0], ratio[1])
        eh = int(round(np.sqrt(target * aspect)))
        ew = int(round(np.sqrt(target / aspect)))
        if eh < h and ew < w and eh > 0 and ew > 0:
            y = random.randint(0, h - eh)
            x = random.randint(0, w - ew)
            out[y : y + eh, x : x + ew] = value
            return out
    return img
