import os
import random

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile

from uilts.aug import group1_aug_train, random_erasing

ImageFile.LOAD_TRUNCATED_IMAGES = True

MEAN = np.array((0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0), dtype=np.float32)
STD = np.array((0.229 * 255.0, 0.224 * 255.0, 0.225 * 255.0), dtype=np.float32)


class ImageTransform:
    def __init__(self, input_size=(224, 224), aug="test"):
        if isinstance(input_size, int):
            input_size = (input_size, input_size)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.aug = aug

    def __call__(self, img):
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        img = img.convert("RGB")
        img = img.resize((self.input_size[1], self.input_size[0]), Image.Resampling.BILINEAR)
        arr = np.asarray(img)
        if self.aug == "group1":
            arr = random_erasing(arr, scale=(0.01, 0.05), ratio=(0.5, 0.5), value=0)
            if random.random() < 0.5:
                arr = np.ascontiguousarray(arr[:, ::-1])
        elif self.aug == "group1_test":
            if random.random() < 0.5:
                arr = np.ascontiguousarray(arr[:, ::-1])
        elif self.aug == "group2":
            if random.random() < 0.5:
                arr = np.ascontiguousarray(arr[:, ::-1])
            geo = A.Compose(
                [
                    A.Affine(
                        rotate=(-5, 5),
                        translate_percent={"x": (-0.04, 0.04), "y": (-0.04, 0.04)},
                        scale=1.04,
                        shear=0,
                        p=1.0,
                    ),
                    A.Rotate(limit=(90, 90), border_mode=0, p=1.0),
                ]
            )
            arr = geo(image=arr)["image"]
        elif self.aug != "test":
            raise ValueError(f"unknown augmentation: {self.aug}")

        arr = arr.astype(np.float32)
        arr = (arr - MEAN) / STD
        chw = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(np.ascontiguousarray(chw))


def build_transform(input_size=(224, 224), aug="test"):
    return ImageTransform(input_size=input_size, aug=aug)


def _crop_box(img, x, y, w, h, crop_ratio):
    if not isinstance(crop_ratio, float):
        crop_ratio = random.uniform(crop_ratio[0], crop_ratio[1])
    if x > 1:
        xc, yc = x + w / 2, y + h / 2
        bbox = (xc - w * crop_ratio / 2, yc - w * crop_ratio / 2, xc + w * crop_ratio / 2, yc + h * crop_ratio / 2)
    else:
        weight, hight = img.size
        w = w * weight * crop_ratio / 2
        h = h * hight * crop_ratio / 2
        xc, yc = x * weight + w / 2, y * hight + h / 2
        bbox = (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)
    return bbox


def _read_video_frame(video_path, frame_idx):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return Image.new("RGB", (256, 256))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total > 0 and frame_idx >= total:
        frame_idx = max(0, total - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        return Image.new("RGB", (256, 256))
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame_rgb)


def _build_from_mp4_and_crop(root_dir, video_files, mos_values=None, crop_df=None, sample=5):
    samples = []
    crop_by_video = {}
    if crop_df is not None:
        if "image_path" in crop_df.columns:
            for row in crop_df.itertuples(index=False):
                if row.x == -1:
                    continue
                parts = str(row.image_path).split("/")
                vid_key = f"{parts[0]}/{parts[1]}.mp4"
                frame_num = int(os.path.splitext(parts[2])[0])
                crop_by_video.setdefault(vid_key, []).append((frame_num, str(row.image_path), (row.x, row.y, row.w, row.h)))
        elif "video_path" in crop_df.columns:
            for row in crop_df.itertuples(index=False):
                if row.x == -1:
                    continue
                crop_by_video[str(row.video_path)] = (row.x, row.y, row.w, row.h)

    for idx, v_rel in enumerate(video_files):
        mp4_rel = v_rel.replace("/", "_frame/")
        mp4_full = os.path.join(root_dir, mp4_rel)
        if not os.path.exists(mp4_full):
            continue
        mos = mos_values[idx] if mos_values is not None else None

        if crop_df is not None and "image_path" in crop_df.columns:
            entries = crop_by_video.get(v_rel, [])
            if not entries:
                continue
            if isinstance(sample, int):
                chosen = random.sample(entries, min(sample, len(entries)))
            elif isinstance(sample, list):
                chosen = [entries[min(int(len(entries) * p), len(entries) - 1)] for p in sample]
            else:
                chosen = entries
            for frame_num, rel_img_path, bbox in chosen:
                samples.append((mp4_full, frame_num, rel_img_path, bbox, mos))
        else:
            bbox = crop_by_video.get(v_rel, None) if crop_df is not None else None
            n = sample if isinstance(sample, int) else len(sample)
            for k in range(n):
                frame_num = k * 15
                rel_img_path = f"{v_rel.replace('.mp4', '')}/{frame_num:03d}.png"
                samples.append((mp4_full, frame_num, rel_img_path, bbox, mos))
    return samples


class DFGCFrameDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, label_file, crop_file=None, crop_ratio=1.0, sample=5, extra_data=None, aug="test"):
        self.aug = aug
        self.root_dir = root_dir
        self.crop_df = pd.read_csv(crop_file) if crop_file is not None else None
        self.crop_ratio = crop_ratio

        label_dfgc = pd.read_csv(label_file)
        self.samples = _build_from_mp4_and_crop(
            root_dir, list(label_dfgc["file"]), list(label_dfgc["mos"]), self.crop_df, sample=sample
        )

        if extra_data is not None:
            extra_file = pd.read_csv(extra_data)
            self.samples += _build_from_mp4_and_crop(
                root_dir, list(extra_file["file"]), list(extra_file["mos"]), self.crop_df, sample=sample
            )

    def __getitem__(self, index):
        mp4_full, frame_num, _, bbox, label = self.samples[index]
        img = _read_video_frame(mp4_full, frame_num)
        if self.aug == "group1":
            img = group1_aug_train(img)
        if bbox is not None:
            x, y, w, h = bbox
            try:
                img = img.crop(_crop_box(img, x, y, w, h, self.crop_ratio))
            except Exception:
                pass
        return img, label

    def __len__(self):
        return len(self.samples)


class DFGCFrameTestDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, label_file, crop_file=None, crop_ratio=1.0, sample=5):
        self.root_dir = root_dir
        self.crop_df = pd.read_csv(crop_file) if crop_file is not None else None
        self.crop_ratio = crop_ratio

        label_dfgc = pd.read_csv(label_file, names=["file"])
        self.samples = _build_from_mp4_and_crop(
            root_dir, list(label_dfgc["file"]), None, self.crop_df, sample=sample
        )

    def __getitem__(self, index):
        mp4_full, frame_num, rel_img_path, bbox, _ = self.samples[index]
        img = _read_video_frame(mp4_full, frame_num)
        if bbox is not None:
            x, y, w, h = bbox
            try:
                img = img.crop(_crop_box(img, x, y, w, h, self.crop_ratio))
            except Exception:
                pass
        return img, rel_img_path

    def __len__(self):
        return len(self.samples)


class TransformSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform, with_path=False):
        self.subset = subset
        self.transform = transform
        self.with_path = with_path

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        sample = self.subset[index]
        img, second = sample[0], sample[1]
        img = self.transform(img)
        if self.with_path:
            return img, second
        return img, torch.tensor(second, dtype=torch.float32)
