import os
import random

import albumentations as A
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile

from uilts.aug import group1_aug_train, random_erasing

ImageFile.LOAD_TRUNCATED_IMAGES = True


MEAN = np.array((0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0), dtype=np.float32)
STD = np.array((0.229 * 255.0, 0.224 * 255.0, 0.225 * 255.0), dtype=np.float32)


class ImageTransform:
    """Resize, optional augmentation, ImageNet normalization, HWC -> CHW float32.

    Normalization stays on the 0-255 scale, matching the MindSpore pipeline
    (mean/std were already multiplied by 255).
    """

    def __init__(self, input_size=(224, 224), aug="test"):
        if isinstance(input_size, int):
            input_size = (input_size, input_size)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.aug = aug

    def __call__(self, img):
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        img = img.convert("RGB")
        # PIL size is (width, height); config size is (height, width).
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


def build_image_dataset(root_dir, video_list, mos_list=None, sample=5):
    image_list = []
    mos_list_image = []
    for i, video in enumerate(video_list):
        images = os.listdir(os.path.join(root_dir, video))
        images = [img for img in images if (img[-4:] == ".png" or img[-4:] == ".jpg")]
        images.sort()

        if isinstance(sample, int):
            if len(images) < sample:
                sample = len(images)
            image_sampled = random.sample(images, sample)
            for image in image_sampled:
                image_list.append(os.path.join(root_dir, video, image))
                if mos_list is not None:
                    mos_list_image.append(mos_list[i])
        elif isinstance(sample, list):
            for p in sample:
                idx_sampled = int(len(images) * p)
                image_list.append(os.path.join(root_dir, video, images[idx_sampled]))
                if mos_list is not None:
                    mos_list_image.append(mos_list[i])

    return image_list, mos_list_image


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


class DFGCFrameDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, label_file, crop_file=None, crop_ratio=1.0, sample=5, extra_data=None, aug="test"):
        self.aug = aug
        self.root_dir = root_dir
        self.crop_df = pd.read_csv(crop_file) if crop_file is not None else None
        self.crop_ratio = crop_ratio

        label_dfgc = pd.read_csv(label_file)
        video_list_dfgc = list(label_dfgc["file"])
        video_list_dfgc = [v.replace(".mp4", "").replace("/", "_frame/") for v in video_list_dfgc]
        mos_list_dfgc = list(label_dfgc["mos"])

        self.img_list = []
        self.mos_list = []

        image_list_dfgc, mos_image_list_dfgc = build_image_dataset(root_dir, video_list_dfgc, mos_list_dfgc, sample=sample)

        if self.crop_df is not None:
            if "video_path" in self.crop_df.keys():
                self.crop_type = "video"
            elif "image_path" in self.crop_df.keys():
                self.crop_type = "image"
                crop_list = list(self.crop_df["image_path"])
                keep = []
                for i, img in enumerate(image_list_dfgc):
                    img_ = img.replace("_frame", "").replace(self.root_dir + "/", "")
                    if img_ not in crop_list:
                        pass
                    elif self.crop_df["x"][crop_list.index(img_)] == -1:
                        pass
                    else:
                        keep.append(i)
                image_list_dfgc = [image_list_dfgc[j] for j in keep]
                mos_image_list_dfgc = [mos_image_list_dfgc[j] for j in keep]

        self.img_list += image_list_dfgc
        self.mos_list += mos_image_list_dfgc

        if extra_data is not None:
            extra_file = pd.read_csv(extra_data)
            video_list_extra = list(extra_file["file"])
            mos_list_extra = list(extra_file["mos"])
            image_list_extra, mos_image_list_extra = build_image_dataset(
                root_dir, video_list_extra, mos_list_extra, sample=sample
            )
            self.img_list += image_list_extra
            self.mos_list += mos_image_list_extra

    def __getitem__(self, index):
        img_path = self.img_list[index]
        img = Image.open(img_path)
        if self.aug == "group1":
            img = group1_aug_train(img)

        if self.crop_df is not None:
            rel_path = img_path.replace("_frame", "").replace(self.root_dir + "/", "")
            if self.crop_type == "video":
                video_path = rel_path.split("/")[0] + "/" + rel_path.split("/")[1]
                crop_idx = list(self.crop_df["video_path"]).index(video_path)
            elif self.crop_type == "image":
                crop_idx = list(self.crop_df["image_path"]).index(rel_path)
            x = list(self.crop_df["x"])[crop_idx]
            y = list(self.crop_df["y"])[crop_idx]
            w = list(self.crop_df["w"])[crop_idx]
            h = list(self.crop_df["h"])[crop_idx]
            try:
                img = img.crop(_crop_box(img, x, y, w, h, self.crop_ratio))
            except Exception:
                print(rel_path)
                print(x, y, w, h)

        if len(self.mos_list) == len(self.img_list):
            label = self.mos_list[index]
        else:
            label = None
        return img, label

    def __len__(self):
        return len(self.img_list)


class DFGCFrameTestDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, label_file, crop_file=None, crop_ratio=1.0, sample=5):
        self.root_dir = root_dir

        label_dfgc = pd.read_csv(label_file, names=["file"])
        video_list_dfgc = list(label_dfgc["file"])
        video_list_dfgc = [v.replace("/", "_frame/").replace(".mp4", "") for v in video_list_dfgc]

        image_list_dfgc, _ = build_image_dataset(root_dir, video_list_dfgc, None, sample=sample)

        self.crop_df = pd.read_csv(crop_file) if crop_file is not None else None
        self.crop_ratio = crop_ratio
        if self.crop_df is not None:
            if "video_path" in self.crop_df.keys():
                self.crop_type = "video"
            elif "image_path" in self.crop_df.keys():
                self.crop_type = "image"
                crop_list = list(self.crop_df["image_path"])
                keep = []
                for i, img in enumerate(image_list_dfgc):
                    img_ = img.replace("_frame", "").replace(self.root_dir + "/", "")
                    if img_ not in crop_list:
                        pass
                    elif self.crop_df["x"][crop_list.index(img_)] == -1:
                        pass
                    else:
                        keep.append(i)
                image_list_dfgc = [image_list_dfgc[j] for j in keep]

        self.img_list = list(image_list_dfgc)

    def __getitem__(self, index):
        img_path = self.img_list[index]
        img = Image.open(img_path)
        returned_path = img_path

        if self.crop_df is not None:
            returned_path = img_path.replace("_frame", "").replace(self.root_dir + "/", "")
            if "video_path" in self.crop_df.keys():
                video_path = returned_path.split("/")[0] + "/" + returned_path.split("/")[1]
                crop_idx = list(self.crop_df["video_path"]).index(video_path)
            elif "image_path" in self.crop_df.keys():
                crop_idx = list(self.crop_df["image_path"]).index(returned_path)
            x = list(self.crop_df["x"])[crop_idx]
            y = list(self.crop_df["y"])[crop_idx]
            w = list(self.crop_df["w"])[crop_idx]
            h = list(self.crop_df["h"])[crop_idx]
            img = img.crop(_crop_box(img, x, y, w, h, self.crop_ratio))

        return img, returned_path

    def __len__(self):
        return len(self.img_list)


class TransformSubset(torch.utils.data.Dataset):
    """Apply a transform to a random_split subset. Labels become float32 tensors."""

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
