import argparse
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import swintransformerv2 as sv2
from configs import test_config
from datasets import DFGCFrameTestDataset, TransformSubset, build_transform
from uilts.view import view_pred_result


def build_network(image_size):
    if isinstance(image_size, (list, tuple)):
        image_size = int(image_size[0])
    return sv2.SwinTransformerV2(
        image_size=image_size,
        in_channels=3,
        num_classes=1,
        window_size=16,
        embed_dim=192,
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
    )


def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label_file = os.path.join(args.label_dir, "test_set" + args.test_phase + ".txt")
    crop_file = None
    if args.crop_file is not None:
        crop_file = os.path.join(args.crop_file, "test_set" + args.test_phase + "_crop_" + args.crop_type + ".csv")

    dataset_generator = DFGCFrameTestDataset(
        args.root_dir, label_file, crop_file, crop_ratio=args.crop_ratio, sample=args.sample
    )
    dataset = TransformSubset(
        dataset_generator,
        build_transform(input_size=args.image_size, aug=args.augmentation),
        with_path=True,
    )

    def collate(batch):
        imgs = torch.stack([item[0] for item in batch], dim=0)
        paths = [item[1] for item in batch]
        return imgs, paths

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=4,
        collate_fn=collate,
    )
    print(f"test set size: {len(loader)}, with batch size {args.batch_size}")

    network = build_network(args.image_size).to(device)
    if args.ckpt is not None:
        state = torch.load(args.ckpt, map_location=device, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        network.load_state_dict(state)
    network.eval()
    print("model loaded...")

    image_path_list = []
    pred_list = []
    with torch.no_grad():
        for imgs, paths in tqdm(loader):
            pred = network(imgs.to(device)).float().cpu().numpy().squeeze()
            if pred.ndim == 0:
                pred = [float(pred)]
            else:
                pred = list(pred)
            pred_list += pred
            image_path_list += list(paths)

    os.makedirs(args.output_path, exist_ok=True)
    view_pred_result(
        image_path_list,
        pred_list,
        label_file,
        args.root_dir,
        output_path=args.output_path,
        phase=args.test_phase,
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    parser = argparse.ArgumentParser(parents=[test_config.build_parser()])
    args = parser.parse_args()
    predict(args)
