import argparse
import logging
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

import swintransformerv2 as sv2
from configs import data_config, train_config
from datasets import DFGCFrameDataset, TransformSubset, build_transform
from loss import LossList
from uilts.count import EarlyStop, correlation_from_batches, mse_score
from uilts.lr_scheduler import MultiStepLR, WarmupCosineSchedule


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("train")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def load_checkpoint(network, path, device):
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        state = torch.load(path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "state_dict" in state and not any(k.endswith("weight") for k in state):
        state = state["state_dict"]
    network.load_state_dict(state)


@torch.no_grad()
def evaluate(network, loader, device):
    network.eval()
    preds, gts = [], []
    for imgs, mos in loader:
        imgs = imgs.to(device, non_blocking=True)
        pred = network(imgs)
        preds.append(pred.detach().float().cpu().view(-1))
        gts.append(mos.view(-1).float().cpu())
    if not preds:
        return {"MSE": float("nan"), "corr": {"PLCC": float("nan")}}
    pred = torch.cat(preds)
    gt = torch.cat(gts)
    return {"MSE": mse_score(pred, gt), "corr": correlation_from_batches(pred, gt)}


def train(args):
    os.makedirs(args.log_output, exist_ok=True)
    logger.info("starting training script")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("device: %s", device)

    dataset_generator = DFGCFrameDataset(
        args.root_dir,
        args.label_file,
        args.crop_file,
        crop_ratio=args.crop_ratio,
        sample=args.sample,
        extra_data=args.extra_data,
    )
    n_total = len(dataset_generator)
    n_train = int(n_total * 0.8)
    n_val = n_total - n_train
    train_subset, val_subset = random_split(
        dataset_generator, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )
    train_set = TransformSubset(train_subset, build_transform(input_size=args.image_size, aug=args.data_augmentation))
    val_set = TransformSubset(val_subset, build_transform(input_size=args.image_size, aug=args.data_augmentation))

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=device.type == "cuda"
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False, drop_last=True, num_workers=4, pin_memory=device.type == "cuda"
    )
    num_batches = len(train_loader)
    logger.info("dataset loaded, train set size:%d, val set size:%d", num_batches, len(val_loader))

    network = build_network(args.image_size).to(device)
    if args.ckpt:
        load_checkpoint(network, args.ckpt, device)
    logger.info("model loaded")

    criterion = LossList(args.loss_list, args.loss_weight, args.batch_size)
    betas = tuple(args.betas)
    if args.opt == "Adam":
        optimizer = torch.optim.Adam(network.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=betas)
    elif args.opt == "AdamW":
        optimizer = torch.optim.AdamW(network.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=betas)
    else:
        raise ValueError(args.opt)

    if args.scheduler == "MultiStep":
        lr_scheduler = MultiStepLR(optimizer, milestones=args.mile_stone, gamma=args.gamma)
    elif args.scheduler == "WarmupCos":
        total_steps = num_batches * args.total_epoches
        warmup_step = num_batches * args.warmup if args.warmup_type == "epoch" else args.warmup
        start_step = num_batches * args.start_epoch
        lr_scheduler = WarmupCosineSchedule(optimizer, warmup_step, total_steps, args.lr, start_step=start_step)
    else:
        raise ValueError(args.scheduler)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(args.save_path, exist_ok=True)
    save_every = max(1, int(num_batches * 0.5))
    log_every = max(1, num_batches // 5)
    kept = []
    best_plcc = -1.0
    if args.ckpt and os.path.exists(args.ckpt):
        try:
            _ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
            if isinstance(_ck, dict) and "PLCC" in _ck:
                best_plcc = float(_ck["PLCC"])
        except Exception:
            pass
    global_step = 0
    early_stop_step = num_batches * args.earlystop if args.earlystop_type == "epoch" else args.earlystop
    early_stop = EarlyStop(early_stop_step)
    sota_path = os.path.join(args.save_path, "sota.pth")

    for epoch in range(args.start_epoch, args.total_epoches):
        network.train()
        epoch_start = time.time()
        running = 0.0
        stop = False
        for step, (imgs, mos) in enumerate(train_loader, start=1):
            if isinstance(lr_scheduler, WarmupCosineSchedule):
                lr_scheduler.apply()
            imgs = imgs.to(device, non_blocking=True)
            mos = mos.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                pred = network(imgs)
                loss = criterion(pred.float(), mos.float())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running += float(loss.detach())
            global_step += 1
            if step % log_every == 0:
                logger.info(
                    "epoch %d step %d/%d loss %.6f lr %.8f",
                    epoch + 1,
                    step,
                    num_batches,
                    running / log_every,
                    optimizer.param_groups[0]["lr"],
                )
                logger.info("time for last %d steps: %.2fs", log_every, time.time() - epoch_start)
                running = 0.0
                epoch_start = time.time()

            if global_step % save_every == 0:
                ckpt_path = os.path.join(args.save_path, f"epoch_{epoch + 1}_step_{global_step}.pth")
                torch.save(network.state_dict(), ckpt_path)
                kept.append(ckpt_path)
                while len(kept) > 20:
                    old = kept.pop(0)
                    if os.path.exists(old):
                        os.remove(old)

            if early_stop.step():
                stop = True
                break

        eval_result = evaluate(network, val_loader, device)
        logger.info(
            "Epoch %d Eval -> MSE: %.6f | R2: %.6f | PLCC: %.6f | SRCC: %.6f",
            epoch + 1,
            eval_result["MSE"],
            eval_result["corr"]["R2"],
            eval_result["corr"]["PLCC"],
            eval_result["corr"]["SRCC"],
        )
        plcc = eval_result["corr"]["PLCC"]
        if plcc == plcc and plcc > best_plcc:
            best_plcc = plcc
            torch.save(
                {"state_dict": network.state_dict(), "epoch": epoch + 1, "PLCC": plcc},
                sota_path,
            )
            print("sota model updated")

        if isinstance(lr_scheduler, MultiStepLR):
            lr_scheduler.on_epoch_end(epoch + 1)
        if stop:
            break


if __name__ == "__main__":
    set_seed(42)
    parser = argparse.ArgumentParser(parents=[train_config.build_parser(), data_config.build_parser()])
    args = parser.parse_args()
    train(args)
