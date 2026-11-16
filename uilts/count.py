import numpy as np
import torch
from scipy.stats import spearmanr


class PearsonCorrelation(torch.nn.Module):
    def forward(self, x, y):
        x = x - x.mean()
        y = y - y.mean()
        x_square_sum = x.square().sum()
        y_square_sum = y.square().sum()
        xy_sum = (x * y).sum()
        return xy_sum / torch.sqrt(x_square_sum * y_square_sum)


class SpearmanCorrelation(torch.nn.Module):
    def forward(self, pred, gt):
        pred_np = pred.detach().float().cpu().numpy()
        gt_np = gt.detach().float().cpu().numpy()
        return float(spearmanr(pred_np, gt_np)[0])


class EarlyStop:
    """Stop after ``early_stop_step`` optimizer steps. ``early_stop_step <= 0`` disables it."""

    def __init__(self, early_stop_step: int):
        self.early_stop_step = early_stop_step
        self.total_steps = 0

    def step(self) -> bool:
        self.total_steps += 1
        if self.early_stop_step > 0 and self.total_steps > self.early_stop_step:
            print(f"early stop at the {self.total_steps - 1} th step")
            return True
        return False


def correlation_from_batches(pred: torch.Tensor, gt: torch.Tensor):
    plcc = PearsonCorrelation()(pred.view(-1).float(), gt.view(-1).float())
    return {"PLCC": float(plcc.detach().cpu())}


def mse_score(pred: torch.Tensor, gt: torch.Tensor) -> float:
    return float(torch.mean((pred.view(-1).float() - gt.view(-1).float()) ** 2))
