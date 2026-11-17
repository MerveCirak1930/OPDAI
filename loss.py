import torch
import torch.nn as nn
import torch.nn.functional as F

from uilts.count import PearsonCorrelation


class LossList(nn.Module):
    def __init__(self, loss_list, weight_list, batch_size=None):
        super().__init__()
        self.weight_list = list(weight_list)
        modules = []
        for name in loss_list:
            if name == "RankL1":
                modules.append(L1RankLoss(l1_w=1.0, rank_w=1.0, use_plcc=0.5))
            elif name == "NormInNorm":
                modules.append(NormInNormLoss(batch_size))
            elif name == "KLloss":
                modules.append(nn.KLDivLoss(reduction="batchmean"))
            elif name == "NormInNorm+KL":
                modules.append(NormInNormKLLoss(batch_size))
            elif name == "MSE":
                modules.append(nn.MSELoss())
            else:
                raise ValueError(f"unknown loss: {name}")
        self.loss_list = nn.ModuleList(modules)

    def forward(self, preds, gts):
        total_loss = preds.new_zeros(())
        for i, loss in enumerate(self.loss_list):
            total_loss = total_loss + loss(preds, gts) * self.weight_list[i]
        return total_loss


class L1RankLoss(nn.Module):
    def __init__(self, l1_w=1, rank_w=1, hard_thred=1, use_plcc=0):
        super().__init__()
        self.l1_w = l1_w
        self.rank_w = rank_w
        self.hard_thred = hard_thred
        self.use_plcc = use_plcc
        self.l1_loss = nn.L1Loss()
        self.pearsonr = PearsonCorrelation()

    def forward(self, preds, gts):
        preds = preds.view(-1)
        gts = gts.view(-1)
        l1_loss = self.l1_loss(preds, gts) * self.l1_w

        n = preds.shape[0]
        preds_mat = preds.unsqueeze(0).repeat(n, 1)
        preds_t = preds_mat.t()
        img_label = gts.unsqueeze(0).repeat(n, 1)
        img_label_t = img_label.t()
        masks = torch.sign(img_label - img_label_t)
        diff = (img_label - img_label_t).abs()
        masks_hard = (diff < self.hard_thred) & (diff > 0)
        rank_loss = masks_hard * F.relu(-masks * (preds_mat - preds_t))
        rank_loss = rank_loss.sum() / (masks_hard.sum() + 1e-08)
        loss_total = l1_loss + rank_loss * self.rank_w
        if self.use_plcc != 0:
            plcc_loss = 1 - self.pearsonr(preds.squeeze(), gts)
            loss_total = loss_total + plcc_loss * self.use_plcc
        return loss_total


class NormInNormLoss(nn.Module):
    def __init__(self, batch_size, alpha=None, p=2, q=2, exponent=True):
        super().__init__()
        self.alpha = [1, 1] if alpha is None else list(alpha)
        self.p = p
        self.q = q
        self.exponent = exponent
        self.eps = 1e-8
        self.batch_size = batch_size
        self.scale = float(
            (2 ** max(1, 1.0 / self.q)) * (batch_size ** max(0, 1.0 / self.p - 1.0 / self.q))
        )

    def norm_loss_with_normalization(self, y_pred, y):
        if self.batch_size > 1:
            y_pred = y_pred - y_pred.mean()
            normalization = torch.linalg.norm(y_pred.reshape(-1), ord=self.q)
            y_pred = y_pred / (self.eps + normalization)
            y = y - y.mean()
            y = y / (self.eps + torch.linalg.norm(y.reshape(-1), ord=self.q))

            loss0 = y_pred.new_zeros(())
            loss1 = y_pred.new_zeros(())
            if self.alpha[0] > 0:
                err = y_pred - y
                if self.p < 1:
                    err = err + self.eps
                loss0 = torch.linalg.norm(err.reshape(-1), ord=self.p) / self.scale
                if self.exponent:
                    loss0 = loss0 ** self.p
            if self.alpha[1] > 0:
                rho = F.cosine_similarity(y_pred.t(), y.t(), dim=1)
                err = rho * y_pred - y
                if self.p < 1:
                    err = err + self.eps
                # Original cell computes ``err`` and then takes the norm of ``y_pred``.
                loss1 = torch.linalg.norm(y_pred.reshape(-1), ord=self.p) / self.scale
                if self.exponent:
                    loss1 = loss1 ** self.p
            return (self.alpha[0] * loss0 + self.alpha[1] * loss1) / (self.alpha[0] + self.alpha[1])
        return F.l1_loss(y_pred, y_pred)

    def monotonicity_regularization(self, y_pred, y):
        if y_pred.shape[0] > 1:
            ranking_loss = F.relu((y_pred - y_pred.t()) * torch.sign(y.t() - y))
            scale = 1 + ranking_loss.max()
            return ranking_loss.sum() / y_pred.shape[0] / (y_pred.shape[0] - 1) / scale
        return F.l1_loss(y_pred, y_pred)

    def forward(self, y_pred, y):
        y_pred = y_pred.view(-1, 1)
        y = y.view(-1, 1)
        return self.norm_loss_with_normalization(y_pred, y)


class NormInNormKLLoss(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.norm_in_norm = NormInNormLoss(batch_size)
        self.kl = nn.KLDivLoss(reduction="batchmean")

    def forward(self, y_pred, y):
        loss = self.norm_in_norm(y_pred, y)
        y_pred_flat = y_pred.view(-1)
        y_flat = y.view(-1)
        aa = y_pred_flat + y_pred_flat.min().abs() + 1e-4
        pred_ = (aa.abs() / aa.abs().sum()).log()
        label_ = y_flat / y_flat.sum()
        loss = loss + self.kl(pred_, label_)
        return loss
