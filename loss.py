import mindspore as ms
import mindcv as cv

import mindspore.nn as nn
from mindspore import Tensor, context
from mindspore.ops import operations as ops

from uilts.count import PearsonCorrelation

sign = ops.Sign()
abs = ops.Abs()
relu = ops.ReLU()
sqrt = ops.Sqrt()

class L1RankLoss(nn.Cell):
    def __init__(self, l1_w=1, rank_w=1, hard_thred=1, use_plcc=0):
        super(L1RankLoss, self).__init__()
        self.l1_w = l1_w
        self.rank_w = rank_w
        self.hard_thred = hard_thred
        self.use_plcc = use_plcc
        self.l1_loss = nn.L1Loss()
        self.pearsonr = PearsonCorrelation()
        

    def construct(self, preds, gts):
        preds = preds.view(-1)
        gts = gts.view(-1)
        # l1 loss
        l1_loss = self.l1_loss(preds, gts) * self.l1_w

        # simple rank
        n = len(preds)
        preds_mat = preds.unsqueeze(0).repeat(n, 1)
        preds_t = preds_mat.t()
        img_label = gts.unsqueeze(0).repeat(n, 1)
        img_label_t = img_label.t()
        masks = sign(img_label - img_label_t)
        masks_hard = (abs(img_label - img_label_t) < self.hard_thred) & (abs(img_label - img_label_t) > 0)
        rank_loss = masks_hard * relu(- masks * (preds_mat - preds_t))
        rank_loss = rank_loss.sum() / (masks_hard.sum() + 1e-08)
        loss_total = l1_loss + rank_loss * self.rank_w
        if self.use_plcc != 0:
            #plcc_loss = 1-abs(self.pearsonr(preds.squeeze(), gts))
            plcc_loss = 1-self.pearsonr(preds.squeeze(), gts)
            loss_total += plcc_loss * self.use_plcc
        return loss_total  

if __name__=='__main__':
    pred = Tensor([1.1, 2.1, 3.2])
    gt = Tensor([2.1, 1.1, 4.3])
    loss = L1RankLoss(use_plcc=1)
    print(loss(pred, gt))
    #print('plcc = ', pearsonr(pred.asnumpy(), gt.asnumpy()))