from __future__ import absolute_import

import math
import mindspore
import numpy as np

import mindspore.common.dtype as mstype
from mindspore.common.tensor import Tensor
from mindspore.train.callback._callback import Callback
from mindspore.ops import functional as F

class MultiStepLRCallback(Callback):
    '''
    Change the learning rate whenever epoch numbers reach a milestone
    milestones should be a list
    '''

    def __init__(self, milestones, gamma):
        super().__init__()
        self.milestones = milestones
        self.gamma = gamma
        self.current_place = 0
        
    def on_train_start(self, run_context):
        self.current_place = 0


    def on_train_epoch_end(self, run_context):
        cb_params = run_context.original_args()
        arr_lr = cb_params.optimizer.learning_rate.asnumpy()
        lr = float(np.array2string(arr_lr))
        
        new_lr = lr
        if self.current_place+1<=len(self.milestones):
            if cb_params.cur_epoch_num==self.milestones[self.current_place]:
                self.current_place +=1
                new_lr = lr * self.gamma

        if not math.isclose(lr, new_lr, rel_tol=1e-10):
            F.assign(cb_params.optimizer.learning_rate, Tensor(new_lr, mstype.float32))
            print(f'At epoch {cb_params.cur_epoch_num}, learning_rate change to {new_lr}')