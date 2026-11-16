"""Learning-rate schedules used by the MindSpore training callbacks.

Warmup cosine follows the formula in the original callback: linear ramp from 0
to ``max_lr`` over ``warmup_steps``, then cosine decay to 0. The value is
applied at the beginning of each optimizer step (the documented schedule).
MindSpore applied the same formula in ``on_train_step_end``, which left the
first step at the constructor learning rate.
"""

import math


class MultiStepLR:
    def __init__(self, optimizer, milestones, gamma):
        self.optimizer = optimizer
        self.milestones = list(milestones)
        self.gamma = gamma
        self.current_place = 0

    def on_epoch_end(self, epoch_num_1based: int):
        lr = self.optimizer.param_groups[0]["lr"]
        new_lr = lr
        if self.current_place + 1 <= len(self.milestones):
            if epoch_num_1based == self.milestones[self.current_place]:
                self.current_place += 1
                new_lr = lr * self.gamma
        if not math.isclose(lr, new_lr, rel_tol=1e-10):
            for group in self.optimizer.param_groups:
                group["lr"] = new_lr
            print(f"At epoch {epoch_num_1based}, learning_rate change to {new_lr}")


class WarmupCosineSchedule:
    def __init__(self, optimizer, warmup_steps, total_step, max_lr, cycles=0.5, start_step=0):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_step = total_step
        self.max_lr = max_lr
        self.cycles = cycles
        self.current_step = start_step

    def lr_at(self, step: int) -> float:
        if step < self.warmup_steps:
            progress = float(step) / max(1.0, float(self.warmup_steps))
        else:
            p_cos = float(step - self.warmup_steps) / float(max(1.0, self.total_step - self.warmup_steps))
            progress = max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(self.cycles) * 2.0 * p_cos)))
        return progress * self.max_lr

    def apply(self):
        new_lr = self.lr_at(self.current_step)
        for group in self.optimizer.param_groups:
            group["lr"] = new_lr
        self.current_step += 1
        return new_lr
