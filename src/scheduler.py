import numpy as np
import tensorflow as tf


class WarmUpCosine(tf.keras.optimizers.schedules.LearningRateSchedule):
    """Linear warm-up from min_lr to base_lr, then cosine decay to min_lr (original code)."""

    def __init__(self, base_lr, total_steps, warmup_steps=0, min_lr=1e-6):
        super().__init__()
        self.base_lr = float(base_lr)
        self.total_steps = float(total_steps)
        self.warmup_steps = float(warmup_steps)
        self.min_lr = float(min_lr)

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warm = self.min_lr + (self.base_lr - self.min_lr) * (step / max(1.0, self.warmup_steps))
        prog = (step - self.warmup_steps) / max(1.0, self.total_steps - self.warmup_steps)
        prog = tf.clip_by_value(prog, 0.0, 1.0)
        cos = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1.0 + tf.cos(np.pi * prog))
        return tf.where(step < self.warmup_steps, warm, cos)

    def get_config(self):
        return dict(base_lr=self.base_lr, total_steps=self.total_steps,
                    warmup_steps=self.warmup_steps, min_lr=self.min_lr)
