import tensorflow as tf
from tensorflow_addons.losses import SigmoidFocalCrossEntropy


def build_loss(cfg):
    lc = cfg["loss"]
    terms = []
    if lc["focal"]["enabled"]:
        focal = SigmoidFocalCrossEntropy(gamma=lc["focal"]["gamma"], alpha=lc["focal"]["alpha"])
        terms.append((float(lc["focal"]["weight"]), focal))          # returns (B,)
    if lc["ce"]["enabled"]:
        ls = float(lc["ce"]["label_smoothing"])
        ce = lambda y, p: tf.keras.losses.categorical_crossentropy(y, p, label_smoothing=ls)
        terms.append((float(lc["ce"]["weight"]), ce))                # returns (B,)
    if not terms:
        raise ValueError("At least one of loss.focal / loss.ce must be enabled")

    def per_sample(y, p):
        y = tf.cast(y, tf.float32)
        p = tf.cast(p, tf.float32)
        return tf.add_n([w * fn(y, p) for w, fn in terms])

    if cfg["class_balance"].get("weighting", "per_sample") == "legacy_batch":
        # Original code: each term averaged over the batch before Keras applies
        # class_weight, so the weights only rescale the whole batch loss.
        return lambda y, p: tf.reduce_mean(per_sample(y, p))
    return per_sample
