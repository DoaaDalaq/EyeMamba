"""Data loading. Preprocessing is identical to the original EyeMamba code:
crop black border (gray > 10) -> resize Ws x Ws (INTER_AREA) -> CLAHE on L channel
(clip 2.0, 8x8 tiles). Pixels stay in [0, 255]; each backbone does its own
normalisation inside the model (see src/model.py)."""
import os

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

AUTOTUNE = tf.data.AUTOTUNE


def load_list(list_path, image_root, num_classes):
    """Read a 'relative/path label' list. Returns (df, n_missing)."""
    df = pd.read_csv(list_path, sep=r"\s+", header=None, names=["rel", "label"])
    df["file_path"] = [os.path.join(image_root, str(r)) for r in df["rel"]]
    exists = df["file_path"].apply(os.path.isfile)
    n_missing = int((~exists).sum())
    df = df[exists].reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    bad = df[(df["label"] < 0) | (df["label"] >= num_classes)]
    if len(bad):
        raise ValueError(f"{list_path}: {len(bad)} labels outside 0..{num_classes-1}")
    return df, n_missing


def _load_image(path, ws):
    path = path.decode()
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(gray > 10)
    if len(ys) > 0:
        arr = arr[ys.min():ys.max(), xs.min():xs.max()]
    arr = cv2.resize(arr, (ws, ws), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    arr = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
    return arr.astype(np.float32)


def build_augmenter(cfg):
    a, seed = cfg["augmentation"], cfg["system"]["seed"]
    layers = []
    if a.get("horizontal_flip"):
        layers.append(tf.keras.layers.RandomFlip("horizontal", seed=seed))
    if a.get("rotation"):
        layers.append(tf.keras.layers.RandomRotation(a["rotation"], seed=seed))
    if a.get("zoom"):
        layers.append(tf.keras.layers.RandomZoom(a["zoom"], seed=seed))
    if a.get("brightness"):
        layers.append(tf.keras.layers.RandomBrightness(a["brightness"], seed=seed))
    return tf.keras.Sequential(layers, name="aug")


def make_ds(df, training, cfg):
    ws = cfg["data"]["image_size"]
    nc = cfg["data"]["num_classes"]
    bs = cfg["training"]["batch_size"]
    # Evaluation order must match the label order, so it is always deterministic.
    det = (not training) or bool(cfg["system"].get("deterministic", False))
    aug = build_augmenter(cfg) if training else None

    ds = tf.data.Dataset.from_tensor_slices(
        (df["file_path"].astype(str).tolist(), df["label"].astype(np.int32).to_numpy()))
    if training:
        ds = ds.shuffle(len(df), seed=cfg["system"]["seed"], reshuffle_each_iteration=True)

    def _decode(p, y):
        img = tf.numpy_function(lambda q: _load_image(q, ws), [p], tf.float32)
        return tf.reshape(img, [ws, ws, 3]), y

    strong = bool(training and cfg["augmentation"].get("strong_photometric", False))

    def _prep(img, y):
        if training:
            img = aug(img, training=True)
            if strong:
                img = _photometric(img)
        return img, tf.one_hot(y, nc, dtype=tf.float32)

    ds = ds.map(_decode, num_parallel_calls=AUTOTUNE, deterministic=det)
    ds = ds.map(_prep, num_parallel_calls=AUTOTUNE, deterministic=det)
    ds = ds.batch(bs, drop_remainder=bool(training and cfg["training"]["use_mixup"]))
    if training and cfg["training"]["use_mixup"]:
        ds = ds.map(_mixup, num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def _photometric(img):
    """Camera-style augmentation: contrast, saturation, hue, gamma, blur, JPEG quality.
    Input/output in [0, 255]."""
    x = tf.clip_by_value(tf.cast(img, tf.float32) / 255.0, 0.0, 1.0)
    x = tf.image.random_contrast(x, 0.8, 1.2)
    x = tf.image.random_saturation(x, 0.8, 1.2)
    x = tf.image.random_hue(x, 0.03)
    x = tf.clip_by_value(x, 0.0, 1.0)
    gamma = tf.random.uniform([], 0.8, 1.25)
    x = tf.pow(x + 1e-6, gamma)

    def _blur(t):
        k = tf.constant([1., 4., 6., 4., 1.]); k = k / tf.reduce_sum(k)
        k2 = tf.tensordot(k, k, axes=0)[:, :, None, None]
        k2 = tf.tile(k2, [1, 1, 3, 1])
        return tf.nn.depthwise_conv2d(t[None], k2, [1, 1, 1, 1], "SAME")[0]

    x = tf.cond(tf.random.uniform([]) < 0.3, lambda: _blur(x), lambda: x)
    x = tf.cond(tf.random.uniform([]) < 0.3,
                lambda: tf.image.random_jpeg_quality(tf.clip_by_value(x, 0.0, 1.0), 40, 95),
                lambda: x)
    x = tf.ensure_shape(x, img.shape)
    return tf.cast(tf.clip_by_value(x, 0.0, 1.0) * 255.0, img.dtype)


def _mixup(x, y):
    idx = tf.random.shuffle(tf.range(tf.shape(x)[0]))
    lam = tf.random.uniform([], 0.0, 1.0)
    lx, ly = tf.cast(lam, x.dtype), tf.cast(lam, y.dtype)  # images may be float16
    x = lx * x + (1.0 - lx) * tf.gather(x, idx)
    y = ly * y + (1.0 - ly) * tf.gather(y, idx)
    return x, y


def effective_number_weights(labels, num_classes, cb):
    """Same formula as the original code: w_c = (1-beta)/(1-beta^n_c),
    normalised to sum to C, clipped at clip_value if max/min > clip_if_ratio_above."""
    beta = float(cb["beta"])
    if not 0.0 <= beta < 1.0:
        raise ValueError("class_balance.beta must be in [0, 1). "
                         "For 'no class weighting' set class_balance.enabled: false.")
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    w = np.zeros(num_classes)
    present = counts > 0
    w[present] = (1.0 - beta) / (1.0 - np.power(beta, counts[present]))
    w = w / w[present].sum() * present.sum()
    if w[present].max() / w[present].min() > cb["clip_if_ratio_above"]:
        w = np.minimum(w, cb["clip_value"])
    return counts.astype(int).tolist(), {i: float(v) for i, v in enumerate(w)}
