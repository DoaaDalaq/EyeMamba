"""Post-hoc evaluation of one finished run (GPU node):
  1. plain test metrics (as reported by train.py)
  2. flip TTA: average of original + horizontally flipped image
  3. class-prior decision rule for F1: per-grade weights tuned on the SOURCE
     validation set (never the test set), then applied once to the test set.
AUC is always computed from the unadjusted probabilities.

    python tools/posthoc.py --run runs/legacy_p5_APTOS
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
args = ap.parse_args()
run = os.path.abspath(os.path.expanduser(args.run))
cfg = load_config(os.path.join(run, "config.yaml"))

import tensorflow as tf  # noqa: E402

for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
if cfg["system"]["mixed_precision"]:
    tf.keras.mixed_precision.set_global_policy("mixed_float16")
from src.data import load_list, make_ds  # noqa: E402
from src.model import build_model  # noqa: E402

nc = cfg["data"]["num_classes"]
model, _ = build_model(cfg)
wfile = os.path.join(run, "swa.h5") if os.path.exists(os.path.join(run, "swa.h5")) else os.path.join(run, "best.weights.h5")
print("weights:", os.path.basename(wfile))
model.load_weights(wfile)


def predict(list_key):
    df, _ = load_list(cfg["data"][list_key], cfg["data"]["image_root"], nc)
    ds = make_ds(df, False, cfg)
    p0 = model.predict(ds, verbose=0).astype(np.float64)
    p1 = model.predict(ds.map(lambda x, y: (tf.image.flip_left_right(x), y)),
                       verbose=0).astype(np.float64)
    return df["label"].to_numpy(), p0, (p0 + p1) / 2


def norm(p):
    return p / p.sum(1, keepdims=True)


def auc(y, p):
    return roc_auc_score(y, norm(p), average="macro", multi_class="ovo")


def f1(y, p, w=None):
    w = np.ones(p.shape[1]) if w is None else w
    return f1_score(y, (p * w).argmax(1), average="macro")


def tune_weights(y, p):
    """Coordinate ascent on per-grade multipliers to maximise macro F1 (validation only)."""
    w = np.ones(p.shape[1])
    grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 25))
    best = f1(y, p, w)
    for _ in range(3):
        for c in range(p.shape[1]):
            for g in grid:
                cand = w.copy(); cand[c] = g
                s = f1(y, p, cand)
                if s > best + 1e-9:
                    best, w = s, cand
    return w / w[0], best


yv, pv0, pv_tta = predict("val_list")
yt, pt0, pt_tta = predict("test_list")
w, val_f1_adj = tune_weights(yv, pv_tta)

res = {
    "plain":        {"auc_ovo": auc(yt, pt0),    "f1": f1(yt, pt0)},
    "tta":          {"auc_ovo": auc(yt, pt_tta), "f1": f1(yt, pt_tta)},
    "tta+decision": {"auc_ovo": auc(yt, pt_tta), "f1": f1(yt, pt_tta, w)},
    "decision_weights_from_val": w.round(3).tolist(),
    "val_f1": {"tta": f1(yv, pv_tta), "tta+decision": val_f1_adj},
}
np.savez_compressed(os.path.join(run, "posthoc_preds.npz"), y_val=yv, p_val=pv_tta,
                    y_test=yt, p_test_plain=pt0, p_test_tta=pt_tta, weights=w)
json.dump(res, open(os.path.join(run, "posthoc_metrics.json"), "w"), indent=1)
name = os.path.basename(run)
print(f"\n{name}")
for k in ("plain", "tta", "tta+decision"):
    print(f"  {k:13s} test AUC (OvO) {res[k]['auc_ovo']*100:6.2f} | test F1 {res[k]['f1']*100:6.2f}")
print(f"  decision weights (tuned on source validation): {res['decision_weights_from_val']}")
print(f"  validation F1: {res['val_f1']['tta']*100:.2f} -> {res['val_f1']['tta+decision']*100:.2f}")
