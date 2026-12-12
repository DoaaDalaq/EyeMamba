"""Evaluate any weights file on a config's test list (also works for the OLD checkpoints).

    python evaluate.py --config configs/generated/main/main_DEEPDR.yaml \
                       --weights runs/<run_name>/best.keras
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.config import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--test_list", default=None, help="override the config's test list")
ap.add_argument("--out", default=None, help="optional JSON output path")
args = ap.parse_args()
cfg = load_config(args.config)
if args.test_list:
    cfg["data"]["test_list"] = os.path.expanduser(args.test_list)

import tensorflow as tf  # noqa: E402

for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
if cfg["system"]["mixed_precision"]:
    tf.keras.mixed_precision.set_global_policy("mixed_float16")

from src.data import load_list, make_ds  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402
from src.model import build_model  # noqa: E402

df, missing = load_list(cfg["data"]["test_list"], cfg["data"]["image_root"],
                        cfg["data"]["num_classes"])
model, _ = build_model(cfg)
model.load_weights(os.path.expanduser(args.weights))
probs = model.predict(make_ds(df, False, cfg), verbose=1).astype(np.float32)
m = compute_metrics(df["label"].to_numpy(), probs)
k = tf.keras.metrics.AUC(num_thresholds=200)
k.update_state(np.eye(cfg["data"]["num_classes"])[df["label"].to_numpy()], probs)
m["auc_keras_micro"] = float(k.result().numpy())
print(f"Keras AUC (old test.py 'auc'): {m['auc_keras_micro']*100:.2f}")
m.update(weights=args.weights, test_list=cfg["data"]["test_list"], missing_files=missing)
print(json.dumps({k: m[k] for k in ("auc_macro_ovr", "f1_macro", "accuracy", "qwk",
                                     "n_test", "missing_files")}, indent=1))
print(f"AUC {m['auc_macro_ovr']*100:.2f}  F1 {m['f1_macro']*100:.2f}  "
      f"ACC {m['accuracy']*100:.2f}")
if args.out:
    with open(os.path.expanduser(args.out), "w") as f:
        json.dump(m, f, indent=1)
