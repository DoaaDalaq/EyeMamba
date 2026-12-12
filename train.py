"""Train one EyeMamba experiment, then test it on the target domain.

    python train.py --config configs/generated/main/main_APTOS.yaml

Everything for the run goes into <out_root>/<name>/:
    config.yaml        exact config used
    best.weights.h5    best checkpoint (max val_auc on the source validation split)
    train_log.csv      per-epoch loss / metrics / learning rate
    test_metrics.json  AUC, F1, accuracy, QWK on the target test split
    test_preds.npz     labels + probabilities, so metrics can be recomputed later
    run_info.json      data sizes, class weights, parameter counts, GPU, timing
"""
import argparse
import json
import math
import os
import random
import socket
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.config import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--force", action="store_true", help="re-run even if results exist")
args = ap.parse_args()
cfg = load_config(args.config)

out = os.path.join(cfg["experiment"]["out_root"], cfg["experiment"]["name"])
if os.path.isfile(os.path.join(out, "test_metrics.json")) and not args.force:
    print(f"[skip] {out} already finished (use --force to re-run)")
    sys.exit(0)
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "config.yaml"), "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

import tensorflow as tf  # noqa: E402

for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
if not tf.config.list_physical_devices("GPU") and not os.environ.get("EYEMAMBA_ALLOW_CPU"):
    raise RuntimeError("TensorFlow sees no GPU - check CUDA libraries (slurm/env.sh)")
seed = cfg["system"]["seed"]
os.environ["PYTHONHASHSEED"] = str(seed)
random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
if cfg["system"].get("deterministic"):
    tf.config.experimental.enable_op_determinism()
if cfg["system"]["mixed_precision"]:
    tf.keras.mixed_precision.set_global_policy("mixed_float16")

from src.data import effective_number_weights, load_list, make_ds  # noqa: E402
from src.losses import build_loss  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402
from src.model import build_model, count_params  # noqa: E402
from src.scheduler import WarmUpCosine  # noqa: E402

d, tr = cfg["data"], cfg["training"]
nc = d["num_classes"]
train_df, miss_tr = load_list(d["train_list"], d["image_root"], nc)
val_df, miss_va = load_list(d["val_list"], d["image_root"], nc)
test_df, miss_te = load_list(d["test_list"], d["image_root"], nc)
print(f"train {len(train_df)} (missing {miss_tr}) | val {len(val_df)} (missing {miss_va}) "
      f"| test {len(test_df)} (missing {miss_te})")

train_ds = make_ds(train_df, True, cfg)
val_ds = make_ds(val_df, False, cfg)
test_ds = make_ds(test_df, False, cfg)

counts, class_weight = effective_number_weights(train_df["label"].to_numpy(), nc,
                                                cfg["class_balance"])
if not cfg["class_balance"]["enabled"]:
    class_weight = None
print("class counts:", counts, "| class weights:", class_weight)

model, base = build_model(cfg)
params = count_params(model, base)
print("parameters:", params)

steps = math.ceil(len(train_df) / tr["batch_size"])
total = steps * tr["epochs"]
o = cfg["optimizer"]
lr = WarmUpCosine(o["base_lr"], total, int(o["warmup_fraction"] * total), o["min_lr"])
opt = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=o["weight_decay"])
model.compile(optimizer=opt, loss=build_loss(cfg),
              metrics=["accuracy", tf.keras.metrics.AUC(name="auc", num_thresholds=200)])


class LogLR(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs["lr"] = float(lr(self.model.optimizer.iterations))


ckpt = os.path.join(out, "best.weights.h5")
es = tr["early_stopping"]
callbacks = [
    LogLR(),
    tf.keras.callbacks.ModelCheckpoint(ckpt, monitor=es["monitor"], mode="max",
                                       save_best_only=True, save_weights_only=True, verbose=1),
    tf.keras.callbacks.CSVLogger(os.path.join(out, "train_log.csv")),
]
swa = tr.get("swa", {}) or {}
if swa.get("enabled"):
    tr["save_every_epoch"] = True
if tr.get("save_every_epoch"):
    os.makedirs(os.path.join(out, "epochs"), exist_ok=True)
    callbacks.append(tf.keras.callbacks.ModelCheckpoint(
        os.path.join(out, "epochs", "epoch_{epoch:02d}.h5"),
        save_best_only=False, save_weights_only=True))
if es["enabled"]:
    callbacks.append(tf.keras.callbacks.EarlyStopping(monitor=es["monitor"], mode="max",
                                                      patience=es["patience"]))

t0 = time.time()
hist = model.fit(train_ds, validation_data=val_ds, epochs=tr["epochs"],
                 class_weight=class_weight, callbacks=callbacks, verbose=2)
train_sec = time.time() - t0

y = test_df["label"].to_numpy()
vals_hist = hist.history[es["monitor"]]
swa_info = None
if swa.get("enabled"):
    model.load_weights(ckpt)                                       # single best epoch, for comparison
    p_single = model.predict(test_ds, verbose=0).astype(np.float32)
    json.dump(compute_metrics(y, p_single), open(os.path.join(out, "test_metrics_single.json"), "w"), indent=1)
    k = int(swa.get("top_k", 3))
    order = list(np.argsort(vals_hist)[::-1][:k] + 1)          # epochs (1-based), best first
    avg = None
    for e in order:
        model.load_weights(os.path.join(out, "epochs", f"epoch_{e:02d}.h5"))
        w = [np.asarray(v, dtype=np.float64) for v in model.get_weights()]
        avg = w if avg is None else [a + b for a, b in zip(avg, w)]
    model.set_weights([a / len(order) for a in avg])
    model.save_weights(os.path.join(out, "swa.h5"))
    from sklearn.metrics import roc_auc_score as _auc
    p_val = model.predict(val_ds, verbose=0).astype(np.float64)
    yv = val_df["label"].to_numpy()
    swa_info = {"epochs_averaged": [int(e) for e in order],
                "val_auc_ovo_swa": float(_auc(yv, p_val / p_val.sum(1, keepdims=True),
                                              average="macro", multi_class="ovo"))}
    for f in os.listdir(os.path.join(out, "epochs")):             # keep only the averaged epochs
        if int(f[6:8]) not in order:
            os.remove(os.path.join(out, "epochs", f))
else:
    model.load_weights(ckpt)
probs = model.predict(test_ds, verbose=0).astype(np.float32)
metrics = compute_metrics(y, probs)
np.savez_compressed(os.path.join(out, "test_preds.npz"), y=y, probs=probs,
                    files=test_df["file_path"].to_numpy())

vals = hist.history[es["monitor"]]
best_epoch = int(np.argmax(vals)) + 1
info = {
    "name": cfg["experiment"]["name"], "group": cfg["experiment"]["group"],
    "target": cfg["experiment"]["target"],
    "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
    "missing_files": {"train": miss_tr, "val": miss_va, "test": miss_te},
    "class_counts_train": counts, "class_weights": class_weight,
    "params": params, "epochs_run": len(vals), "best_epoch": best_epoch,
    "best_val_auc": float(max(vals)), "train_seconds": round(train_sec, 1),
    "swa": swa_info,
    "tf_version": tf.__version__, "host": socket.gethostname(),
    "gpus": [tf.config.experimental.get_device_details(g).get("device_name", "?")
             for g in tf.config.list_physical_devices("GPU")],
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
}
with open(os.path.join(out, "run_info.json"), "w") as f:
    json.dump(info, f, indent=1)
with open(os.path.join(out, "test_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=1)
print(f"\n[{info['name']}] AUC {metrics['auc_macro_ovr']*100:.2f}  F1 {metrics['f1_macro']*100:.2f}"
      f"  ACC {metrics['accuracy']*100:.2f}  QWK {metrics['qwk']:.3f}  "
      f"(best epoch {best_epoch}/{len(vals)})")
