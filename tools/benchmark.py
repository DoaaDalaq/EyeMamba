"""Parameter count and inference throughput (Reviewer 1, comment 7). Run on a GPU node.

    python tools/benchmark.py --config configs/generated/main/main_APTOS.yaml
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--iters", type=int, default=50)
args = ap.parse_args()
cfg = load_config(args.config)
cfg["model"]["pretrained"] = None

import tensorflow as tf  # noqa: E402

for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
if cfg["system"]["mixed_precision"]:
    tf.keras.mixed_precision.set_global_policy("mixed_float16")
from src.model import build_model, count_params  # noqa: E402

gpu = [tf.config.experimental.get_device_details(g).get("device_name")
       for g in tf.config.list_physical_devices("GPU")]
ws = cfg["data"]["image_size"]
print(f"GPU: {gpu} | input {ws}x{ws} | mixed precision {cfg['system']['mixed_precision']}")
for bssm in ("bi", "fwd", "none"):
    cfg["model"]["bssm"] = bssm
    model, base = build_model(cfg)
    p = count_params(model, base)
    f = tf.function(lambda x: model(x, training=False))
    for bs in (1, 8):
        x = tf.random.uniform((bs, ws, ws, 3), 0, 255)
        for _ in range(10):
            f(x).numpy()
        t = time.perf_counter()
        for _ in range(args.iters):
            f(x).numpy()
        dt = (time.perf_counter() - t) / args.iters
        print(f"bssm={bssm:4s} params total {p['total']/1e6:6.2f}M (backbone {p['backbone']/1e6:.2f}M, "
              f"BSSM {p['bssm']/1e6:.2f}M, head {p['head']/1e6:.2f}M) | batch {bs}: "
              f"{dt*1000:7.1f} ms/batch, {bs/dt:7.1f} images/s")
    tf.keras.backend.clear_session()
