import copy
import os

import yaml


def _expand(cfg):
    for sec, keys in (("experiment", ["out_root"]),
                      ("data", ["image_root", "train_list", "val_list", "test_list"])):
        for k in keys:
            v = cfg[sec].get(k)
            if isinstance(v, str):
                cfg[sec][k] = os.path.expanduser(v)
    return cfg


def load_config(path):
    with open(path) as f:
        return _expand(yaml.safe_load(f))


def deep_update(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out
