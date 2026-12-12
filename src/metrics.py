import numpy as np
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, roc_auc_score)


def compute_metrics(y, probs):
    """AUC: macro one-vs-rest over classes present in the test set (same value as the
    original sklearn call when all classes are present). F1: macro (sklearn default).
    QWK reported as an extra ordinal metric."""
    pred = probs.argmax(1)
    per_class = {}
    for c in range(probs.shape[1]):
        pos = y == c
        if pos.any() and (~pos).any():
            per_class[c] = float(roc_auc_score(pos.astype(int), probs[:, c]))
    try:
        pn = probs.astype(np.float64); pn = pn / pn.sum(1, keepdims=True)
        ovo = float(roc_auc_score(y, pn, average="macro", multi_class="ovo"))
    except ValueError:
        ovo = float("nan")   # a grade is missing from this test set
    return {
        "auc_macro_ovo": ovo,
        "auc_macro_ovr": float(np.mean(list(per_class.values()))),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "accuracy": float(accuracy_score(y, pred)),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "auc_per_class": per_class,
        "classes_in_test": sorted(int(c) for c in np.unique(y)),
        "confusion_matrix": confusion_matrix(y, pred, labels=range(probs.shape[1])).tolist(),
        "n_test": int(len(y)),
    }
