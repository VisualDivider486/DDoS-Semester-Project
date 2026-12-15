"""Detector reference functions from dns_amp/5.5.redudancy/baseline_full_v2.py at f0604fb."""
import numpy as np
def calibrate(x):
    mu = x.mean(axis=0)
    return {
        "lo": np.percentile(x, 1, axis=0),
        "hi": np.percentile(x, 99, axis=0),
        "mu": mu,
        "sd": np.maximum(x.std(axis=0), 0.01 * np.abs(mu) + 1e-6),
    }


def percentile_flags(x, st):
    return (x < st["lo"]) | (x > st["hi"])


def ewma_flags(x, st, m, k=3.0, alpha=0.1):
    """Original EWMA rule; freeze all running statistics during alarms."""
    mu = st["mu"].copy()
    var = st["sd"] ** 2
    floor = 0.5 * st["sd"]
    flags = np.zeros(x.shape, dtype=bool)
    for i, row in enumerate(x):
        sd = np.maximum(np.sqrt(var), floor)
        delta = row - mu
        flags[i] = np.abs(delta) / sd > k
        if flags[i].sum() < m:
            mu += alpha * delta
            var = (1 - alpha) * (var + alpha * delta * delta)
    return flags


def cusum_flags(x, st, kappa=0.5, h=5.0):
    """Original two-sided CUSUM on calibrated z-scores, capped at 2h."""
    z = (x - st["mu"]) / st["sd"]
    sp = np.zeros(x.shape[1])
    sn = np.zeros(x.shape[1])
    flags = np.zeros(x.shape, dtype=bool)
    for i, row in enumerate(z):
        sp = np.minimum(2 * h, np.maximum(0, sp + row - kappa))
        sn = np.minimum(2 * h, np.maximum(0, sn - row - kappa))
        flags[i] = (sp > h) | (sn > h)
    return flags


def score(y, pred):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=bool)
    known = y != -1
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    def div(a, b):
        return a / b if b else float("nan")
    return dict(
        TP=tp, FP=fp, TN=tn, FN=fn,
        precision=div(tp, tp + fp),
        recall=div(tp, tp + fn),
        F1=div(2 * tp, 2 * tp + fp + fn),
        FPR=div(fp, fp + tn),
        FNR=div(fn, fn + tp),
        attack_epochs=tp + fn, benign_epochs=tn + fp,
        indeterminate_epochs=int((~known).sum()),
        scored_epochs=int(known.sum()),
    )
