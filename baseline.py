"""Statistical baselines (percentile, EWMA, CUSUM) on per-epoch features, one run per epoch size.

Steps for each epoch size (0.5 s, 1 s, 5 s):
  1. read features_and_label_<L>s.csv  (falls back to labeled_<L>s.csv)
  2. SPLIT BY TIME: calibration = benign epochs before --calib-end seconds, test = every epoch from there on
  3. CALIBRATE on the calibration epochs only (per feature: percentiles, mean, std; benign histogram)
  4. DETECT on the test epochs with three detectors; each flags features, alarm if >= --m features are flagged
  5. SCORE the alarms against the 'label' column: precision, recall, F1, FPR, FNR

usage: python baseline.py [--prefix features_and_label] [--sizes 0.5 1 5] [--calib-end 500] [--m 4]
writes results.csv and predictions_<L>s.csv
"""
import argparse, os
import numpy as np
import pandas as pd

HIST = [f"hist{i}" for i in range(12)]
# the 17 analysis features -> one scalar column each (the histogram becomes a distance, see hist_dist)
FEATURES = ["udp_byte_rate", "sport53_pkts", "avg_bytes_per_pkt", "hist_dist", "distinct_src", "dst_entropy",
            "pkt_rate", "frag_share", "sport53_bytes", "large_pkts", "udp_share", "port53_share_udp",
            "src_entropy", "sport_entropy", "dport_entropy", "top_src_share", "distinct_src_port53"]

def add_hist_dist(df, benign_profile=None):
    """Packet-size histogram as ONE feature: half the L1 distance to the benign mean size profile."""
    p = df[HIST].to_numpy(float)
    p = p / np.maximum(p.sum(1, keepdims=True), 1)
    if benign_profile is None:
        benign_profile = p.mean(0)
    df["hist_dist"] = 0.5 * np.abs(p - benign_profile).sum(1)
    return benign_profile

def calibrate(cal):
    st = {}
    for f in FEATURES:
        x = cal[f].to_numpy(float)
        mu, sd = x.mean(), x.std()
        st[f] = dict(lo=np.percentile(x, 1), hi=np.percentile(x, 99), mu=mu,
                     sd=max(sd, 0.01 * abs(mu) + 1e-6))             # floor so constant features do not blow up z
    return st

def percentile_flags(test, st):
    return np.column_stack([((test[f] > st[f]["hi"]) | (test[f] < st[f]["lo"])).to_numpy() for f in FEATURES])

def ewma_flags(test, st, m, k=3.0, alpha=0.1):
    """EWMA mean/variance per feature, started from calibration values; frozen while an alarm is active."""
    mu = {f: st[f]["mu"] for f in FEATURES}; var = {f: st[f]["sd"] ** 2 for f in FEATURES}
    floor = {f: st[f]["sd"] for f in FEATURES}
    X = test[FEATURES].to_numpy(float); out = np.zeros(X.shape, bool)
    for i in range(len(X)):
        for j, f in enumerate(FEATURES):
            sd = max(np.sqrt(var[f]), 0.5 * floor[f])
            out[i, j] = abs(X[i, j] - mu[f]) / sd > k
        if out[i].sum() < m:                                         # no alarm -> update the running statistics
            for j, f in enumerate(FEATURES):
                d = X[i, j] - mu[f]
                mu[f] += alpha * d
                var[f] = (1 - alpha) * (var[f] + alpha * d * d)
    return out

def cusum_flags(test, st, kappa=0.5, h=5.0):
    """Two-sided CUSUM on z-scores from calibration; statistic capped at 2h so it recovers after an attack."""
    out = np.zeros((len(test), len(FEATURES)), bool)
    for j, f in enumerate(FEATURES):
        z = ((test[f].to_numpy(float) - st[f]["mu"]) / st[f]["sd"])
        sp = sn = 0.0
        for i, zi in enumerate(z):
            sp = min(2 * h, max(0.0, sp + zi - kappa)); sn = min(2 * h, max(0.0, sn - zi - kappa))
            out[i, j] = sp > h or sn > h
    return out

def score(y, pred):
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return dict(TP=tp, FP=fp, TN=tn, FN=fn, precision=pr, recall=rc,
                F1=2 * pr * rc / (pr + rc) if pr + rc else 0.0,
                FPR=fp / (fp + tn) if fp + tn else 0.0, FNR=fn / (fn + tp) if fn + tp else 0.0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="features_and_label"); ap.add_argument("--sizes", nargs="+", default=["0.5", "1", "5"])
    ap.add_argument("--calib-end", type=float, default=500, help="seconds after the first epoch; benign epochs before it calibrate")
    ap.add_argument("--m", type=int, default=4, help="alarm if at least m features are flagged")
    a = ap.parse_args()
    rows = []
    for L in a.sizes:
        path = f"{a.prefix}_{float(L):g}s.csv"
        if not os.path.exists(path): path = f"labeled_{float(L):g}s.csv"
        d = pd.read_csv(path).sort_values("epoch_start").reset_index(drop=True)
        t = d.epoch_start - d.epoch_start.iloc[0]
        cal_mask = (t < a.calib_end) & (d.label == 0)
        prof = d.loc[cal_mask, HIST].to_numpy(float); prof = prof / np.maximum(prof.sum(1, keepdims=True), 1)
        add_hist_dist(d, prof.mean(0))
        cal, test = d[cal_mask], d[t >= a.calib_end].reset_index(drop=True)
        if (d[t < a.calib_end].label == 1).any():
            print(f"warning ({L} s): attack epochs before --calib-end; they are excluded from calibration")
        st = calibrate(cal)
        flags = {"percentile": percentile_flags(test, st), "ewma": ewma_flags(test, st, a.m), "cusum": cusum_flags(test, st)}
        pred = pd.DataFrame({"epoch_start": test.epoch_start, "label": test.label})
        for name, fl in flags.items():
            pred[f"flags_{name}"] = fl.sum(1); pred[f"pred_{name}"] = (fl.sum(1) >= a.m).astype(int)
            r = score(test.label, pred[f"pred_{name}"])
            rows.append(dict(epoch=float(L), detector=name, calib_epochs=len(cal), test_epochs=len(test),
                             test_attack=int(test.label.sum()), **r))
        pred.to_csv(f"predictions_{float(L):g}s.csv", index=False)
    res = pd.DataFrame(rows); res.to_csv("results.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))

if __name__ == "__main__":
    main()