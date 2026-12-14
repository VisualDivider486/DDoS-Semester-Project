"""Step 5: redundancy analysis on the analysis block (every epoch BEFORE --val-end; the test block is never touched).

For each epoch size it computes
  1. Spearman correlation matrix of the 17 features, and the groups of features with |rho| >= --corr
  2. mutual information of each feature with the label
  3. leave-one-feature-out ablation with the percentile detector (thresholds from the calibration block,
     m re-tuned for every feature set, scored on the validation block)
  4. progressive removal: repeatedly drop the feature whose removal hurts least; F1 versus number of features
Needs baseline.py in the same folder.

usage: python redundancy.py --calib-end 500 --val-end 1050 [--prefix features_and_label] [--sizes 0.5 1 5] [--corr 0.9]
writes redundancy_<L>s.csv, correlation_<L>s.csv, elimination_<L>s.csv, corr_<L>s.png, elimination_<L>s.png
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_classif
from baseline import FEATURES, HIST, add_hist_dist, calibrate, percentile_flags, score

def best_f1(flags, y, cols):
    """Best F1 over m = 1..len(cols) for the feature subset 'cols' (column indices into the flag matrix)."""
    n = flags[:, cols].sum(1); best = (-1.0, 0.0, 1)
    for m in range(1, len(cols) + 1):
        r = score(y, (n >= m).astype(int))
        if (r["F1"], -r["FPR"]) > (best[0], -best[1]): best = (r["F1"], r["FPR"], m)
    return best

def groups(corr, thr):
    """Connected components of the graph 'abs(rho) >= thr' (features that move together)."""
    names = list(corr.columns); seen, out = set(), []
    for f in names:
        if f in seen: continue
        stack, comp = [f], []
        while stack:
            g = stack.pop()
            if g in seen: continue
            seen.add(g); comp.append(g)
            stack += [h for h in names if h not in seen and abs(corr.loc[g, h]) >= thr]
        out.append(comp)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="features_and_label"); ap.add_argument("--sizes", nargs="+", default=["0.5", "1", "5"])
    ap.add_argument("--calib-end", type=float, default=500); ap.add_argument("--val-end", type=float, required=True)
    ap.add_argument("--corr", type=float, default=0.9)
    a = ap.parse_args()
    for L in a.sizes:
        path = f"{a.prefix}_{float(L):g}s.csv"
        if not os.path.exists(path): path = f"labeled_{float(L):g}s.csv"
        d = pd.read_csv(path).sort_values("epoch_start").reset_index(drop=True)
        t = d.epoch_start - d.epoch_start.iloc[0]
        cal_mask = (t < a.calib_end) & (d.label == 0)
        prof = d.loc[cal_mask, HIST].to_numpy(float); prof = prof / np.maximum(prof.sum(1, keepdims=True), 1)
        add_hist_dist(d, prof.mean(0))
        st = calibrate(d[cal_mask])
        block = d[t < a.val_end]                                   # analysis block = calibration + validation
        val = d[(t >= a.calib_end) & (t < a.val_end)].reset_index(drop=True)
        if val.label.nunique() < 2: raise SystemExit("validation block needs benign AND attack epochs")
        # 1. correlation
        corr = block[FEATURES].corr(method="spearman").fillna(0)
        corr.to_csv(f"correlation_{float(L):g}s.csv")
        grp = [g for g in groups(corr, a.corr) if len(g) > 1]
        # 2. mutual information
        mi = mutual_info_classif(block[FEATURES].to_numpy(float), block.label.to_numpy(), random_state=0)
        mi = pd.Series(mi, index=FEATURES)
        # 3. leave-one-out ablation (percentile detector, m re-tuned each time)
        flags = percentile_flags(val, st); y = val.label.to_numpy(); idx = list(range(len(FEATURES)))
        full = best_f1(flags, y, idx)
        loo = {f: best_f1(flags, y, [i for i in idx if i != j]) for j, f in enumerate(FEATURES)}
        # 4. progressive removal
        remaining, order, curve = idx[:], [], [(len(idx), full[0], full[1], full[2], "")]
        ac = corr.abs().to_numpy()
        while len(remaining) > 1:
            cands = []
            for j in remaining:
                rest = [i for i in remaining if i != j]
                f1, fpr, m = best_f1(flags, y, rest)
                red = max(ac[j, i] for i in rest)                 # tie-break: remove the most redundant feature
                cands.append((f1, red, -mi[FEATURES[j]], j, fpr, m))
            f1, red, _, j, fpr, m = max(cands)
            remaining.remove(j); order.append(FEATURES[j]); curve.append((len(remaining), f1, fpr, m, FEATURES[j]))
        order.append(FEATURES[remaining[0]])
        rank = {f: len(FEATURES) - k for k, f in enumerate(order)}  # 1 = removed first
        elim = pd.DataFrame(curve, columns=["features_left", "F1", "FPR", "m", "removed_to_get_here"])
        elim.to_csv(f"elimination_{float(L):g}s.csv", index=False)
        # summary table
        rows = []
        for f in FEATURES:
            partner = corr[f].drop(f).abs().idxmax()
            rows.append(dict(feature=f, MI=round(mi[f], 3), MI_rank=int(mi.rank(ascending=False)[f]),
                             most_correlated_with=partner, abs_rho=round(abs(corr.loc[f, partner]), 3),
                             F1_without=round(loo[f][0], 3), delta_F1=round(loo[f][0] - full[0], 3),
                             removal_order=order.index(f) + 1))
        summ = pd.DataFrame(rows).sort_values("removal_order"); summ.to_csv(f"redundancy_{float(L):g}s.csv", index=False)
        print(f"\n=== {L} s epochs: analysis block {len(block)} epochs, validation {len(val)} ({int(val.label.sum())} attack) ===")
        print(f"full set (17 features): best F1 {full[0]:.3f} at m={full[2]}")
        print("groups of features with |rho| >= %.2f:" % a.corr)
        for g in grp: print("  ", ", ".join(g))
        pd.set_option("display.width", 200)
        print(summ.to_string(index=False))
        print(elim[["features_left", "F1", "FPR", "m", "removed_to_get_here"]].round(3).to_string(index=False))
        # plots
        fig, ax = plt.subplots(figsize=(8, 7)); im = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(FEATURES))); ax.set_xticklabels(FEATURES, rotation=90, fontsize=7)
        ax.set_yticks(range(len(FEATURES))); ax.set_yticklabels(FEATURES, fontsize=7)
        fig.colorbar(im, label="Spearman rho"); ax.set_title(f"Feature correlation, {L} s epochs"); fig.tight_layout()
        fig.savefig(f"corr_{float(L):g}s.png", dpi=120); plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 4)); ax.plot(elim.features_left, elim.F1, marker="o")
        ax.invert_xaxis(); ax.set_xlabel("features left"); ax.set_ylabel("best validation F1")
        ax.set_title(f"Progressive removal, {L} s epochs"); ax.grid(alpha=.3); fig.tight_layout()
        fig.savefig(f"elimination_{float(L):g}s.png", dpi=120); plt.close(fig)

if __name__ == "__main__":
    main()
