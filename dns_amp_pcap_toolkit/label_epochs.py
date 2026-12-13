"""Turn per-packet labels into one label per epoch (majority rule) and join them to the feature CSVs.

Rule: an epoch is 'attack' (1) if MORE than 50% of its packets are attack packets, otherwise 'benign' (0).
Epochs with no packets get label 0, as in the extractor (they are zero rows there).

usage: python label_epochs.py dns_amp_multi_labels.csv features 0.5 1 5
  reads  features_0.5s.csv, features_1s.csv, features_5s.csv   (from extract_features.py)
  writes labels_0.5s.csv ... (epoch labels) and labeled_0.5s.csv ... (features + label)
"""
import sys, os
import numpy as np
import pandas as pd

THRESH = 0.5                      # attack if share of attack packets > 50%

def epoch_labels(lab, L):
    d = lab.copy()
    d["epoch_start"] = (np.floor(d.timestamp / L) * L).round(3)   # same formula as the extractor
    d["is_attack"] = (d.label != "benign").astype(int)
    g = d.groupby("epoch_start")
    out = pd.DataFrame({
        "label_pkts": g.size(),
        "attack_pkts": g.is_attack.sum(),
    })
    out["attack_share"] = out.attack_pkts / out.label_pkts
    out["label"] = (out.attack_share > THRESH).astype(int)
    # most common attack variant inside the epoch ('benign' if none)
    att = d[d.is_attack == 1].groupby("epoch_start").variant.agg(lambda s: s.value_counts().idxmax())
    out["variant"] = att.reindex(out.index).fillna("benign")
    return out.reset_index()

if __name__ == "__main__":
    labels_csv, prefix, sizes = sys.argv[1], sys.argv[2], sys.argv[3:]
    lab = pd.read_csv(labels_csv)
    for L in map(float, sizes):
        el = epoch_labels(lab, L)
        el.to_csv(f"labels_{L:g}s.csv", index=False)
        n_att = int(el.label.sum())
        print(f"{L:g} s: {len(el)} labelled epochs, attack {n_att}, benign {len(el) - n_att}, "
              f"mixed (0 < share < 1) {int(((el.attack_share > 0) & (el.attack_share < 1)).sum())}")
        feat_csv = f"{prefix}_{L:g}s.csv"
        if os.path.exists(feat_csv):
            f = pd.read_csv(feat_csv)
            f["epoch_start"] = f.epoch_start.round(3)
            m = f.merge(el[["epoch_start", "label", "attack_share", "variant"]], on="epoch_start", how="left")
            m["label"] = m.label.fillna(0).astype(int)              # empty epochs -> benign
            m["variant"] = m.variant.fillna("benign")
            m.to_csv(f"labeled_{L:g}s.csv", index=False)
            print(f"   joined with {feat_csv}: {len(m)} rows; packets features={int(f.pkts.sum())} labels={int(el.label_pkts.sum())}")
