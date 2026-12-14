"""Sanity check of the extractor output: totals and a 1 s timeline.
usage: python check_features.py features        (reads features_0.5s.csv, features_1s.csv, features_5s.csv)
"""
#import sys
import pandas as pd

pd.set_option("display.width", 200)
prefix = "features"

for L in ["0.5", "1", "5"]:
    d = pd.read_csv(f"{prefix}_{L}s.csv")
    print(f"{L} s: epochs {len(d)}, packets {d.pkts.sum()}, fragments {d.frag_pkts.sum()}, sport53 {d.sport53_pkts.sum()}")

d = pd.read_csv(f"{prefix}_1s.csv")
d["t"] = (d.epoch_start - d.epoch_start.iloc[0]).round(0).astype(int)
cols = ["t", "pkts", "udp_byte_rate", "avg_bytes_per_pkt", "frag_share",
        "sport53_pkts", "distinct_src", "src_entropy", "dst_entropy", "dport_entropy"]
print(d.loc[::4, cols].round(2).to_string(index=False))
