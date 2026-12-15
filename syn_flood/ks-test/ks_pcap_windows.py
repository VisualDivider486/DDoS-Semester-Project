#!/usr/bin/env python3
"""
KS-test between 500 s windows of a benign pcap and a SYN-flood pcap.

Usage:
    pip install dpkt scipy pandas numpy
    python ks_pcap_windows.py benign.pcap attack.pcap [window_seconds] [attack_windows]

    attack_windows: optional comma-separated attack window numbers to compare against,
                    e.g. "0" or "0,1". Default: all attack windows.

Outputs:
    ks_all_pairs.csv       - D statistic for every (benign window, attack window, feature)
    ks_benign_ranking.csv  - benign windows ranked by mean D vs. all attack windows

Lowest mean D  -> benign window most similar to the attack capture
Highest mean D -> benign window most different from the attack capture
"""
import sys
import dpkt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

WINDOW = 500.0
SYN = 0x02
ACK = 0x10


def load_pcap(path):
    """Return a DataFrame with one row per IPv4 packet (Ethernet link layer assumed)."""
    rows = []
    with open(path, "rb") as f:
        try:
            reader = dpkt.pcap.Reader(f)
        except ValueError:
            f.seek(0)
            reader = dpkt.pcapng.Reader(f)
        for ts, buf in reader:
            try:
                ip = dpkt.ethernet.Ethernet(buf).data
                if not isinstance(ip, dpkt.ip.IP):
                    continue
                l4 = ip.data
                if isinstance(l4, dpkt.tcp.TCP):
                    flags, win = l4.flags, l4.win
                else:
                    flags, win = 0, 0
                rows.append((ts, len(buf), ip.ttl, win, flags,
                             int.from_bytes(ip.src, "big")))
            except Exception:
                continue
    df = pd.DataFrame(rows, columns=["ts", "len", "ttl", "win", "flags", "src"])
    return df.sort_values("ts").reset_index(drop=True)


def split_windows(df, window):
    t0 = df["ts"].iloc[0]
    df = df.assign(win_id=((df["ts"] - t0) // window).astype(int))
    return {w: g.reset_index(drop=True) for w, g in df.groupby("win_id")}


def window_features(g, window):
    """Return {feature_name: 1-D numpy array of samples} for one window."""
    feats = {
        "pkt_len": g["len"].to_numpy(float),
        "ttl": g["ttl"].to_numpy(float),
        "tcp_win": g["win"].to_numpy(float),
        "iat": np.diff(g["ts"].to_numpy()),
    }
    # per-second rate features (empty seconds count as 0)
    sec = ((g["ts"] - g["ts"].iloc[0]) // 1).astype(int)
    n_sec = int(min(window, np.ceil(g["ts"].iloc[-1] - g["ts"].iloc[0]) + 1))
    idx = range(n_sec)
    is_syn = ((g["flags"] & SYN) != 0) & ((g["flags"] & ACK) == 0)
    feats["pps"] = sec.value_counts().reindex(idx, fill_value=0).to_numpy(float)
    feats["syn_ps"] = sec[is_syn].value_counts().reindex(idx, fill_value=0).to_numpy(float)
    feats["uniq_src_ps"] = (
        g.groupby(sec)["src"].nunique().reindex(idx, fill_value=0).to_numpy(float)
    )
    return feats


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    benign_path, attack_path = sys.argv[1], sys.argv[2]
    window = float(sys.argv[3]) if len(sys.argv) > 3 else WINDOW
    keep = None
    if len(sys.argv) > 4:
        keep = {int(x) for x in sys.argv[4].split(",")}

    print("Loading pcaps...")
    benign = split_windows(load_pcap(benign_path), window)
    attack = split_windows(load_pcap(attack_path), window)

    # drop tiny trailing windows (too few samples for a meaningful KS)
    benign = {k: v for k, v in benign.items() if len(v) > 100}
    attack = {k: v for k, v in attack.items() if len(v) > 100}
    if keep is not None:
        attack = {k: v for k, v in attack.items() if k in keep}
    print(f"Benign windows: {len(benign)} | Attack windows: {len(attack)}")

    b_feats = {k: window_features(v, window) for k, v in benign.items()}
    a_feats = {k: window_features(v, window) for k, v in attack.items()}

    records = []
    for bw, bf in b_feats.items():
        for aw, af in a_feats.items():
            for name in bf:
                if len(bf[name]) < 2 or len(af[name]) < 2:
                    continue
                d, p = ks_2samp(bf[name], af[name])
                records.append((bw, aw, name, d, p))
    res = pd.DataFrame(records, columns=["benign_win", "attack_win", "feature", "D", "p"])
    res.to_csv("ks_all_pairs.csv", index=False)

    # Rank benign windows: mean D over features, then over attack windows
    per_feature = res.groupby(["benign_win", "feature"])["D"].mean().unstack()
    per_feature["mean_D"] = per_feature.mean(axis=1)
    ranking = per_feature.sort_values("mean_D")
    ranking.to_csv("ks_benign_ranking.csv")
    by_attack = res.groupby(["benign_win", "attack_win"])["D"].mean().unstack()
    by_attack.to_csv("ks_benign_vs_each_attack_window.csv")

    print("\nBenign windows ranked (lowest mean D = most similar to attack):")
    print(ranking.round(3).to_string())
    print(f"\nMost similar benign window : {ranking.index[0]}")
    print(f"Most different benign window: {ranking.index[-1]}")


if __name__ == "__main__":
    main()
