#!/usr/bin/env python3
"""
One SYNTHETIC victim-side pcap containing several DNS amplification variants
in different phases (offline file only; RFC 5737 addresses; random DNSSEC bytes).
Requires gen_dns_amp_pcap.py in the same directory.

Per-packet labels go to <out>_labels.csv with columns:
frame_no, timestamp, label (benign|dns_amp), variant
"""
import argparse, csv, random
from scapy.all import fragment, wrpcap
import gen_dns_amp_pcap as g

# (name, qtype, start_s, end_s, responses/s, dnssec_ok, reflector_subset)
PHASES = [
    ("txt_flood",      "txt",    10, 20,  80, False, "all"),
    ("any_dnssec",     "any",    20, 30, 120, True,  "all"),
    ("dnskey_flood",   "dnskey", 30, 40, 150, True,  "all"),
    ("rrsig_flood",    "rrsig",  40, 50, 200, True,  "all"),
    ("low_slow_txt",   "txt",     5, 55,  10, False, "few"),   # overlaps the others
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dns_amp_multi.pcap")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--duration", type=float, default=60.0)
    a = ap.parse_args()
    random.seed(a.seed)
    t0 = 1_700_000_000.0
    pkts, lab, var = [], [], []

    t = 0.0
    while t < a.duration:                       # benign background
        t += random.expovariate(20)
        for p in g.benign_exchange(t0 + t, random.choice(g.CLIENTS)):
            pkts.append(p); lab.append("benign"); var.append("benign")

    few = random.sample(g.RESOLVERS, 5)
    for name, q, s, e, pps, do, subset in PHASES:
        pool = g.RESOLVERS if subset == "all" else few
        lo, hi = (2800, 3800) if q in ("any", "txt") else (1800, 3200)
        t = s
        while t < e:
            t += random.expovariate(pps)
            r = g.amp_response(random.choice(pool), random.randint(1024, 65535),
                               random.randint(0, 65535), "isc.org.", q,
                               random.randint(lo, hi), dnssec_ok=do)
            for i, f in enumerate(fragment(r, fragsize=1480)):
                f.time = t0 + t + i * 0.0001
                pkts.append(f); lab.append("dns_amp"); var.append(name)

    order = sorted(range(len(pkts)), key=lambda i: pkts[i].time)
    pkts = [pkts[i] for i in order]; lab = [lab[i] for i in order]; var = [var[i] for i in order]
    wrpcap(a.out, pkts)
    csvp = a.out.rsplit(".", 1)[0] + "_labels.csv"
    with open(csvp, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["frame_no", "timestamp", "label", "variant"])
        for n, (p, l, v) in enumerate(zip(pkts, lab, var), 1):
            w.writerow([n, f"{float(p.time):.6f}", l, v])
    from collections import Counter
    print(f"wrote {a.out}: {len(pkts)} packets"); 
    for k, v in Counter(var).items(): print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
