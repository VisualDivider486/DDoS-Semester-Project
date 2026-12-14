"""Generate a long synthetic DNS-amplification trace in the style of dns_amp_multi.pcap.

Timeline (seconds from t0 = 1700000000):
  0-500      benign only                      -> calibration block
  500-1600   benign test + 6 attack bursts    -> 500 s benign gaps + 600 s attack
Each burst lasts 100 s = 4 flood variants x 25 s (order rotated per burst) plus a
low-and-slow TXT stream running from 5 s before the burst to 5 s after it.
Benign DNS (clients 192.0.2.x <-> resolver 203.0.113.53) runs the whole time, also during bursts.

usage: python generate_dns_amp_long.py [--seed 1] [--out dns_amp_long] [--chunk 0]
  writes <out>.pcap, <out>_labels.csv, <out>_truth.json   (--chunk N splits the pcap every N seconds)
"""
import argparse, json, struct
import numpy as np
import dpkt

T0 = 1700000000.0
TOTAL = 1600
GAPS = [60, 80, 70, 75, 65, 80, 70]              # benign gaps before/between/after bursts (sum 500)
BURST = 100                                      # seconds per burst
CALIB = 500                                      # attack-free calibration block
VARIANTS = {   # name: (datagrams/s, udp length range, DNS answer-count range, qtype)
    "txt_flood":    (75.0, (2995, 3903), (13, 17), 16),
    "any_dnssec":   (119.0, (2822, 4060), (11, 21), 255),
    "dnskey_flood": (154.0, (1815, 3476), (7, 20), 48),
    "rrsig_flood":  (201.0, (1830, 3478), (6, 22), 46),
}
LOWSLOW = ("low_slow_txt", 9.7, (2995, 3903), (13, 17), 16)
DOMAINS = ("example.org debian.org ubuntu.com kernel.org python.org github.com wikipedia.org mozilla.org "
           "apache.org gnu.org openssl.org curl.se isc.org ietf.org iana.org ripe.net arin.net nist.gov "
           "mit.edu cmu.edu stanford.edu aau.dk dtu.dk ku.dk dr.dk tv2.dk eff.org tor.org signal.org "
           "archlinux.org fedoraproject.org").split()
SRC_MAC, DST_MAC = bytes.fromhex("02000000000a"), bytes.fromhex("0200000000fe")  # client side / upstream side

def ip_hdr(src, dst, total_len, ipid, flags_off, proto=17):
    h = struct.pack("!BBHHHBBH4s4s", 0x45, 0, total_len, ipid, flags_off, 64, proto, 0, src, dst)
    s = sum(struct.unpack("!10H", h)); s = (s & 0xFFFF) + (s >> 16); s = (s & 0xFFFF) + (s >> 16)
    return h[:10] + struct.pack("!H", ~s & 0xFFFF) + h[12:]

def ipb(a): return bytes(int(x) for x in a.split("."))

def qname(name):
    return b"".join(bytes([len(l)]) + l.encode() for l in name.split(".")) + b"\x00"

def eth(dst_mac, src_mac, ip): return dst_mac + src_mac + b"\x08\x00" + ip

def benign(rng, out):
    clients = [f"192.0.2.{i}" for i in range(1, 31)]
    w = rng.uniform(0.6, 1.6, 30); w /= w.sum()
    phase = rng.uniform(0, 6.28)
    t = 0.0
    while t < TOTAL:
        rate = 21.0 * (1 + 0.25 * np.sin(2 * np.pi * t / 400 + phase))
        t += rng.exponential(1 / rate)
        if t >= TOTAL: break
        c = clients[rng.choice(30, p=w)]; dom = DOMAINS[rng.integers(len(DOMAINS))]
        qid = int(rng.integers(0, 65536)); sp = int(rng.integers(1024, 65536))
        qn = qname(dom)
        qdns = struct.pack("!HHHHHH", qid, 0x0100, 1, 0, 0, 0) + qn + struct.pack("!HH", 1, 1)
        udp = struct.pack("!HHHH", sp, 53, 8 + len(qdns), 0) + qdns
        pkt = eth(DST_MAC, SRC_MAC, ip_hdr(ipb(c), ipb("203.0.113.53"), 20 + len(udp), 1, 0) + udp)
        out.append((T0 + t, pkt, "benign", "benign"))
        rdns = struct.pack("!HHHHHH", qid, 0x8180, 1, 1, 0, 0) + qn + struct.pack("!HH", 1, 1) + \
               qn + struct.pack("!HHIH4s", 1, 1, 300, 4, bytes(rng.integers(1, 255, 4).tolist()))
        udp = struct.pack("!HHHH", 53, sp, 8 + len(rdns), 0) + rdns
        pkt = eth(SRC_MAC, DST_MAC, ip_hdr(ipb("203.0.113.53"), ipb(c), 20 + len(udp), 1, 0) + udp)
        out.append((T0 + t + float(rng.uniform(0.008, 0.02)), pkt, "benign", "benign"))

def attack_dgram(rng, ts, src, ulen, an_rng, qtype, out, name):
    ancount = int(rng.integers(an_rng[0], an_rng[1] + 1))
    qn = qname("isc.org")
    head = struct.pack("!HHHHHH", int(rng.integers(0, 65536)), 0x8180, 1, ancount, 0, 1) + qn + struct.pack("!HH", qtype, 1)
    dns = head + rng.bytes(ulen - 8 - len(head))
    udp = struct.pack("!HHHH", 53, int(rng.integers(1024, 65536)), ulen, 0) + dns
    ipid = int(rng.integers(1, 65536)); n = -(-ulen // 1480)
    for k in range(n):
        chunk = udp[k * 1480:(k + 1) * 1480]
        fo = (k * 185) | (0x2000 if k < n - 1 else 0)
        pkt = eth(DST_MAC, SRC_MAC, ip_hdr(ipb(src), ipb("203.0.113.10"), 20 + len(chunk), ipid, fo) + chunk)
        out.append((ts + k * 1e-4, pkt, "dns_amp", name))

def stream(rng, out, name, rate, t_a, t_b, ulen_rng, an_rng, qtype, pool):
    t = t_a
    while True:
        t += rng.exponential(1 / rate)
        if t >= t_b: break
        attack_dgram(rng, T0 + t, pool[rng.integers(len(pool))], int(rng.integers(*ulen_rng)), an_rng, qtype, out, name)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", default="dns_amp_long")
    ap.add_argument("--chunk", type=float, default=0, help="split pcap every N seconds (0 = one file)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out, truth = [], {"t0": T0, "calibration": [0, CALIB], "bursts": []}
    benign(rng, out)
    pool = [f"198.51.100.{i}" for i in range(1, 201)]
    slow_src = [pool[i] for i in rng.choice(200, 5, replace=False)]
    t = CALIB
    for b, gap in enumerate(GAPS):
        t += gap
        if b == len(GAPS) - 1: break
        scale = float(rng.uniform(0.7, 1.3)); order = list(rng.permutation(list(VARIANTS)))
        info = {"start": t, "end": t + BURST, "scale": round(scale, 2), "variants": []}
        for k, v in enumerate(order):
            rate, ul, an, qt = VARIANTS[v]
            d = BURST / len(VARIANTS)
            stream(rng, out, v, rate * scale, t + d * k, t + d * (k + 1), ul, an, qt, pool)
            info["variants"].append([v, t + d * k, t + d * (k + 1)])
        n, rate, ul, an, qt = LOWSLOW
        stream(rng, out, n, rate * scale, t - 5, t + BURST + 5, ul, an, qt, slow_src)
        info["low_slow"] = [t - 5, t + BURST + 5]
        truth["bursts"].append(info); t += BURST
    out.sort(key=lambda r: round(r[0], 6))
    for i, r in enumerate(out):                       # quantise to microseconds
        out[i] = (round(r[0], 6),) + r[1:]
    out.sort(key=lambda r: r[0])
    # pcap (optionally chunked) and labels
    files, f, w, cur = [], None, None, -1
    with open(f"{a.out}_labels.csv", "w") as lf:
        lf.write("frame_no,timestamp,label,variant\n")
        for i, (ts, pkt, lab, var) in enumerate(out, 1):
            idx = int((ts - T0) // a.chunk) if a.chunk else 0
            if idx != cur:
                if f: f.close()
                name = f"{a.out}.pcap" if not a.chunk else f"{a.out}_{idx:03d}.pcap"
                f = open(name, "wb"); w = dpkt.pcap.Writer(f); files.append(name); cur = idx
            w.writepkt(pkt, ts)
            lf.write(f"{i},{ts:.6f},{lab},{var}\n")
    if f: f.close()
    truth["packets"] = len(out); truth["files"] = files
    json.dump(truth, open(f"{a.out}_truth.json", "w"), indent=1)
    print(len(out), "packets;", len(files), "pcap file(s);", sum(r[2] != "benign" for r in out), "attack packets")

if __name__ == "__main__":
    main()