"""Streaming per-epoch feature extractor for the DNS amplification study.
Reads a pcap packet by packet (time order), updates exact counters, and at each
epoch boundary writes one row of features, then resets. Epochs are aligned to
floor(ts / epoch) so all epoch sizes share one clock. Empty epochs are emitted as zero rows.

usage: python extract_features.py trace.pcap out_prefix 0.5 1 5
"""
import sys, struct, math, csv, socket
from collections import Counter
import dpkt

SIZE_BINS = 12          # 128-byte bins, last bin catches everything >= 1408 B
LARGE = 512             # "large packet" threshold in bytes

def entropy(c):
    n = sum(c.values())
    return -sum(v / n * math.log2(v / n) for v in c.values()) if n else 0.0

class Epoch:
    def __init__(self):
        self.pkts = self.bytes = self.udp_pkts = self.udp_bytes = 0
        self.frag = self.large = self.sp53 = self.sp53_bytes = 0
        self.hist = [0] * SIZE_BINS
        self.src, self.dst = Counter(), Counter()
        self.sport, self.dport = Counter(), Counter()
        self.src53 = set()

COLS = (["epoch_start", "pkts", "pkt_rate", "udp_byte_rate", "avg_bytes_per_pkt",
         "frag_pkts", "frag_share", "large_pkts", "udp_share",
         "sport53_pkts", "sport53_bytes", "port53_share_udp",
         "distinct_src", "src_entropy", "dst_entropy", "sport_entropy", "dport_entropy",
         "top_src_share", "distinct_src_port53"]
        + [f"hist{i}" for i in range(SIZE_BINS)])

def row(t0, e, L):
    n, u = e.pkts, e.udp_pkts
    top = max(e.src.values()) / n if n else 0.0
    return ([round(t0, 3), n, n / L, e.udp_bytes / L, e.bytes / n if n else 0.0,
             e.frag, e.frag / n if n else 0.0, e.large, u / n if n else 0.0,
             e.sp53, e.sp53_bytes, e.sp53 / u if u else 0.0,
             len(e.src), entropy(e.src), entropy(e.dst), entropy(e.sport), entropy(e.dport),
             top, len(e.src53)] + e.hist)

def run(pcap, L, out):
    w = csv.writer(open(out, "w", newline=""))
    w.writerow(COLS)
    cur, e, nrows = None, Epoch(), 0
    for ts, buf in dpkt.pcap.Reader(open(pcap, "rb")):
        k = math.floor(ts / L)
        if cur is None:
            cur = k
        while k > cur:                       # close finished epochs (incl. empty ones)
            w.writerow(row(cur * L, e, L)); nrows += 1
            e, cur = Epoch(), cur + 1
        try:
            ip = dpkt.ethernet.Ethernet(buf).data
        except Exception:
            continue
        if not isinstance(ip, dpkt.ip.IP):
            continue                          # drop STP/OSPF/ARP noise
        size = len(buf)
        e.pkts += 1; e.bytes += size
        e.hist[min(size // 128, SIZE_BINS - 1)] += 1
        e.large += size > LARGE
        s, d = socket.inet_ntoa(ip.src), socket.inet_ntoa(ip.dst)
        e.src[s] += 1; e.dst[d] += 1
        if ip.mf or ip.offset:
            e.frag += 1
        if ip.p != 17:
            continue
        e.udp_pkts += 1; e.udp_bytes += size
        if ip.offset == 0:                    # UDP header only visible in the first fragment
            hdr = bytes(ip.data)[:8]
            if len(hdr) >= 4:
                sp, dp = struct.unpack("!HH", hdr[:4])
                e.sport[sp] += 1; e.dport[dp] += 1
                if sp == 53:
                    e.sp53 += 1; e.sp53_bytes += size; e.src53.add(s)
    if cur is not None:
        w.writerow(row(cur * L, e, L)); nrows += 1
    return nrows

if __name__ == "__main__":
    pcap, prefix, sizes = sys.argv[1], sys.argv[2], sys.argv[3:]
    for L in map(float, sizes):
        out = f"{prefix}_{L:g}s.csv"
        print(out, run(pcap, L, out), "epochs")
