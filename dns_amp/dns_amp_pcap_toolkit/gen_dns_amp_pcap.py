#!/usr/bin/env python3
"""
Generate a SYNTHETIC victim-side capture of a DNS amplification (reflection) attack.

- Writes a .pcap file only; nothing is ever sent on a network.
- Uses RFC 5737 documentation address ranges, so nothing maps to real hosts.
- Also writes a per-packet label CSV (benign / dns_amp) for IDS / feature-extraction testing.

Usage: python3 gen_dns_amp_pcap.py [--out dns_amp.pcap] [--qtype any|txt|dnskey|rrsig] [--seed 1]
"""
import argparse, csv, random
from scapy.all import (Ether, IP, UDP, DNS, DNSQR, DNSRR, DNSRROPT,
                       fragment, wrpcap, Raw)

VICTIM = "203.0.113.10"                     # victim (TEST-NET-3)
RESOLVERS = [f"198.51.100.{i}" for i in range(1, 201)]   # reflectors (TEST-NET-2)
CLIENTS = [f"192.0.2.{i}" for i in range(1, 31)]         # benign clients (TEST-NET-1)
LOCAL_DNS = "203.0.113.53"                  # victim network's own resolver

V_MAC, R_MAC = "02:00:00:00:00:0a", "02:00:00:00:00:fe"


QTYPES = {"any": 255, "txt": 16, "dnskey": 48, "rrsig": 46}


def _rrsig_rdata(qname, covered, alg=13, siglen=64):
    """Structurally plausible RRSIG RDATA (random signature bytes)."""
    signer = b"\x03isc\x03org\x00"
    return (covered.to_bytes(2, "big") + bytes([alg, 2]) +
            (3600).to_bytes(4, "big") + (1_700_500_000).to_bytes(4, "big") +
            (1_699_500_000).to_bytes(4, "big") +
            random.randint(1, 65535).to_bytes(2, "big") + signer +
            random.randbytes(siglen))


def _dnskey_rdata(alg=8, keylen=256):
    """Structurally plausible DNSKEY RDATA (random key bytes). 256=ZSK, 257=KSK."""
    flags = random.choice([256, 257])
    return flags.to_bytes(2, "big") + bytes([3, alg]) + random.randbytes(keylen)


def _record(kind, qname):
    if kind == "txt":
        return DNSRR(rrname=qname, type="TXT", ttl=300, rdata="v=spf1 " + "x" * 200)
    if kind == "dnskey":
        return DNSRR(rrname=qname, type=48, ttl=3600, rdata=_dnskey_rdata(8, random.choice([128, 256])))
    # rrsig (RSA-2048 style signature = 256 bytes; ECDSA-P256 = 64)
    return DNSRR(rrname=qname, type=46, ttl=3600,
                 rdata=_rrsig_rdata(qname, random.choice([1, 2, 15, 16, 48]),
                                    random.choice([8, 13]), random.choice([64, 256])))


def amp_response(src, dport, txid, qname, mode, size, dnssec_ok=True):
    """
    Reflected response. mode: any | txt | dnskey | rrsig.
    'any' mixes TXT + DNSKEY + RRSIG records (typical worst case with DO=1).
    Adds EDNS0 OPT (4096-byte UDP payload, DO bit) so the response is DNSSEC-style.
    """
    kinds = {"any": ["txt", "dnskey", "rrsig"], "txt": ["txt"],
             "dnskey": ["dnskey", "rrsig"], "rrsig": ["rrsig"]}[mode]
    qd = DNSQR(qname=qname, qtype=QTYPES[mode])
    answers, n = None, 0
    while True:
        rr = _record(kinds[n % len(kinds)], qname)
        answers = rr if answers is None else answers / rr
        n += 1
        ar = DNSRROPT(rclass=4096, z=0x8000 if dnssec_ok else 0)
        probe = DNS(id=txid, qr=1, rd=1, ra=1, qd=qd, an=answers, ancount=n,
                    ar=ar, arcount=1)
        if len(bytes(probe)) >= size:
            break
    return (Ether(src=R_MAC, dst=V_MAC) /
            IP(src=src, dst=VICTIM, id=random.randint(1, 65535)) /
            UDP(sport=53, dport=dport) / probe)


def benign_exchange(t, client):
    """Normal small A-record lookup seen at the victim network's resolver."""
    name = random.choice(["example.org.", "wikipedia.org.", "aau.dk.", "debian.org."])
    sport, txid = random.randint(1024, 65535), random.randint(0, 65535)
    q = (Ether(src=V_MAC, dst=R_MAC) / IP(src=client, dst=LOCAL_DNS) /
         UDP(sport=sport, dport=53) / DNS(id=txid, rd=1, qd=DNSQR(qname=name)))
    a = (Ether(src=R_MAC, dst=V_MAC) / IP(src=LOCAL_DNS, dst=client) /
         UDP(sport=53, dport=sport) /
         DNS(id=txid, qr=1, ra=1, qd=DNSQR(qname=name),
             an=DNSRR(rrname=name, ttl=60, rdata="93.184.216.34")))
    q.time, a.time = t, t + random.uniform(0.002, 0.03)
    return [q, a]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dns_amp.pcap")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--duration", type=float, default=60.0, help="seconds")
    ap.add_argument("--attack-start", type=float, default=15.0)
    ap.add_argument("--attack-end", type=float, default=45.0)
    ap.add_argument("--attack-pps", type=float, default=150.0,
                    help="reflected responses per second (before fragmentation)")
    ap.add_argument("--qtype", choices=["any", "txt", "dnskey", "rrsig"], default="any")
    ap.add_argument("--no-dnssec-ok", action="store_true", help="omit DO bit in OPT")
    args = ap.parse_args()
    random.seed(args.seed)

    t0 = 1_700_000_000.0
    pkts, labels = [], []

    # Background benign DNS across the whole window (~20 exchanges/s)
    t = 0.0
    while t < args.duration:
        t += random.expovariate(20)
        for p in benign_exchange(t0 + t, random.choice(CLIENTS)):
            pkts.append(p); labels.append("benign")

    # Reflected amplification responses arriving at the victim
    t = args.attack_start
    qname = "isc.org."          # classic large-ANY-response style name
    while t < args.attack_end:
        t += random.expovariate(args.attack_pps)
        lo, hi = (2800, 3800) if args.qtype in ("any", "txt") else (1800, 3200)
        resp = amp_response(random.choice(RESOLVERS),
                            dport=random.randint(1024, 65535),
                            txid=random.randint(0, 65535),
                            qname=qname, mode=args.qtype,
                            size=random.randint(lo, hi),
                            dnssec_ok=not args.no_dnssec_ok)
        # Responses exceed MTU -> IP fragmentation (first frag has UDP/DNS hdr)
        for i, f in enumerate(fragment(resp, fragsize=1480)):
            f.time = t0 + t + i * 0.0001
            pkts.append(f); labels.append("dns_amp")

    order = sorted(range(len(pkts)), key=lambda i: pkts[i].time)
    pkts = [pkts[i] for i in order]
    labels = [labels[i] for i in order]

    wrpcap(args.out, pkts)
    csv_path = args.out.rsplit(".", 1)[0] + "_labels.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_no", "timestamp", "label"])
        for n, (p, l) in enumerate(zip(pkts, labels), 1):
            w.writerow([n, f"{float(p.time):.6f}", l])

    atk = labels.count("dns_amp")
    print(f"wrote {args.out}: {len(pkts)} packets ({atk} attack, {len(pkts)-atk} benign)")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
