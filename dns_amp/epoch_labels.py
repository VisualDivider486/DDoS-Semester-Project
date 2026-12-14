#!/usr/bin/env python3
"""CIC-DDoS2019 DNS flow-to-epoch labels, without changing feature files.

Python 3.9+; standard library only. Classic Ethernet PCAP (micro/nanosecond).
Run with no arguments for the agreed development paths, or see --help.
CSV timestamps are naive local timestamps; +4h verified on sample packets.
Label 1=attack, 0=benign, -1=indeterminate (including empty epochs).
Fragment-derived labels are inferred, not independent packet annotations.
"""
import argparse
import csv
import json
import socket
import struct
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

US = 1_000_000
HALF = 500_000
ROOT = Path(r"C:\Users\kwsta\Downloads\project")
LABEL_CSV = ROOT / "csv/CSV-01-12/01-12/DrDoS_DNS.csv"
PCAPS = ROOT / "pcaps/dns_amplification_pcaps"
FEATURES = ROOT / "cic2019_split/development"
EPOCHS = (0.5, 1, 5)
COLUMNS = ("direct_attack", "direct_benign", "fragment_attack",
           "fragment_benign", "unmatched", "ambiguous")
# Codes for matching: 0=no evidence, 1=benign, 2=attack, 4=other/unknown.
# Multiple different label bits indicate ambiguous matching.

def stamp_us(value, offset_us):
    d = datetime.fromisoformat(value.strip())
    if d.tzinfo is not None:
        raise ValueError("Expected naive CSV timestamps")
    delta = d.replace(tzinfo=timezone.utc) - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86400 + delta.seconds) * US + delta.microseconds + offset_us

def flow_key(src, sport, dst, dport, proto):
    a, b = src + struct.pack("!H", sport), dst + struct.pack("!H", dport)
    return bytes((proto,)) + (a+b if a <= b else b+a)

def merge_intervals(intervals):
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return ([a for a, b in merged], [b for a, b in merged])

def load_flows(path, start, end, offset_us):
    """Read the entire CSV, retaining only intervals overlapping our window."""
    raw = defaultdict(list)
    stats = Counter()
    min_start = max_end = None
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = [x.strip() for x in next(reader)]
        names = ["Source IP", "Source Port", "Destination IP", "Destination Port",
                 "Protocol", "Timestamp", "Flow Duration", "Label"]
        pos = [header.index(n) for n in names]
        for row in reader:
            stats["csv_rows"] += 1
            if stats["csv_rows"] % 500_000 == 0:
                print(f"CSV rows scanned: {stats['csv_rows']:,}", flush=True)
            try:
                s, sp, d, dp, proto, ts, duration, label = (row[i] for i in pos)
                a = stamp_us(ts, offset_us)
                dur = int(duration)
                if dur < 0:
                    raise ValueError("negative flow duration")
                b = a + dur
                min_start = a if min_start is None else min(min_start, a)
                max_end = b if max_end is None else max(max_end, b)
                if b < start or a >= end:
                    continue
                pr, sp, dp = int(proto), int(sp), int(dp)
                if pr not in (6,17):
                    sp = dp = 0
                k = flow_key(socket.inet_aton(s.strip()), sp,
                             socket.inet_aton(d.strip()), dp, pr)
                label = label.strip().upper()
                bit = 2 if label == "DRDOS_DNS" else 1 if label == "BENIGN" else 4
                raw[k].append((a, b, bit))
                stats["retained_flows"] += 1
                stats["retained_" + label] += 1
            except (ValueError, OSError, IndexError, OverflowError, struct.error) as exc:
                # A malformed label row could hide contradictory evidence.
                # Fail rather than silently treating that row as absent.
                raise ValueError(f"CSV row {reader.line_num}: {exc}") from exc
    if not raw:
        raise RuntimeError("No labelled flows overlap the selected time window.")
    # Most keys have only one or a few intervals. Avoid allocating several
    # additional dictionaries/lists per key. Merge only high-reuse keys.
    for k, intervals in raw.items():
        if len(intervals) > 8:
            groups = defaultdict(list)
            for a, b, bit in intervals:
                groups[bit].append((a,b))
            raw[k] = tuple((bit, *merge_intervals(v)) for bit,v in groups.items())
    stats["indexed_keys"] = len(raw)
    stats["csv_min_start_us"] = min_start
    stats["csv_max_end_us"] = max_end
    return raw, dict(stats)

def match(index, key, t):
    mask = 0
    intervals = index.get(key)
    if intervals is None:
        return 0
    if isinstance(intervals, list):
        for a,b,bit in intervals:
            if a <= t <= b:
                mask |= bit
    else:
        for bit, starts, ends in intervals:
            i = bisect_right(starts, t) - 1
            if i >= 0 and t <= ends[i]:
                mask |= bit
    return mask

def iter_pcap(path):
    formats = {b"\xd4\xc3\xb2\xa1": ("<", 1),
               b"\xa1\xb2\xc3\xd4": (">", 1),
               b"\x4d\x3c\xb2\xa1": ("<", 1000),
               b"\xa1\xb2\x3c\x4d": (">", 1000)}
    with path.open("rb", buffering=1024*1024) as f:
        header = f.read(24)
        if len(header) != 24 or header[:4] not in formats:
            raise ValueError(f"{path}: not a supported classic PCAP")
        endian, divisor = formats[header[:4]]
        if struct.unpack_from(endian+"I", header, 20)[0] != 1:
            raise ValueError(f"{path}: expected Ethernet link type 1")
        record = struct.Struct(endian+"IIII")
        while True:
            h = f.read(16)
            if not h:
                break
            if len(h) != 16:
                raise ValueError(f"{path}: truncated packet header")
            sec, sub, n, wire = record.unpack(h)
            frame = f.read(n)
            if len(frame) != n:
                raise ValueError(f"{path}: truncated packet data")
            yield sec*US + sub//divisor, frame

def decode(frame):
    """Same IPv4/Ethernet inclusion policy as the feature extractor."""
    if len(frame) < 14:
        return None
    typ = struct.unpack_from("!H", frame, 12)[0]
    off = 14
    while typ in (0x8100, 0x88A8, 0x9100):
        if len(frame) < off + 4:
            return None
        typ = struct.unpack_from("!H", frame, off+2)[0]
        off += 4
    if typ != 0x0800 or len(frame) < off+20:
        return None
    ihl = (frame[off] & 15)*4
    length, ident, flags = struct.unpack_from("!HHH", frame, off+2)
    if ihl < 20 or length < ihl or len(frame) < off+ihl:
        return None
    return (frame[off+12:off+16], frame[off+16:off+20], frame[off+9],
            ident, (flags & 8191)*8, bool(flags & 8192),
            frame[off+ihl:off+length], length-ihl)

class Matcher:
    def __init__(self, index, fragment_us):
        self.index = index
        self.window = fragment_us
        self.firsts = {}
        self.last_cleanup = None
        self.diagnostics = Counter()

    def classify(self, t, ip):
        src, dst, proto, ident, off, mf, payload, plen = ip
        if self.last_cleanup is None or t-self.last_cleanup >= US:
            cutoff = t-self.window
            self.firsts = {k: live for k, values in self.firsts.items()
                           if (live := [v for v in values if v[0] >= cutoff])}
            self.last_cleanup = t
        if off == 0:
            if proto in (6, 17):
                if len(payload) < 4:
                    self.diagnostics["missing_transport_header"] += 1
                    return 0, False
                sp, dp = struct.unpack_from("!HH", payload)
            else:
                sp = dp = 0
            mask = match(self.index, flow_key(src, sp, dst, dp, proto), t)
            if proto == 17 and mf:
                # Store every observed first fragment, including unmatched ones.
                # UDP length is used to reject incompatible fragment candidates.
                udp_len = struct.unpack_from("!H", payload, 4)[0] if len(payload)>=8 else 0
                k = (src, dst, proto, ident)
                values = [v for v in self.firsts.get(k, ()) if t-v[0] <= self.window]
                values.append((t, udp_len, plen, mask))
                self.firsts[k] = values
            return mask, False
        if proto != 17:
            self.diagnostics["non_udp_noninitial"] += 1
            return 0, True
        candidates = []
        for ft, udp_len, first_len, mask in self.firsts.get((src,dst,proto,ident), ()):
            if not 0 <= t-ft <= self.window:
                continue
            if udp_len < 8 or off < first_len or len(payload) != plen:
                continue
            # A last fragment must end exactly at the UDP datagram length.
            if (mf and off+plen < udp_len) or (not mf and off+plen == udp_len):
                candidates.append(mask)
        if not candidates:
            self.diagnostics["fragment_no_compatible_first"] += 1
            return 0, True
        if len(candidates) > 1:
            self.diagnostics["fragment_multiple_candidates"] += 1
        if all(m == candidates[0] for m in candidates):
            return candidates[0], True
        self.diagnostics["fragment_conflicting_candidates"] += 1
        return 4, True

def count_packet(row, mask, fragment):
    if mask == 2:
        row[2 if fragment else 0] += 1
    elif mask == 1:
        row[3 if fragment else 1] += 1
    elif mask == 0:
        row[4] += 1
    else:
        row[5] += 1

def read_features(folder):
    result = {}
    for e in EPOCHS:
        path = folder / f"features_{e:g}s.csv"
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = [(round(float(r["epoch_start"])*US), int(r["pkts"]))
                    for r in csv.DictReader(f)]
        step = round(e*US)
        if not rows or any(t % step or n < 0 for t,n in rows):
            raise ValueError(f"Invalid feature epochs: {path}")
        if any(b[0]-a[0] != step for a,b in zip(rows, rows[1:])):
            raise ValueError(f"Non-contiguous feature epochs: {path}")
        result[e] = rows
    start, end = result[0.5][0][0], result[0.5][-1][0]+HALF
    for e, rows in result.items():
        if rows[0][0] != start or rows[-1][0]+round(e*US) != end:
            raise ValueError("Feature time ranges differ.")
        k = round(e/0.5)
        for i, (_, n) in enumerate(rows):
            if n != sum(v for _,v in result[0.5][i*k:(i+1)*k]):
                raise ValueError(f"Feature packet totals disagree at {e:g}s epoch {i}")
    return result, start, end

def label_row(t, counts):
    a = counts[0]+counts[2]
    b = counts[1]+counts[3]
    u = counts[4]+counts[5]
    n = a+b+u
    labels = [-1 if not n else 1 if 100*a >= threshold*n
              else 0 if 100*(a+u) < threshold*n else -1
              for threshold in (10,25,50)]
    return [t/US, n, a,b,*counts, (a+b)/n if n else "",
            a/n if n else "", (a+u)/n if n else "", *labels]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=LABEL_CSV)
    parser.add_argument("--pcaps", type=Path, default=PCAPS)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--offset-hours", type=float, default=4)
    parser.add_argument("--fragment-ms", type=float, default=10)
    args = parser.parse_args()
    if args.fragment_ms <= 0:
        parser.error("--fragment-ms must be positive")
    features, start, end = read_features(args.features)
    manifest = json.loads((args.manifest or args.features.parent/"split_manifest.json").read_text(encoding="utf-8"))
    window = round(args.fragment_ms*1000)
    warm = start-window
    files = [r for r in manifest["files"]
             if round(r["last"]*US) >= warm and round(r["first"]*US) < end]
    if not files:
        raise RuntimeError("No PCAPs overlap the feature epochs.")
    files.sort(key=lambda r:r["first"])
    output = args.output or args.features
    targets = [output/f"labels_{e:g}s.csv" for e in EPOCHS]+[output/"label_report.json"]
    if any(f.exists() for f in targets):
        raise FileExistsError("Label outputs already exist. Move them or choose --output.")
    print(f"Window UTC: {datetime.fromtimestamp(start/US,timezone.utc)} to "
          f"{datetime.fromtimestamp(end/US,timezone.utc)} (end exclusive)", flush=True)
    print(f"Expected IPv4 packets: {sum(n for _,n in features[0.5]):,}; PCAP files: {len(files)}", flush=True)
    print("Indexing labelled flows...", flush=True)
    index, flow_stats = load_flows(args.csv, warm, end, round(args.offset_hours*3600*US))
    print(json.dumps(flow_stats, indent=2), flush=True)
    matcher = Matcher(index, window)
    counts = [[0]*len(COLUMNS) for _ in features[0.5]]
    previous = None
    processed = 0
    for i, meta in enumerate(files, 1):
        path = args.pcaps/meta["file"]
        print(f"PCAP {i}/{len(files)}: {path.name} | counted {processed:,}", flush=True)
        for t, frame in iter_pcap(path):
            if previous is not None and t < previous:
                raise RuntimeError(f"Out-of-order timestamp: {path}")
            previous = t
            if t < warm:
                continue
            if t >= end:
                break
            ip = decode(frame)
            if ip is None:
                continue
            mask, fragment = matcher.classify(t, ip)
            if t >= start:
                count_packet(counts[(t-start)//HALF], mask, fragment)
                processed += 1
    # Do not publish labels if the packet population differs from the features.
    mismatches = [(t/US,n,sum(c)) for (t,n),c in zip(features[0.5],counts) if n != sum(c)]
    if mismatches:
        raise RuntimeError(f"{len(mismatches)} epoch packet-count mismatches; "
                           f"first (epoch,expected,actual): {mismatches[:10]}")
    totals = [sum(c[j] for c in counts) for j in range(len(COLUMNS))]
    report = {"offset_hours_added_to_csv":args.offset_hours,
              "fragment_window_ms":args.fragment_ms,
              "fragment_policy":"Prior compatible first UDP fragment(s); all candidates must agree; no forward lookup.",
              "timestamp_policy":"Inclusive flow interval; exact microseconds; bidirectional five-tuple.",
              "start_epoch":start/US,"end_epoch_exclusive":end/US,
              "pcap_files":[r["file"] for r in files],
              "flow_index":flow_stats,"packet_counts":dict(zip(COLUMNS,totals)),
              "total_packets":processed,"matched_fraction":sum(totals[:4])/processed if processed else None,
              "direct_matched_fraction":sum(totals[:2])/processed if processed else None,
              "packet_counts_match_features":True,
              "fragment_diagnostics_including_warmup":dict(matcher.diagnostics),
              "label_counts":{}}
    output.mkdir(parents=True,exist_ok=True)
    header = ["epoch_start","pkts","attack_pkts","benign_pkts",*COLUMNS,
              "matched_fraction","attack_ratio_lower","attack_ratio_upper",
              "label_10","label_25","label_50"]
    for e in EPOCHS:
        k = round(e/0.5)
        rows = [label_row(t,[sum(c[j] for c in counts[i*k:(i+1)*k])
                             for j in range(len(COLUMNS))])
                for i,(t,n) in enumerate(features[e])]
        with (output/f"labels_{e:g}s.csv").open("x",newline="",encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        report["label_counts"][f"{e:g}s"] = {
            str(th):dict(Counter(str(row[-3+j]) for row in rows))
            for j,th in enumerate((10,25,50))}
    with (output/"label_report.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2),flush=True)
    print("Finished. Review coverage and indeterminate epochs before detector evaluation.",flush=True)

if __name__ == "__main__":
    main()
