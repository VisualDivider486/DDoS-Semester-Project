"""Compute one row per complete window, relative to the first packet.

Expanded mode observes inbound IPv4 traffic to one victim and outbound TCP
responses from that victim. Sizes are IPv4 total lengths in bytes. IATs are
between consecutive inbound SYNs in the same epoch. Empty distributions and
zero-denominator fractions are represented by zero. Ratio denominators are
floored at one. retransmitted_syn_rate is repeated SYN packets / all SYNs.

Handshake approximation for ordinary TCP opens: match endpoint IPs/ports and
sequence acknowledgments modulo 2**32. A repeated client ISN on the same tuple
while pending is a retransmission. An acknowledged RST counts as a response.
An unanswered attempt times out; its SYN packets are counted at expiry.
Completion rate is observed complete attempts / original attempts expiring in
this epoch (duplicates folded into their attempt). Both outcome features use
only packets already observed, with a configurable timeout from the first SYN.
Incomplete attempts are sampled immediately before the epoch boundary.
One-sided captures undercount observed completions and overcount unanswered SYNs.
"""
import csv
import shutil
import subprocess
from collections import Counter, deque
from dataclasses import dataclass, field
from math import log2
from pathlib import Path
from statistics import median, pstdev
from tempfile import TemporaryDirectory
from decimal import Decimal


# Filename, victim, maximum duration, capture label, legacy CSV name
CAPTURES = [
    ("benign_chunk_00031_20170703181418.pcap", "192.168.10.50,192.168.10.3", 495, 0, "benign_31_1s.csv"),
    ("benign_chunk_00000_20170703135558.pcap", "192.168.10.50,192.168.10.3", None, 0, None),
    ("SYN_chunk_00000_20181103153628.pcap", "192.168.50.4", 49, 1, "syn_attack_1s.csv"),
    ("benign_chunk_00041_20170703193738.pcap", "192.168.10.50,192.168.10.3", 499, 0, "benign_41_1s.csv"),
    ("SYN5mil.pcap", "192.168.50.1", 236, 1, "syn_attack5mil_1s.csv"),
]
MASK = 0xffffffff


def entropy(counts):
    total = sum(counts.values())
    return -sum((n / total) * log2(n / total) for n in counts.values()) or 0.0


@dataclass
class Epoch:
    sources: Counter = field(default_factory=Counter)
    syn_sources: Counter = field(default_factory=Counter)
    ports: set = field(default_factory=set)
    sizes: list = field(default_factory=list)
    times: list = field(default_factory=list)
    syns: int = 0
    acks: int = 0
    replies: int = 0
    repeats: int = 0
    expired: int = 0
    completed: int = 0
    unanswered: int = 0

    def row(self, second, size, pending):
        packets = sum(self.sources.values())
        row = dict(epoch_start=second, syn_count=self.syns,
                   syn_ack_ratio=self.syns / max(self.acks, 1),
                   distinct_src=len(self.sources), src_entropy=entropy(self.sources),
                   pkt_rate=packets / size)
        gaps = [(b-a)*1000 for a, b in zip(self.times, self.times[1:])]
        row.update(
            syn_synack_ratio=self.syns / max(self.replies, 1),
            completed_handshake_rate=self.completed / max(self.expired, 1),
            unanswered_syn_count=self.unanswered, syn_distinct_src=len(self.syn_sources),
            syn_src_entropy=entropy(self.syn_sources),
            syn_distinct_dport=len(self.ports),
            syn_size_median=median(self.sizes) if self.sizes else 0,
            syn_iat_median_ms=median(gaps) if gaps else 0,
            syn_iat_sd_ms=pstdev(gaps) if gaps else 0,
            incomplete_handshakes=pending, retransmitted_syn_rate=self.repeats / max(self.syns, 1))
        return row


@dataclass
class Attempt:
    packets: int = 1
    server_next: int = None
    answered: bool = False
    done: bool = False


class Handshakes:
    def __init__(self, timeout):
        self.timeout = timeout
        self.pending = {}
        self.deadlines = deque()

    def expire(self, limit, epoch, inclusive=True):
        while self.deadlines:
            deadline, key, attempt = self.deadlines[0]
            if deadline > limit or (deadline == limit and not inclusive):
                break
            self.deadlines.popleft()
            if self.pending.get(key) is attempt:
                del self.pending[key]
            epoch.expired += 1
            epoch.completed += attempt.done
            if not attempt.answered:
                epoch.unanswered += attempt.packets

    def observe(self, t, ip, tcp, inbound, epoch):
        flags = tcp.flags
        if inbound and flags.S and not flags.A:
            key = (ip.src, tcp.sport, tcp.dport, (tcp.seq + 1) & MASK)
            attempt = self.pending.get(key)
            if attempt is None:
                attempt = Attempt()
                self.pending[key] = attempt
                self.deadlines.append((t + self.timeout, key, attempt))
            else:
                attempt.packets += 1
                epoch.repeats += 1
        elif not inbound and flags.A and (flags.S or flags.R):
            key = (ip.dst, tcp.dport, tcp.sport, tcp.ack)
            attempt = self.pending.get(key)
            if attempt:
                attempt.answered = True
                if flags.R:
                    del self.pending[key]
                else:
                    attempt.server_next = (tcp.seq + 1) & MASK
        elif inbound and flags.A and not flags.S:
            key = (ip.src, tcp.sport, tcp.dport, tcp.seq)
            attempt = self.pending.get(key)
            if attempt and (flags.R or tcp.ack == attempt.server_next):
                attempt.done = not flags.R
                del self.pending[key]


class TimestampOrderError(ValueError):
    pass


def aggregate(parts):
    """Combine raw observations before computing medians, gaps and ratios."""
    if len(parts) == 1:
        return parts[0]
    result = Epoch()
    for part in parts:
        result.sources.update(part.sources)
        result.syn_sources.update(part.syn_sources)
        result.ports.update(part.ports)
        result.sizes.extend(part.sizes)
        result.times.extend(part.times)
        for field_name in ("syns", "acks", "replies", "repeats", "expired", "completed", "unanswered"):
            setattr(result, field_name, getattr(result, field_name) + getattr(part, field_name))
    return result


def observe(packet, victim, tracker, epoch, t):
    from scapy.layers.inet import IP, TCP

    if IP not in packet:
        return
    ip = packet[IP]
    inbound = ip.dst in victim
    if inbound:
        epoch.sources[ip.src] += 1
    elif ip.src not in victim:
        return
    tcp = ip.payload
    if not isinstance(tcp, TCP):
        return
    flags = tcp.flags
    if inbound and flags.S and not flags.A:
        epoch.syns += 1
        epoch.syn_sources[ip.src] += 1
        epoch.ports.add(tcp.dport)
        epoch.sizes.append(ip.len)
        epoch.times.append(t)
    elif inbound and flags.A and not flags.S:
        epoch.acks += 1
    elif not inbound and flags.S and flags.A:
        epoch.replies += 1
    tracker.observe(t, ip, tcp, inbound, epoch)


def packet_label(reader, timestamp):
    row = next(reader, None)
    if row is None or Decimal(row["timestamp"]) != timestamp:
        raise TimestampOrderError(f"Missing or misaligned packet label at {timestamp}")
    label = row["label"].strip().lower()
    if label not in ("0", "1", "benign", "attack", "syn"):
        raise ValueError(f"Unknown packet label {label!r}")
    return int(label in ("1", "attack", "syn"))


def measure(packets, victim, sizes, labels, reset_at_five):

    tracker = Handshakes(3)
    history = deque(maxlen=int(max(sizes) * 2))
    rows = {size: [] for size in sizes}
    start = None
    last = 0
    ticks = 0
    epoch = Epoch()
    total = attacks = 0
    for packet in packets:
        if start is None:
            start = packet.time
        t = float(packet.time - start)
        if t < last:
            raise TimestampOrderError("Packet timestamps moved backwards")
        last = t
        while t >= (ticks + 1) / 2:
            ticks += 1
            end = ticks / 2
            tracker.expire(end, epoch, inclusive=False)
            history.append((epoch, total, attacks))
            for size in sizes:
                width = int(size * 2)
                if ticks % width:
                    continue
                parts = list(history)[-width:]
                combined = aggregate([part[0] for part in parts])
                row = combined.row(end - size, size, len(tracker.pending))
                if labels is not None:
                    count = sum(part[1] for part in parts)
                    positive = sum(part[2] for part in parts)
                    row.update(packet_count=count, attack_packets=positive,
                               label=int(2 * positive > count))
                rows[size].append(row)
            if reset_at_five and ticks == 10:
                tracker = Handshakes(3)
                history.clear()
            epoch = Epoch()
            total = attacks = 0
        if labels is not None:
            total += 1
            attacks += packet_label(labels, packet.time)
        tracker.expire(t, epoch)
        observe(packet, victim, tracker, epoch, t)
    if labels is not None and next(labels, None) is not None:
        raise ValueError("Extra packet labels after end of capture")
    return rows


def extract(path, victim, sizes, label_dir, reset):
    from contextlib import ExitStack
    from scapy.all import PcapReader

    def read(source):
        with ExitStack() as stack:
            packets = stack.enter_context(PcapReader(str(source)))
            labels = None
            if label_dir:
                stream = stack.enter_context((label_dir / (path.stem + "_labels.csv")).open(
                    encoding="utf-8-sig", newline=""))
                labels = csv.DictReader(stream)
                if not {"timestamp", "label"}.issubset(labels.fieldnames or []):
                    raise ValueError("Packet labels require timestamp,label")
            return measure(packets, victim, sizes, labels, reset)

    try:
        return read(path)
    except TimestampOrderError:
        print(f"Checking timestamp order for {path.name} with reordercap and restarting", flush=True)
    tool = shutil.which("reordercap") or "/Applications/Wireshark.app/Contents/MacOS/reordercap"
    if not Path(tool).is_file():
        raise ValueError("Install Wireshark for reordercap to sort out-of-order captures")
    with TemporaryDirectory() as folder:
        ordered = Path(folder) / "ordered.pcapng"
        subprocess.run([tool, str(path), str(ordered)], check=True)
        return read(ordered)


def prepare(args):
    import pandas as pd

    sizes = args.sizes
    combined = {size: [] for size in sizes}
    order = [0, 1, 4, 3, 2] if args.switch_atk else range(len(CAPTURES))
    attack_split = ({2: "test", 4: "validation"} if args.switch_atk
                    else {2: "validation", 4: "test"})
    for i in order:
        filename, victim, limit, default_label, legacy = CAPTURES[i]
        path = args.pcaps / filename
        if args.reuse_1s and legacy:
            print("Reusing", legacy, flush=True)
            data = {1: pd.read_csv(args.reuse_1s / legacy).to_dict("records")}
        else:
            print("Reading", path, "for", victim, flush=True)
            victims = frozenset(v.strip() for v in victim.split(","))
            data = extract(path, victims, sizes, args.packet_labels, i == 1)
        for size in sizes:
            count = int(limit / size) if limit else len(data[size])
            if count > len(data[size]) or (i == 1 and count * size < 10):
                raise ValueError(f"{filename} has insufficient complete {size:g}s windows")
            rows = data[size][:count]
            if any(row["epoch_start"] != j * size for j, row in enumerate(rows)):
                raise ValueError(f"Unexpected epoch sequence in {filename}")
            if default_label and not any(row["syn_count"] for row in rows):
                raise ValueError(f"No incoming SYNs in {filename}. Check victim IP and cached data.")
            if i == 1 and not any(row["pkt_rate"] for row in rows if row["epoch_start"] >= 5):
                raise ValueError(f"No validation traffic for {victim} in {filename}. Verify this host.")
            for row in rows:
                t = row["epoch_start"]
                if i == 0 or (i == 1 and t < 5):
                    split = "calibration"
                elif i in attack_split:
                    split = attack_split[i]
                elif i == 1:
                    split = "validation"
                else:
                    split = "test"
                if not args.packet_labels:
                    row["label"] = default_label
                row.update(source=filename, source_start=t, split=split,
                           label_method="packet_majority" if args.packet_labels else "capture",
                           epoch_start=len(combined[size]) * size)
                combined[size].append(row)
    for size, rows in combined.items():
        yield size, pd.DataFrame(rows)
