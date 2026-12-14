#!/usr/bin/env python3
"""Extract DNS-amplification features and sketch estimates per epoch.

Usage (single capture):
    python extract_features_dns_sketches.py trace.pcap output_prefix 0.5 1 5

Usage (batch directory):
    python extract_features_dns_sketches.py partitions features 0.5 1 5

In batch mode, each PCAP/PCAPNG directly inside `partitions/` is processed
independently into `features/<pcap_stem>/features_<epoch>s.csv` and
`features/<pcap_stem>/sketch_config.json`.

Recommended: run the same command/configuration on CIC-IDS2017 and CIC-DDoS2019,
using different output prefixes. The default mode is `both`: exact reference
features and sketch estimates are written side by side.

Modes:
    both   Exact reference + sketch estimates (default; useful for validating
           sketch error and doing the initial KS comparisons).
    exact  Exact reference features only.
    sketch Sketch estimates for cardinality/frequency-derived features. Basic
           packet/byte counters, ratios and packet-size histograms remain exact.

Sketches:
    - Count-Min Sketch (CMS) + Space-Saving candidates for source/destination
      IP and UDP source/destination port frequency estimates.
    - HyperLogLog (HLL) for distinct source IPs and distinct port-53 sources.
      Additional internal HLLs estimate support size for the entropy estimator.
    - Sketch entropy is an explicitly approximate candidate-based estimator:
      CMS frequencies are queried for Space-Saving candidates; residual mass is
      spread uniformly over the HLL-estimated unseen keys. This assumption can
      affect entropy accuracy, so compare it with exact entropy in `both` mode.

Measurement definitions:
    - Byte volume and packet size use IPv4 total length (IP header + payload).
    - UDP byte rate includes every IPv4 fragment whose IP protocol is UDP.
    - Source-port-53 packet/byte counts include non-initial fragments when a
      matching first fragment with a visible UDP source port 53 is present.
    - UDP port entropy is based on packets where the UDP header is visible
      (unfragmented packets and first fragments).
    - Default large-packet threshold is >=512 IP bytes, matching the 128-byte
      histogram bin boundary so the count can be derived from the histogram.
    - Epochs are aligned to absolute PCAP timestamps (floor(timestamp / epoch)).
      Partial first/last epochs are omitted conservatively.
    - IPv4 over Ethernet is supported, including VLAN tags. Classic PCAP and
      PCAPNG are supported when dpkt supports the capture's link type. IPv6 and
      non-Ethernet link types are ignored/unsupported.

Dependencies:
    python -m pip install dpkt
"""

import argparse
import csv
import hashlib
import heapq
import json
import math
import os
import struct
from array import array
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack

try:
    import dpkt
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: dpkt. Install it with: python -m pip install dpkt"
    ) from exc


SIZE_BINS = 12
BIN_WIDTH = 128
DEFAULT_LARGE_THRESHOLD = 512
DEFAULT_FRAGMENT_TIMEOUT = 30.0
UDP_PROTOCOL = 17
ETHERTYPE_IPV4 = 0x0800
VLAN_ETHERTYPES = {0x8100, 0x88A8, 0x9100}
PCAPNG_MAGIC = b"\x0a\x0d\x0d\x0a"

BASE_COLS = [
    "epoch_start", "pkts", "pkt_rate", "udp_byte_rate",
    "avg_bytes_per_pkt", "frag_pkts", "frag_share", "large_pkts",
    "udp_share", "sport53_pkts", "sport53_bytes", "port53_share_udp",
]
EXACT_COLS = [
    "distinct_src", "src_entropy", "dst_entropy", "sport_entropy",
    "dport_entropy", "top_src_share", "distinct_src_port53",
]
SKETCH_COLS = [
    "distinct_src_hll", "src_entropy_sketch", "dst_entropy_sketch",
    "sport_entropy_sketch", "dport_entropy_sketch",
    "top_src_share_sketch", "distinct_src_port53_hll",
]
HIST_COLS = [f"hist{i}" for i in range(SIZE_BINS)]


def entropy(counts):
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    return -sum((count / total) * math.log2(count / total)
                for count in counts.values() if count > 0)


def stable_hash128(key, seed, person):
    seed_bytes = int(seed).to_bytes(16, byteorder="little", signed=False)
    digest = hashlib.blake2b(
        key, digest_size=16, key=seed_bytes, person=person[:16]
    ).digest()
    return int.from_bytes(digest[:8], "little"), int.from_bytes(digest[8:], "little")


class CountMinSketch:
    """Count-Min Sketch with deterministic double hashing and uint64 counters."""

    def __init__(self, width, depth, seed, label):
        self.width = width
        self.depth = depth
        self.seed = seed
        self.label = label.encode("ascii")[:16]
        self.rows = [array("Q", [0]) * width for _ in range(depth)]
        self.total = 0

    def _indices(self, key):
        h1, h2 = stable_hash128(key, self.seed, b"cms_" + self.label)
        h2 |= 1
        for row in range(self.depth):
            yield (h1 + row * h2) % self.width

    def update(self, key):
        for row, index in zip(self.rows, self._indices(key)):
            row[index] += 1
        self.total += 1

    def estimate(self, key):
        return min(row[index] for row, index in zip(self.rows, self._indices(key)))


class HyperLogLog:
    """Small HyperLogLog cardinality estimator."""

    def __init__(self, precision, seed, label):
        self.precision = precision
        self.m = 1 << precision
        self.seed = seed
        self.label = label.encode("ascii")[:16]
        self.registers = bytearray(self.m)

    def update(self, key):
        seed_bytes = int(self.seed).to_bytes(16, byteorder="little", signed=False)
        digest = hashlib.blake2b(
            key, digest_size=8, key=seed_bytes, person=b"hll_" + self.label
        ).digest()
        value = int.from_bytes(digest, "big")
        index = value >> (64 - self.precision)
        remaining_bits = 64 - self.precision
        remainder = value & ((1 << remaining_bits) - 1)
        rank = remaining_bits + 1 if remainder == 0 else remaining_bits - remainder.bit_length() + 1
        if rank > self.registers[index]:
            self.registers[index] = rank

    def estimate(self):
        m = self.m
        if m == 16:
            alpha = 0.673
        elif m == 32:
            alpha = 0.697
        elif m == 64:
            alpha = 0.709
        else:
            alpha = 0.7213 / (1.0 + 1.079 / m)

        inverse_sum = sum(2.0 ** (-register) for register in self.registers)
        raw = alpha * m * m / inverse_sum
        zero_registers = self.registers.count(0)
        if raw <= 2.5 * m and zero_registers:
            return m * math.log(m / zero_registers)

        # Large-range correction for a 64-bit hash space.
        hash_space = float(2 ** 64)
        if raw > hash_space / 30.0 and raw < hash_space:
            return -hash_space * math.log1p(-raw / hash_space)
        return raw


class SpaceSaving:
    """Space-Saving frequent-item candidate table with a lazy min-heap."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.counts = {}
        self.errors = {}
        self.versions = {}
        self.heap = []
        self.sequence = 0

    def _push(self, key, count):
        self.sequence += 1
        self.versions[key] = self.sequence
        heapq.heappush(self.heap, (count, self.sequence, key))

    def _pop_valid_min(self):
        while self.heap:
            count, version, key = heapq.heappop(self.heap)
            if (self.versions.get(key) == version
                    and self.counts.get(key) == count):
                return count, key
        raise RuntimeError("Space-Saving heap unexpectedly became empty")

    def update(self, key):
        if key in self.counts:
            new_count = self.counts[key] + 1
            self.counts[key] = new_count
            self._push(key, new_count)
            return

        if len(self.counts) < self.capacity:
            self.counts[key] = 1
            self.errors[key] = 0
            self._push(key, 1)
            return

        minimum, old_key = self._pop_valid_min()
        del self.counts[old_key]
        del self.errors[old_key]
        del self.versions[old_key]
        new_count = minimum + 1
        self.counts[key] = new_count
        self.errors[key] = minimum
        self._push(key, new_count)


class FrequencySketch:
    def __init__(self, width, depth, topk, seed, label):
        self.cms = CountMinSketch(width, depth, seed, label)
        self.candidates = SpaceSaving(topk)

    def update(self, key):
        self.cms.update(key)
        self.candidates.update(key)

    def candidate_estimates(self):
        estimates = []
        for key, ss_count in self.candidates.counts.items():
            # Both structures overestimate or upper-bound candidate frequency;
            # taking the smaller estimate is a practical conservative choice.
            estimate = min(self.cms.estimate(key), ss_count)
            estimates.append((key, float(estimate)))
        estimates.sort(key=lambda item: item[1], reverse=True)
        return estimates

    def top_share(self, total_packets):
        if total_packets <= 0 or not self.candidates.counts:
            return 0.0
        top_estimate = max(value for _, value in self.candidate_estimates())
        return min(1.0, top_estimate / total_packets)


def estimate_entropy_from_sketch(freq_sketch, cardinality_sketch):
    """Candidate-based Shannon entropy estimate with a uniform residual tail."""
    total = freq_sketch.cms.total
    if total <= 0:
        return 0.0

    distinct_estimate = cardinality_sketch.estimate()
    distinct = max(1, int(round(distinct_estimate)))
    candidates = freq_sketch.candidate_estimates()
    if not candidates:
        return 0.0

    selected = candidates[:min(len(candidates), distinct)]
    values = [max(0.0, value) for _, value in selected]
    mass = sum(values)

    # CMS/Space-Saving estimates can overcount because of collisions/errors.
    # Normalize candidate mass if it exceeds the known packet total.
    if mass > total:
        scale = total / mass
        values = [value * scale for value in values]
        mass = float(total)

    result = 0.0
    for value in values:
        if value > 0:
            probability = value / total
            result -= probability * math.log2(probability)

    residual_mass = max(0.0, total - mass)
    unseen_distinct = max(0, distinct - len(values))
    if residual_mass > 0 and unseen_distinct > 0:
        probability = residual_mass / (unseen_distinct * total)
        if probability > 0:
            result -= unseen_distinct * probability * math.log2(probability)
    elif residual_mass > 0 and values:
        # If HLL says all distinct keys are already represented, distribute the
        # residual over the represented keys rather than inventing another key.
        normalized = [value / mass for value in values] if mass else []
        result = -sum(p * math.log2(p) for p in normalized if p > 0)

    return max(0.0, result)


class Epoch:
    def __init__(self, mode, sketch_config):
        self.mode = mode
        self.use_exact = mode in ("both", "exact")
        self.use_sketch = mode in ("both", "sketch")

        self.pkts = 0
        self.ip_bytes = 0
        self.udp_pkts = 0
        self.udp_ip_bytes = 0
        self.frag_pkts = 0
        self.large_pkts_direct = 0
        self.sport53_pkts = 0
        self.sport53_ip_bytes = 0
        self.hist = [0] * SIZE_BINS

        if self.use_exact:
            self.src = Counter()
            self.dst = Counter()
            self.sport = Counter()
            self.dport = Counter()
            self.src_port53 = set()

        if self.use_sketch:
            width = sketch_config["cms_width"]
            depth = sketch_config["cms_depth"]
            topk = sketch_config["topk"]
            precision = sketch_config["hll_precision"]
            seed = sketch_config["seed"]
            self.freq = {
                "src": FrequencySketch(width, depth, topk, seed, "src_ip"),
                "dst": FrequencySketch(width, depth, topk, seed, "dst_ip"),
                "sport": FrequencySketch(width, depth, topk, seed, "src_port"),
                "dport": FrequencySketch(width, depth, topk, seed, "dst_port"),
            }
            self.hll = {
                "src": HyperLogLog(precision, seed, "src_ip"),
                "dst": HyperLogLog(precision, seed, "dst_ip"),
                "sport": HyperLogLog(precision, seed, "src_port"),
                "dport": HyperLogLog(precision, seed, "dst_port"),
                "src53": HyperLogLog(precision, seed, "src53"),
            }


def make_row(epoch_start, epoch, epoch_len, mode, large_threshold):
    n = epoch.pkts
    udp_n = epoch.udp_pkts

    # With the default >=512 threshold, large-packet count is derived directly
    # from the matching histogram bins. For non-aligned thresholds, use the
    # separately maintained exact conditional counter.
    if large_threshold % BIN_WIDTH == 0 and large_threshold < SIZE_BINS * BIN_WIDTH:
        large_count = sum(epoch.hist[large_threshold // BIN_WIDTH:])
    else:
        large_count = epoch.large_pkts_direct

    row = [
        round(epoch_start, 6),
        n,
        n / epoch_len,
        epoch.udp_ip_bytes / epoch_len,
        epoch.ip_bytes / n if n else 0.0,
        epoch.frag_pkts,
        epoch.frag_pkts / n if n else 0.0,
        large_count,
        udp_n / n if n else 0.0,
        epoch.sport53_pkts,
        epoch.sport53_ip_bytes,
        epoch.sport53_pkts / udp_n if udp_n else 0.0,
    ]

    if epoch.use_exact:
        row.extend([
            len(epoch.src),
            entropy(epoch.src),
            entropy(epoch.dst),
            entropy(epoch.sport),
            entropy(epoch.dport),
            max(epoch.src.values()) / n if n else 0.0,
            len(epoch.src_port53),
        ])

    row.extend(epoch.hist)

    if epoch.use_sketch:
        row.extend([
            epoch.hll["src"].estimate(),
            estimate_entropy_from_sketch(epoch.freq["src"], epoch.hll["src"]),
            estimate_entropy_from_sketch(epoch.freq["dst"], epoch.hll["dst"]),
            estimate_entropy_from_sketch(epoch.freq["sport"], epoch.hll["sport"]),
            estimate_entropy_from_sketch(epoch.freq["dport"], epoch.hll["dport"]),
            epoch.freq["src"].top_share(n),
            epoch.hll["src53"].estimate(),
        ])

    return row


def open_capture_reader(path):
    file_obj = open(path, "rb")
    magic = file_obj.read(4)
    file_obj.seek(0)

    try:
        from dpkt import pcap

        if magic == PCAPNG_MAGIC:
            try:
                from dpkt import pcapng
            except ImportError as exc:
                raise RuntimeError(
                    "This appears to be PCAPNG, but your dpkt installation lacks "
                    "PCAPNG support. Upgrade dpkt: python -m pip install --upgrade dpkt"
                ) from exc
            reader = pcapng.Reader(file_obj)
        else:
            reader = pcap.Reader(file_obj)

        datalink_method = getattr(reader, "datalink", None)
        if callable(datalink_method):
            datalink = datalink_method()
            ethernet_datalink = getattr(pcap, "DLT_EN10MB", 1)
            if datalink != ethernet_datalink:
                raise RuntimeError(
                    f"Unsupported link type {datalink}; expected Ethernet (DLT_EN10MB)."
                )
        return file_obj, reader
    except Exception:
        file_obj.close()
        raise


def iter_packets(path):
    file_obj, reader = open_capture_reader(path)
    try:
        for timestamp, packet_bytes in reader:
            yield float(timestamp), packet_bytes
    finally:
        file_obj.close()


def decode_ipv4_ethernet(frame):
    if len(frame) < 14:
        return None

    ethertype = struct.unpack("!H", frame[12:14])[0]
    offset = 14
    while ethertype in VLAN_ETHERTYPES:
        if len(frame) < offset + 4:
            return None
        ethertype = struct.unpack("!H", frame[offset + 2:offset + 4])[0]
        offset += 4

    if ethertype != ETHERTYPE_IPV4 or len(frame) <= offset:
        return None

    try:
        ip_packet = dpkt.ip.IP(frame[offset:])
    except (dpkt.dpkt.UnpackError, ValueError, IndexError, TypeError):
        return None

    header_length = int(ip_packet.hl) * 4
    ip_length = int(ip_packet.len)
    if header_length < 20 or ip_length < header_length:
        return None
    return ip_packet


def ip_packet_size(ip_packet):
    return int(ip_packet.len)


def udp_ports(ip_packet):
    try:
        payload = bytes(ip_packet.data)
    except (TypeError, ValueError):
        return None
    if len(payload) < 4:
        return None
    return struct.unpack("!HH", payload[:4])


def fragment_key(ip_packet):
    return (bytes(ip_packet.src), bytes(ip_packet.dst),
            int(ip_packet.p), int(ip_packet.id))


def scan_capture_metadata(path):
    first_timestamp = None
    last_timestamp = None
    previous_timestamp = None
    first_fragments = defaultdict(list)

    for timestamp, frame in iter_packets(path):
        if first_timestamp is None or timestamp < first_timestamp:
            first_timestamp = timestamp
        if last_timestamp is None or timestamp > last_timestamp:
            last_timestamp = timestamp

        if previous_timestamp is not None and timestamp < previous_timestamp - 1e-9:
            raise RuntimeError(
                "Capture timestamps are not ordered. Reorder the capture first "
                "(e.g. with Wireshark reordercap)."
            )
        previous_timestamp = timestamp

        ip_packet = decode_ipv4_ethernet(frame)
        if ip_packet is None:
            continue

        if (ip_packet.p == UDP_PROTOCOL and ip_packet.mf
                and int(ip_packet.offset) == 0):
            ports = udp_ports(ip_packet)
            if ports is not None:
                source_port, _ = ports
                first_fragments[fragment_key(ip_packet)].append(
                    (timestamp, 1 if source_port == 53 else 0)
                )

    if first_timestamp is None:
        raise RuntimeError("The capture contains no packets.")

    for events in first_fragments.values():
        events.sort()

    return first_timestamp, last_timestamp, first_fragments


def fragment_is_port53(timestamp, ip_packet, first_fragments, timeout):
    events = first_fragments.get(fragment_key(ip_packet))
    if not events:
        return False

    position = bisect_right(events, (timestamp, 2))
    candidates = []
    if position > 0:
        candidates.append(events[position - 1])
    if position < len(events):
        candidates.append(events[position])
    if not candidates:
        return False

    nearest = min(candidates, key=lambda event: abs(event[0] - timestamp))
    return abs(nearest[0] - timestamp) <= timeout and nearest[1] == 1


def is_complete_epoch(epoch_index, epoch_len, first_timestamp, last_timestamp):
    start = epoch_index * epoch_len
    end = (epoch_index + 1) * epoch_len
    epsilon = 1e-6
    return (start >= first_timestamp - epsilon
            and end <= last_timestamp + epsilon)


def update_epoch(epoch, ip_packet, timestamp, large_threshold,
                 first_fragments, fragment_timeout):
    size = ip_packet_size(ip_packet)
    source_ip = bytes(ip_packet.src)
    destination_ip = bytes(ip_packet.dst)

    epoch.pkts += 1
    epoch.ip_bytes += size
    epoch.hist[min(size // BIN_WIDTH, SIZE_BINS - 1)] += 1
    if size >= large_threshold:
        epoch.large_pkts_direct += 1

    if epoch.use_exact:
        epoch.src[source_ip] += 1
        epoch.dst[destination_ip] += 1

    if epoch.use_sketch:
        src_key = b"ip:" + source_ip
        dst_key = b"ip:" + destination_ip
        epoch.freq["src"].update(src_key)
        epoch.freq["dst"].update(dst_key)
        epoch.hll["src"].update(src_key)
        epoch.hll["dst"].update(dst_key)

    fragmented = bool(ip_packet.mf) or int(ip_packet.offset) > 0
    if fragmented:
        epoch.frag_pkts += 1

    if ip_packet.p != UDP_PROTOCOL:
        return

    epoch.udp_pkts += 1
    epoch.udp_ip_bytes += size

    source_port_53 = False
    if int(ip_packet.offset) == 0:
        ports = udp_ports(ip_packet)
        if ports is not None:
            source_port, destination_port = ports
            if epoch.use_exact:
                epoch.sport[source_port] += 1
                epoch.dport[destination_port] += 1
            if epoch.use_sketch:
                sport_key = b"port:" + struct.pack("!H", source_port)
                dport_key = b"port:" + struct.pack("!H", destination_port)
                epoch.freq["sport"].update(sport_key)
                epoch.freq["dport"].update(dport_key)
                epoch.hll["sport"].update(sport_key)
                epoch.hll["dport"].update(dport_key)
            source_port_53 = (source_port == 53)
    else:
        source_port_53 = fragment_is_port53(
            timestamp, ip_packet, first_fragments, fragment_timeout
        )

    if source_port_53:
        epoch.sport53_pkts += 1
        epoch.sport53_ip_bytes += size
        if epoch.use_exact:
            epoch.src_port53.add(source_ip)
        if epoch.use_sketch:
            epoch.hll["src53"].update(b"ip:" + source_ip)


def output_columns(mode):
    columns = list(BASE_COLS)
    if mode in ("both", "exact"):
        columns.extend(EXACT_COLS)
    columns.extend(HIST_COLS)
    if mode in ("both", "sketch"):
        columns.extend(SKETCH_COLS)
    return columns


def write_sketch_metadata(prefix, args):
    if args.mode == "exact":
        return None

    m = 1 << args.hll_precision
    cms_bytes = 4 * args.cms_width * args.cms_depth * 8
    hll_bytes = 5 * m
    metadata = {
        "mode": args.mode,
        "epoch_lengths_seconds": args.epochs,
        "hash_seed": args.seed,
        "count_min_sketch": {
            "width": args.cms_width,
            "depth": args.cms_depth,
            "counter_type": "uint64",
            "dimensions": ["source_ip", "destination_ip", "udp_source_port", "udp_destination_port"],
        },
        "space_saving": {"capacity_per_dimension": args.topk},
        "hyperloglog": {
            "precision": args.hll_precision,
            "registers_per_instance": m,
            "instances": ["source_ip", "destination_ip", "udp_source_port", "udp_destination_port", "port53_source_ip"],
            "approx_relative_standard_error": 1.04 / math.sqrt(m),
        },
        "entropy_estimator": (
            "Candidate-based approximation: CMS estimates are queried for Space-Saving "
            "candidates; residual packet mass is spread uniformly across HLL-estimated "
            "unseen keys. Validate against exact entropy in both mode."
        ),
        "fixed_array_memory_estimate_bytes": {
            "count_min_arrays": cms_bytes,
            "hyperloglog_registers": hll_bytes,
            "total_excluding_space_saving_python_object_overhead": cms_bytes + hll_bytes,
        },
        "important": "Use identical width, depth, top-k, HLL precision and seed for all captures being compared.",
    }
    path = f"{prefix}_sketch_config.json"
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    return path


def run_extraction(path, prefix, args):
    first_timestamp, last_timestamp, first_fragments = scan_capture_metadata(path)
    print(f"Capture timestamps: {first_timestamp:.6f} to {last_timestamp:.6f}")
    print(f"Mode: {args.mode}")
    if args.mode != "exact":
        m = 1 << args.hll_precision
        fixed_bytes = 4 * args.cms_width * args.cms_depth * 8 + 5 * m
        print(
            f"Sketch configuration: CMS {args.cms_width}x{args.cms_depth}; "
            f"Space-Saving top-k={args.topk}; HLL m={m}; seed={args.seed}"
        )
        print(f"Fixed sketch arrays: approximately {fixed_bytes:,} bytes per active epoch")

    metadata_path = write_sketch_metadata(prefix, args)
    if metadata_path:
        print(f"Sketch configuration saved to: {metadata_path}")

    with ExitStack() as stack:
        states = []
        for epoch_len in args.epochs:
            output_path = f"{prefix}_{epoch_len:g}s.csv"
            parent = os.path.dirname(os.path.abspath(output_path))
            os.makedirs(parent, exist_ok=True)
            output_file = stack.enter_context(open(output_path, "w", newline="", encoding="utf-8"))
            writer = csv.writer(output_file)
            writer.writerow(output_columns(args.mode))
            states.append({
                "length": epoch_len,
                "writer": writer,
                "current_index": None,
                "epoch": Epoch(args.mode, vars(args)),
                "written": 0,
                "skipped_partial": 0,
                "output": output_path,
            })

        previous_timestamp = None
        for timestamp, frame in iter_packets(path):
            if (previous_timestamp is not None
                    and timestamp < previous_timestamp - 1e-9):
                raise RuntimeError("Capture timestamps are not ordered; reorder the capture first.")
            previous_timestamp = timestamp

            for state in states:
                epoch_len = state["length"]
                epoch_index = math.floor(timestamp / epoch_len)
                if state["current_index"] is None:
                    state["current_index"] = epoch_index
                elif epoch_index < state["current_index"]:
                    raise RuntimeError("Packet timestamps moved backwards within the capture.")

                while epoch_index > state["current_index"]:
                    current = state["current_index"]
                    if is_complete_epoch(current, epoch_len, first_timestamp, last_timestamp):
                        state["writer"].writerow(
                            make_row(current * epoch_len, state["epoch"], epoch_len,
                                     args.mode, args.large_threshold)
                        )
                        state["written"] += 1
                    else:
                        state["skipped_partial"] += 1
                    state["current_index"] += 1
                    state["epoch"] = Epoch(args.mode, vars(args))

            ip_packet = decode_ipv4_ethernet(frame)
            if ip_packet is None:
                continue

            for state in states:
                update_epoch(
                    state["epoch"], ip_packet, timestamp, args.large_threshold,
                    first_fragments, args.fragment_timeout
                )

        for state in states:
            current = state["current_index"]
            if current is None:
                continue
            if is_complete_epoch(current, state["length"], first_timestamp, last_timestamp):
                state["writer"].writerow(
                    make_row(current * state["length"], state["epoch"], state["length"],
                             args.mode, args.large_threshold)
                )
                state["written"] += 1
            else:
                state["skipped_partial"] += 1

    for state in states:
        print(
            f"{state['output']}: {state['written']} complete epochs written; "
            f"{state['skipped_partial']} partial boundary epochs omitted"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract DNS-amplification epoch features and sketch estimates. "
                    "The input may be one capture or a directory of captures."
    )
    parser.add_argument("pcap", help="Input PCAP/PCAPNG file or directory containing captures")
    parser.add_argument("out_prefix", help="Output prefix for one file, or output root directory for batch mode")
    parser.add_argument("epochs", nargs="+", type=float,
                        help="Epoch lengths in seconds, e.g. 0.5 1 5")
    parser.add_argument("--mode", choices=("both", "exact", "sketch"), default="both",
                        help="both=exact+sketch (default), exact-only, or sketch-only")
    parser.add_argument("--cms-width", type=int, default=2048)
    parser.add_argument("--cms-depth", type=int, default=4)
    parser.add_argument("--topk", type=int, default=128,
                        help="Space-Saving candidate capacity per key dimension")
    parser.add_argument("--hll-precision", type=int, default=12,
                        help="HLL precision p; registers=2^p (default 12)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Deterministic hash seed; keep identical across captures")
    parser.add_argument("--large-threshold", type=int, default=DEFAULT_LARGE_THRESHOLD,
                        help="Large packet threshold in IP bytes; count is >= threshold")
    parser.add_argument("--fragment-timeout", type=float, default=DEFAULT_FRAGMENT_TIMEOUT,
                        help="Max time difference for associating non-initial fragments")
    args = parser.parse_args()

    if any(epoch_len <= 0 for epoch_len in args.epochs):
        parser.error("All epoch lengths must be greater than zero.")
    if len(set(args.epochs)) != len(args.epochs):
        parser.error("Epoch lengths must be unique.")
    if args.cms_width < 16 or args.cms_depth < 2:
        parser.error("CMS width must be >=16 and depth must be >=2.")
    if args.topk < 1:
        parser.error("--topk must be at least 1.")
    if not 4 <= args.hll_precision <= 16:
        parser.error("--hll-precision must be between 4 and 16.")
    if args.seed < 0:
        parser.error("--seed must be non-negative.")
    if args.large_threshold < 0:
        parser.error("--large-threshold cannot be negative.")
    if args.fragment_timeout <= 0:
        parser.error("--fragment-timeout must be greater than zero.")
    return args


def main():
    args = parse_args()
    input_path = os.path.abspath(args.pcap)

    if os.path.isdir(input_path):
        # Process only files directly inside the supplied partitions directory.
        # Each partition gets isolated sketch state and its own configuration.
        extensions = (".pcap", ".pcapng", ".cap")
        captures = sorted(
            os.path.join(input_path, name)
            for name in os.listdir(input_path)
            if os.path.isfile(os.path.join(input_path, name))
            and name.lower().endswith(extensions)
        )
        if not captures:
            raise SystemExit(
                f"No .pcap, .pcapng, or .cap files found directly inside: {input_path}"
            )

        output_root = os.path.abspath(args.out_prefix)
        os.makedirs(output_root, exist_ok=True)
        print(f"Found {len(captures)} capture(s) in {input_path}")
        failures = []
        for capture in captures:
            stem = os.path.splitext(os.path.basename(capture))[0]
            partition_dir = os.path.join(output_root, stem)
            os.makedirs(partition_dir, exist_ok=True)
            output_prefix = os.path.join(partition_dir, "features")
            print(f"\n=== Processing {os.path.basename(capture)} ===")
            try:
                run_extraction(capture, output_prefix, args)
            except Exception as exc:
                failures.append((capture, str(exc)))
                print(f"ERROR processing {capture}: {exc}")

        if failures:
            print("\nBatch finished with errors:")
            for capture, error in failures:
                print(f" - {capture}: {error}")
            raise SystemExit(1)
        print(f"\nBatch complete. Results saved under: {output_root}")
    else:
        run_extraction(input_path, args.out_prefix, args)


if __name__ == "__main__":
    main()
