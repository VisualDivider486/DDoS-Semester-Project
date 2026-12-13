"""Shared development-only implementation for feature- and operation-reduced detectors.
Original detector rules, frozen m, and original packet/sketch definitions.
"""
import argparse
import hashlib
import json
import math
import struct
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import baseline_full_v2 as base

ROOT = Path(r"C:\Users\kwsta\Downloads\project")
BENIGN_ROOT = ROOT / "2.benign traffic 10gb"
CAL = BENIGN_ROOT / "features" / "partition_00000_20170703135558"
BEN = BENIGN_ROOT / "features" / "partition_00048_20170703203558"
DEV = ROOT / "1.5_cic2019_split_sel_dev_test" / "development"
DNS = {"sport53_pkts", "sport53_bytes", "port53_share_udp", "distinct_src_port53"}
IP = {"distinct_src", "src_entropy", "dst_entropy", "top_src_share"}
REMOVED = {"D": DNS | (IP - {"top_src_share"}), "E": DNS | IP, "R4": IP}
MODES = ("exact", "sketch")
SIZES = (.5, 1., 5.)
KEYS = ["epoch", "mode", "detector"]
COUNTS = ["TP", "FP", "TN", "FN", "attack_epochs", "benign_epochs",
          "indeterminate_epochs", "scored_epochs"]
METRICS = ["F1", "precision", "recall", "FPR", "FNR"]
CFG = dict(cms_width=2048, cms_depth=4, topk=128, hll_precision=12, seed=42)
LARGE = 512
TIMEOUT = 30.
# Keep the original lazy Space-Saving heap unchanged for numerical parity.

def retained(candidate):
    return [f for f in base.FEATURES if f not in REMOVED[candidate]]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def no_testing(path):
    if any(part.lower() == "testing" for part in path.resolve().parts):
        raise ValueError(f"Testing is reserved: {path}")

def config_check(folder):
    cfg = json.loads((folder / "features_sketch_config.json").read_text(encoding="utf-8-sig"))
    actual = dict(cms_width=cfg["count_min_sketch"]["width"],
                  cms_depth=cfg["count_min_sketch"]["depth"],
                  topk=cfg["space_saving"]["capacity_per_dimension"],
                  hll_precision=cfg["hyperloglog"]["precision"], seed=cfg["hash_seed"])
    if actual != CFG or cfg["count_min_sketch"]["counter_type"] != "uint64":
        raise ValueError(f"Unexpected sketch configuration in {folder}: {actual}")
    if not set(SIZES) <= set(cfg["epoch_lengths_seconds"]):
        raise ValueError(f"Missing epoch sizes in {folder} configuration")

def parse(version):
    ap = argparse.ArgumentParser(description=f"{version}: development-only reduced detector")
    ap.add_argument("--candidate", choices=REMOVED, default="E")
    ap.add_argument("--calibration", type=Path, default=CAL)
    ap.add_argument("--development", type=Path, default=DEV)
    ap.add_argument("--benign-eval", type=Path, default=BEN)
    ap.add_argument("--reference", type=Path, default=Path(__file__).with_name("cumulative_results.csv"))
    ap.add_argument("--output", type=Path)
    if version == "operation_reduced":
        ap.add_argument("--pcaps", type=Path, default=ROOT / "pcaps" / "dns_amplification_pcaps")
        ap.add_argument("--manifest", type=Path)
        ap.add_argument("--benign-pcap-dir", type=Path, default=BENIGN_ROOT / "partitions_reordered")
        ap.add_argument("--calibration-pcap", type=Path)
        ap.add_argument("--benign-pcap", type=Path)
    a = ap.parse_args()
    a.output = a.output or ROOT / "7.reduced_detectors" / a.candidate / version
    if version == "operation_reduced":
        a.manifest = a.manifest or a.development.parent / "split_manifest.json"
    return a

def read_reference(a, keep):
    r = pd.read_csv(a.reference)
    r = r[r.ablation == a.candidate].copy()
    expected = {(s, m, d) for s in SIZES for m in MODES for d in base.DETECTORS}
    if set(r[KEYS].itertuples(index=False, name=None)) != expected or r.duplicated(KEYS).any():
        raise ValueError("Reference must contain all 18 cumulative results for this candidate")
    if not (r.retained_features == ";".join(keep)).all() or not (r.ground_truth == "label_10").all():
        raise ValueError("Reference feature list or ground truth does not match")
    if not r.m.between(1, len(keep)).all() or not (r.m == r.m.astype(int)).all():
        raise ValueError("Invalid frozen m")
    return r.set_index(KEYS)

def read_original(a):
    data = {}
    for folder in (a.calibration, a.development, a.benign_eval):
        config_check(folder)
    for size in SIZES:
        cal = base.read_features(a.calibration, size)
        dev = base.read_development(a.development, size)
        ben = base.read_features(a.benign_eval, size)
        for label in base.LABELS:
            ben[label] = 0
        data[size] = dict(calibration=cal, development=dev, benign=ben)
    return data

def reduced_matrix(d, mode, profile, keep):
    cols = []
    for f in keep:
        if f == "hist_dist":
            cols.append(.5 * np.abs(base.hist_profile(d) - profile).sum(axis=1))
        else:
            cols.append(d[base.SKETCH.get(f, f) if mode == "sketch" else f].to_numpy(float))
    return np.column_stack(cols)

def flags(x, st, detector, m):
    if detector == "percentile":
        return base.percentile_flags(x, st)
    if detector == "ewma":
        return base.ewma_flags(x, st, m, 3., .1)
    if detector == "cusum":
        return base.cusum_flags(x, st, .5, 5.)
    raise ValueError(detector)

def verify_score(row, ref, key):
    for col in ["m"] + COUNTS + METRICS:
        if not np.isclose(row[col], ref[col], rtol=0, atol=1e-10, equal_nan=True):
            raise ValueError(f"{key}: {col} reproduced {row[col]} != reference {ref[col]}")

def evaluate(data, original, ref, keep, version, candidate, output=None):
    """Use frozen m; reset detector state for each evaluation capture.
    Compare operation-reduced predictions to feature-reduced predictions per epoch.
    """
    results, sensitivity, predictions, calibration = [], [], [], []
    indices = [base.FEATURES.index(f) for f in keep]
    for size in SIZES:
        for mode in MODES:
            frames = data[size]
            orig = original[size]
            profile = base.hist_profile(frames["calibration"]).mean(axis=0)
            original_profile = base.hist_profile(orig["calibration"]).mean(axis=0)
            # Original feature-reduced detector: full measurements and original
            # full calibration, then select retained detector dimensions.
            full_st = base.calibrate(base.matrix(orig["calibration"], mode, original_profile))
            original_st = {k: v[indices] for k, v in full_st.items()}
            original_xs = [base.matrix(orig[name], mode, original_profile)[:, indices]
                           for name in ("development", "benign")]
            if version == "feature_reduced":
                st, xs = original_st, original_xs
            else:
                st = base.calibrate(reduced_matrix(frames["calibration"], mode, profile, keep))
                xs = [reduced_matrix(frames[name], mode, profile, keep)
                      for name in ("development", "benign")]
            for i, f in enumerate(keep):
                calibration.append(dict(epoch=size, mode=mode, feature=f,
                                        **{k: float(v[i]) for k, v in st.items()}))
            metadata = pd.concat([orig[name][["epoch_start", "pkts", *base.LABELS]].assign(source=name)
                                  for name in ("development", "benign")], ignore_index=True)
            for detector in base.DETECTORS:
                key = (size, mode, detector)
                expected = ref.loc[key]
                m = int(expected.m)
                f = np.concatenate([flags(x, st, detector, m) for x in xs])
                votes = f.sum(axis=1)
                pred = votes >= m
                ref_pred = np.concatenate([flags(x, original_st, detector, m).sum(axis=1) >= m
                                           for x in original_xs])
                if not np.array_equal(pred, ref_pred):
                    raise ValueError(f"{key}: {np.count_nonzero(pred != ref_pred)} prediction mismatches")
                meta = dict(candidate=candidate, version=version, epoch=size, mode=mode,
                            detector=detector, m=m, n_features=len(keep))
                row = dict(**meta, ground_truth="label_10", **base.score(metadata.label_10, pred))
                verify_score(row, expected, key)
                for col in METRICS:
                    row["baseline_" + col] = expected["baseline_" + col]
                    row["delta_" + col] = row[col] - row["baseline_" + col]
                row["matches_cumulative"] = True
                row["prediction_mismatches"] = 0
                results.append(row)
                for label in base.LABELS[1:]:
                    sensitivity.append(dict(**meta, ground_truth=label,
                                            **base.score(metadata[label], pred)))
                pred_frame = metadata.copy()
                pred_frame["prediction"] = pred.astype(int)
                pred_frame["anomalous_features"] = votes
                for i, feature in enumerate(keep):
                    pred_frame["flag_" + feature] = f[:, i].astype(int)
                if output:
                    pred_frame.to_csv(output / f"predictions_{size:g}s_{mode}_{detector}.csv", index=False)
                predictions.append(pred.copy())
                print(f"{size:g}s {mode:6s} {detector:10s}: m={m:2d} F1={row['F1']:.6f} FPR={row['FPR']:.6f} verified", flush=True)
    if output:
        pd.DataFrame(results).to_csv(output / "results.csv", index=False)
        pd.DataFrame(sensitivity).to_csv(output / "sensitivity.csv", index=False)
        pd.DataFrame(calibration).to_csv(output / "calibration_stats.csv", index=False)
    return results, predictions

# The operation-reduced extractor. For these three fixed candidates, the
# common five counters and histogram are always required. The exact source
# Counter or sketch source frequency pair is retained only for D. R4 retains
# port-53 counters and conditional cardinality; no IP frequency maps.
class ReducedEpoch:
    def __init__(self, candidate, mode, ext):
        self.candidate, self.mode, self.ext = candidate, mode, ext
        self.pkts = self.ip_bytes = self.udp_pkts = self.udp_ip_bytes = self.frag_pkts = 0
        self.hist = [0] * ext.SIZE_BINS
        dims = {"sport": "src_port", "dport": "dst_port"}
        if candidate == "D":
            dims["src"] = "src_ip"
        if mode == "exact":
            self.counts = {d: Counter() for d in dims}
            if candidate == "R4":
                self.src53 = set()
        else:
            self.freq = {d: ext.FrequencySketch(CFG["cms_width"], CFG["cms_depth"],
                                                 CFG["topk"], CFG["seed"], label)
                         for d, label in dims.items()}
            self.hll = {d: ext.HyperLogLog(CFG["hll_precision"], CFG["seed"], dims[d])
                        for d in ("sport", "dport")}
            if candidate == "R4":
                self.hll["src53"] = ext.HyperLogLog(CFG["hll_precision"], CFG["seed"], "src53")
        if candidate == "R4":
            self.sport53_pkts = self.sport53_ip_bytes = 0

    def update(self, ip, ts, first_fragments):
        ext = self.ext
        size = ext.ip_packet_size(ip)
        self.pkts += 1
        self.ip_bytes += size
        self.hist[min(size // ext.BIN_WIDTH, ext.SIZE_BINS - 1)] += 1
        if self.candidate == "D":
            if self.mode == "exact":
                self.counts["src"][bytes(ip.src)] += 1
            else:
                self.freq["src"].update(b"ip:" + bytes(ip.src))
        offset = int(ip.offset)
        if ip.mf or offset > 0:
            self.frag_pkts += 1
        if ip.p != ext.UDP_PROTOCOL:
            return
        self.udp_pkts += 1
        self.udp_ip_bytes += size
        is53 = False
        if offset == 0:
            ports = ext.udp_ports(ip)
            if ports is not None:
                for dim, port in zip(("sport", "dport"), ports):
                    if self.mode == "exact":
                        self.counts[dim][port] += 1
                    else:
                        key = b"port:" + struct.pack("!H", port)
                        self.freq[dim].update(key)
                        self.hll[dim].update(key)
                if self.candidate == "R4":
                    is53 = ports[0] == 53
        elif self.candidate == "R4":
            is53 = ext.fragment_is_port53(ts, ip, first_fragments, TIMEOUT)
        if is53:
            self.sport53_pkts += 1
            self.sport53_ip_bytes += size
            if self.mode == "exact":
                self.src53.add(bytes(ip.src))
            else:
                self.hll["src53"].update(b"ip:" + bytes(ip.src))

    def row(self, start, size):
        n = self.pkts
        r = dict(epoch_start=start, pkts=n, pkt_rate=n/size,
                 udp_byte_rate=self.udp_ip_bytes/size,
                 avg_bytes_per_pkt=self.ip_bytes/n if n else 0.,
                 frag_share=self.frag_pkts/n if n else 0.,
                 large_pkts=sum(self.hist[LARGE//self.ext.BIN_WIDTH:]),
                 udp_share=self.udp_pkts/n if n else 0.)
        r.update(zip(base.HIST, self.hist))
        for dim in ("sport", "dport"):
            feature = dim + "_entropy"
            if self.mode == "exact":
                r[feature] = self.ext.entropy(self.counts[dim])
            else:
                r[base.SKETCH[feature]] = self.ext.estimate_entropy_from_sketch(self.freq[dim], self.hll[dim])
        if self.candidate == "D":
            if self.mode == "exact":
                r["top_src_share"] = max(self.counts["src"].values())/n if n else 0.
            else:
                r["top_src_share_sketch"] = self.freq["src"].top_share(n)
        if self.candidate == "R4":
            r.update(sport53_pkts=self.sport53_pkts, sport53_bytes=self.sport53_ip_bytes,
                     port53_share_udp=self.sport53_pkts/self.udp_pkts if self.udp_pkts else 0.)
            if self.mode == "exact":
                r["distinct_src_port53"] = len(self.src53)
            else:
                r["distinct_src_port53_hll"] = self.hll["src53"].estimate()
        return r

def raw_file(folder, stem, override):
    if override is not None:
        candidates = [override]
    else:
        candidates = [f for f in folder.glob(stem + "*") if f.is_file()
                      and (f.suffix.lower() in (".pcap", ".pcapng", ".cap") or f.name == stem)]
    if len(candidates) != 1 or not candidates[0].is_file():
        raise ValueError(f"Expected exactly one reordered PCAP for {stem} in {folder}; "
                         "use --calibration-pcap or --benign-pcap to specify the exact file.")
    no_testing(candidates[0])
    return candidates[0]

def manifest_files(a, original):
    m = json.loads(a.manifest.read_text(encoding="utf-8-sig"))
    start, end = map(float, m["split_boundaries"])
    if not start < end:
        raise ValueError("Invalid development interval in manifest")
    for size in SIZES:
        d = original[size]["development"]
        if d.epoch_start.iloc[0] != start or d.epoch_start.iloc[-1] + size != end:
            raise ValueError("Manifest development interval differs from saved features")
    paths = []
    lower = start - TIMEOUT if a.candidate == "R4" else start
    for f in m["files"]:
        if float(f["last"]) >= lower and float(f["first"]) < end:
            name = f["file"]
            if Path(name).name != name or "/" in name or "\\" in name:
                raise ValueError("Invalid manifest filename")
            path = a.pcaps / name
            no_testing(path)
            if not path.is_file():
                raise FileNotFoundError(path)
            paths.append(path)
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Missing or duplicate development capture files")
    return paths, start, end

def packet_stream(paths, ext, lower=None, upper=None):
    prev = None
    for path in paths:
        print(f"  Reading {path.name}", flush=True)
        for ts, frame in ext.iter_packets(str(path)):
            if not math.isfinite(ts) or (prev is not None and ts < prev - 1e-9):
                raise ValueError(f"Unordered timestamps: {path}")
            prev = ts
            if upper is not None and ts >= upper:
                return
            if lower is None or ts >= lower:
                yield ts, frame

def fragment_index(paths, ext, lower=None, upper=None):
    # Reuse original association algorithm. For development, never use
    # packets at/after the test boundary, even as fragment context.
    idx = defaultdict(list)
    for ts, frame in packet_stream(paths, ext, lower, upper):
        ip = ext.decode_ipv4_ethernet(frame)
        if ip is not None and ip.p == ext.UDP_PROTOCOL and ip.mf and int(ip.offset) == 0:
            ports = ext.udp_ports(ip)
            if ports is not None:
                idx[ext.fragment_key(ip)].append((ts, int(ports[0] == 53)))
    for events in idx.values():
        events.sort()
    return idx

def extract(paths, reference_frames, candidate, ext, dev_bounds=None):
    """Replay only the original complete epoch grid. Both modes are
    generated together for correctness validation, not overhead benchmarking."""
    lower = min(float(d.epoch_start.iloc[0]) for d in reference_frames.values())
    upper = max(float(d.epoch_start.iloc[-1])+s for s,d in reference_frames.items())
    if dev_bounds and (lower, upper) != dev_bounds:
        raise ValueError("Unexpected development grid")
    first = None
    if candidate == "R4":
        print("  Building original port-53 fragment index (no test context)", flush=True)
        first = fragment_index(paths, ext, lower-TIMEOUT if dev_bounds else None,
                               upper if dev_bounds else None)
    states = {}
    for size, d in reference_frames.items():
        starts = d.epoch_start.to_numpy(float)
        states[size] = dict(starts=starts, i=0, rows=[],
                            epochs={m: ReducedEpoch(candidate, m, ext) for m in MODES})
    def finish(size, state):
        i = state["i"]
        row = {}
        for mode, ep in state["epochs"].items():
            row.update(ep.row(float(state["starts"][i]), size))
        state["rows"].append(row)
        state["i"] += 1
        state["epochs"] = {m: ReducedEpoch(candidate, m, ext) for m in MODES}
    n = 0
    for ts, frame in packet_stream(paths, ext, lower, upper):
        active = []
        for size, state in states.items():
            starts = state["starts"]
            while state["i"] < len(starts) and ts >= starts[state["i"]] + size:
                finish(size, state)
            if state["i"] < len(starts) and ts >= starts[state["i"]]:
                active.append(state)
        if not active:
            continue
        ip = ext.decode_ipv4_ethernet(frame)
        if ip is None:
            continue
        n += 1
        for state in active:
            for ep in state["epochs"].values():
                ep.update(ip, ts, first)
        if n % 1000000 == 0:
            print(f"  {n:,} eligible packets processed", flush=True)
    for size, state in states.items():
        while state["i"] < len(state["starts"]):
            finish(size, state)
    return {s: pd.DataFrame(state["rows"]) for s,state in states.items()}

def compare_features(actual, original, keep, source, size):
    columns = ["epoch_start", "pkts", *base.HIST]
    for f in keep:
        if f != "hist_dist":
            columns.append(f)
            if f in base.SKETCH:
                columns.append(base.SKETCH[f])
    report = []
    for col in columns:
        x, y = actual[col].to_numpy(float), original[col].to_numpy(float)
        if x.shape != y.shape:
            raise ValueError(f"{source} {size:g}s: row count mismatch")
        if col in ["epoch_start", "pkts", *base.HIST, "large_pkts", "sport53_pkts", "sport53_bytes", "distinct_src_port53"]:
            same = x == y
        else:
            same = np.isclose(x, y, rtol=1e-10, atol=1e-10)
        bad = np.flatnonzero(~same)
        report.append(dict(source=source, epoch=size, column=col, epochs=len(x),
                           mismatches=len(bad), max_abs_error=float(np.max(np.abs(x-y))),
                           first_mismatch_epoch=(float(original.epoch_start.iloc[bad[0]]) if len(bad) else None)))
    return report

def replay(a, original, keep):
    import extract_features_dns_sketches as ext
    cal = raw_file(a.benign_pcap_dir, a.calibration.name, a.calibration_pcap)
    ben = raw_file(a.benign_pcap_dir, a.benign_eval.name, a.benign_pcap)
    paths, start, end = manifest_files(a, original)
    if cal.resolve() == ben.resolve() or cal.resolve() in [x.resolve() for x in paths] or ben.resolve() in [x.resolve() for x in paths]:
        raise ValueError("Raw capture inputs must be separate")
    data = {s: {} for s in SIZES}
    report = []
    for source, files, bounds in [("calibration", [cal], None),
                                  ("benign", [ben], None),
                                  ("development", paths, (start,end))]:
        print(f"\nRe-extracting {source} ({a.candidate})", flush=True)
        frames = {s: original[s][source] for s in SIZES}
        actual = extract(files, frames, a.candidate, ext, bounds)
        for size, d in actual.items():
            folder = a.output / "features" / source
            folder.mkdir(parents=True, exist_ok=True)
            d.to_csv(folder / f"features_{size:g}s.csv", index=False)
            report.extend(compare_features(d, frames[size], keep, source, size))
            data[size][source] = d
        table = pd.DataFrame(report)
        table.to_csv(a.output / "feature_equivalence.csv", index=False)
        if table.mismatches.sum():
            raise ValueError("Retained feature mismatch; see feature_equivalence.csv. "
                             "For R4, original fragment association may have used future test context; "
                             "do not extend the replay into testing to force a match.")
    return data

def main(version):
    a = parse(version)
    keep = retained(a.candidate)
    folders = [a.calibration, a.development, a.benign_eval]
    if len(set(f.resolve() for f in folders)) != 3:
        raise ValueError("Calibration, development and benign evaluation must be separate")
    for path in [*folders, a.reference, a.output]:
        no_testing(path)
    if any(a.output.resolve() == f.resolve() or f.resolve() in a.output.resolve().parents for f in folders):
        raise ValueError("Output must be outside input folders")
    if a.output.exists() and (not a.output.is_dir() or any(a.output.iterdir())):
        raise FileExistsError(f"Output is not empty: {a.output}; use --output with a new folder")
    ref = read_reference(a, keep)
    original = read_original(a)
    if version == "operation_reduced":
        # Fail before creating output if the raw paths are not correct.
        no_testing(a.manifest)
        raw_file(a.benign_pcap_dir, a.calibration.name, a.calibration_pcap)
        raw_file(a.benign_pcap_dir, a.benign_eval.name, a.benign_pcap)
        manifest_files(a, original)
        import extract_features_dns_sketches  # check dpkt dependency before replay
    a.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(status="running", version=version, candidate=a.candidate, retained_features=keep,
                    reference=str(a.reference), reference_sha256=sha(a.reference),
                    calibration=str(a.calibration), development=str(a.development), benign=str(a.benign_eval),
                    sizes=SIZES, modes=MODES, sketch_config=CFG, large_threshold=LARGE,
                    fragment_timeout=TIMEOUT, m_policy="frozen from cumulative_results.csv",
                    detector_parameters=dict(alpha=.1,k=3.,kappa=.5,h=5.,percentiles=[1,99]),
                    input_feature_sha256={str(f/f"features_{s:g}s.csv"):sha(f/f"features_{s:g}s.csv")
                                          for f in folders for s in SIZES},
                    label_sha256={str(a.development/f"labels_{s:g}s.csv"):sha(a.development/f"labels_{s:g}s.csv") for s in SIZES},
                    measurement_policy=("Original full extraction already completed; use retained columns only"
                                        if version == "feature_reduced" else
                                        "Replay raw captures; only retained measurement structures; both modes together for validation, not benchmark"),
                    fragment_policy="R4 retains original association but no test context; D/E skip index",
                    testing="not used")
    mp = a.output / "run_config.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    try:
        # Verify reference before expensive raw replay.
        print("Verifying feature-reduced reference with frozen m", flush=True)
        evaluate(original, original, ref, keep, "feature_reduced", a.candidate,
                 a.output if version == "feature_reduced" else None)
        if version == "operation_reduced":
            data = replay(a, original, keep)
            print("\nVerifying operation-reduced detector", flush=True)
            evaluate(data, original, ref, keep, version, a.candidate, a.output)
        manifest["status"] = "complete"
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nAll 18 configurations verified. Output: {a.output}")
