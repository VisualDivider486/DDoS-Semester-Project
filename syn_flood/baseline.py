"""Evaluate three SYN-flood detectors on labeled epoch CSVs (Python 3).

Required columns: epoch_start (seconds), label (0 benign, 1 SYN flood), and
the selected feature columns, measured for traffic arriving at the victim IP.
syn_count counts SYN without ACK; syn_ack_ratio divides it by max(ACK without
SYN, 1). distinct_src counts source IPs, src_entropy is Shannon entropy in
bits, and pkt_rate is all incoming packets divided by the epoch duration.

Example: python3 baseline.py --sizes 1
"""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, pstdev
from typing import NamedTuple

FEATURES = ("syn_count", "syn_ack_ratio", "distinct_src", "src_entropy", "pkt_rate")


EXPANDED = FEATURES + (
    "syn_synack_ratio", "completed_handshake_rate", "unanswered_syn_count",
    "syn_distinct_src", "syn_src_entropy", "syn_distinct_dport",
    "syn_size_median", "syn_iat_median_ms", "syn_iat_sd_ms",
    "incomplete_handshakes", "retransmitted_syn_rate",
)


class Stats(NamedTuple):
    low: float
    high: float
    center: float
    sd: float


def read_epochs(path, features=FEATURES):
    epochs = []
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        missing = set(("epoch_start", "label") + features) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        for row in reader:
            try:
                start = float(row["epoch_start"])
                label = int(row["label"])
                values = tuple(float(row[f]) for f in features)
                if label not in (0, 1) or not all(map(math.isfinite, (start,) + values)):
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError(f"{path}, line {reader.line_num}: expected finite numbers and label 0 or 1")
            epochs.append((start, label, values))
    epochs.sort()
    if not epochs:
        raise ValueError(f"{path}: empty CSV")
    if any(a[0] == b[0] for a, b in zip(epochs, epochs[1:])):
        raise ValueError(f"{path}: duplicate epoch_start")
    return epochs


def percentile(ordered, fraction):
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    return ordered[lower] + (position - lower) * (ordered[math.ceil(position)] - ordered[lower])


def calibrate(samples):
    stats = []
    for column in zip(*samples):
        ordered = sorted(column)
        center = mean(column)
        sd = max(pstdev(column), 0.01 * abs(center) + 1e-6)
        stats.append(Stats(percentile(ordered, 0.01), percentile(ordered, 0.99), center, sd))
    return stats


def percentile_flags(samples, stats):
    for row in samples:
        yield [x < s.low or x > s.high for x, s in zip(row, stats)]


def ewma_flags(samples, stats, votes, alpha=0.1):
    centers = [s.center for s in stats]
    variances = [s.sd ** 2 for s in stats]
    for row in samples:
        flags = []
        for i, x in enumerate(row):
            sd = max(math.sqrt(variances[i]), 0.5 * stats[i].sd)
            flags.append(abs(x - centers[i]) > 3 * sd)
        # Freeze the running reference during an alarm.
        if sum(flags) < votes:
            for i, x in enumerate(row):
                delta = x - centers[i]
                centers[i] += alpha * delta
                variances[i] = (1 - alpha) * (variances[i] + alpha * delta ** 2)
        yield flags


def cusum_flags(samples, stats, drift=0.5, threshold=5.0):
    positive = [0.0] * len(stats)
    negative = [0.0] * len(stats)
    for row in samples:
        flags = []
        for i, x in enumerate(row):
            z = (x - stats[i].center) / stats[i].sd
            positive[i] = min(2 * threshold, max(0, positive[i] + z - drift))
            negative[i] = min(2 * threshold, max(0, negative[i] - z - drift))
            flags.append(max(positive[i], negative[i]) > threshold)
        yield flags


def score(labels, predictions):
    tp = fp = tn = fn = 0
    for truth, prediction in zip(labels, predictions):
        if truth:
            tp += prediction
            fn += 1 - prediction
        else:
            fp += prediction
            tn += 1 - prediction

    def ratio(a, b):
        return a / b if b else 0.0

    return dict(TP=tp, FP=fp, TN=tn, FN=fn, precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), F1=ratio(2 * tp, 2 * tp + fp + fn),
                FPR=ratio(fp, fp + tn), FNR=ratio(fn, fn + tp))


def evaluate(path, size, calib_end, votes, features=FEATURES):
    epochs = read_epochs(path, features)
    cutoff = epochs[0][0] + calib_end
    calibration = [values for t, label, values in epochs if t < cutoff and label == 0]
    test = [epoch for epoch in epochs if epoch[0] >= cutoff]
    if not calibration or not test:
        raise ValueError(f"{path}: need benign calibration rows and test rows after the split")
    stats = calibrate(calibration)
    samples = [values for _, _, values in test]
    labels = [label for _, label, _ in test]
    predictions = [dict(epoch_start=t, label=label) for t, label, _ in test]
    detectors = dict(percentile=percentile_flags(samples, stats),
                     ewma=ewma_flags(samples, stats, votes), cusum=cusum_flags(samples, stats))
    results = []
    for name, flags in detectors.items():
        decisions = []
        for record, feature_flags in zip(predictions, flags):
            count = sum(feature_flags)
            decision = int(count >= votes)
            record[f"flags_{name}"] = count
            record[f"pred_{name}"] = decision
            decisions.append(decision)
        results.append(dict(epoch=size, detector=name, calib_epochs=len(calibration),
                            test_epochs=len(test), test_attack=sum(labels), **score(labels, decisions)))
    return predictions, results


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="expanded/labeled", help="input CSV path prefix")
    parser.add_argument("--sizes", nargs="+", type=float, choices=(0.5, 1, 5), default=[1])
    parser.add_argument("--calib-end", type=float, default=499, help="seconds from first epoch")
    parser.add_argument("--feature-set", choices=("original", "expanded"), default="expanded")
    parser.add_argument("--m", type=int, default=3, help="features required for alarm")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.calib_end) or args.calib_end <= 0:
        parser.error("--calib-end must be positive and finite")
    features = EXPANDED if args.feature_set == "expanded" else FEATURES
    if not 1 <= args.m <= len(features):
        parser.error(f"--m must be between 1 and {len(features)}")
    output_dir = args.output_dir or Path(args.prefix).parent / f"m{args.m}_{len(features)}features"
    summaries = []
    outputs = {}
    try:
        for size in dict.fromkeys(args.sizes):
            suffix = f"_{size:g}s.csv"
            path = Path(args.prefix + suffix)
            if args.prefix == "features_and_label" and not path.exists():
                path = Path("labeled" + suffix)
            predictions, results = evaluate(path, size, args.calib_end, args.m, features)
            outputs["predictions" + suffix] = predictions
            summaries.extend(results)
        output_dir.mkdir(parents=True, exist_ok=True)
        outputs["results.csv"] = summaries
        for filename, rows in outputs.items():
            write_csv(output_dir / filename, rows)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print("Epoch(s)  Detector     Precision  Recall     F1    FPR    FNR")
    for r in summaries:
        print(f"{r['epoch']:8g}  {r['detector']:10}  {r['precision']:9.3f}  {r['recall']:6.3f}"
              f"  {r['F1']:5.3f}  {r['FPR']:5.3f}  {r['FNR']:5.3f}")


if __name__ == "__main__":
    main()
