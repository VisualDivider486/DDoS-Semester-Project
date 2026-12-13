"""Full 17-feature DNS-amplification statistical baseline (development only).

Default: calibrate on the KS-selected CIC2017 partition; evaluate on the
CIC2019 development epochs only. Extra benign evaluation is optional.
Tune m=1..17 using label_10 F1, then lower FPR, then smaller m.
Evaluate label_25 and label_50 at the selected m (no retuning).
The original two-sided percentile, adaptive EWMA and capped CUSUM rules
are retained. Exact/sketch versions are calibrated independently.

Dependencies: numpy, pandas. Run: python baseline_full.py --help
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\kwsta\Downloads\project")
BENIGN_ROOT = ROOT / "2.benign traffic 10gb/features"
CALIBRATION = BENIGN_ROOT / "partition_00000_20170703135558"
DEVELOPMENT = ROOT / "1.5_cic2019_split_sel_dev_test/development"
OUTPUT = ROOT / "baseline_full"
HIST = [f"hist{i}" for i in range(12)]
FEATURES = [
    "udp_byte_rate", "sport53_pkts", "avg_bytes_per_pkt", "hist_dist",
    "distinct_src", "dst_entropy", "pkt_rate", "frag_share",
    "sport53_bytes", "large_pkts", "udp_share", "port53_share_udp",
    "src_entropy", "sport_entropy", "dport_entropy", "top_src_share",
    "distinct_src_port53",
]
SKETCH = {
    "distinct_src": "distinct_src_hll",
    "dst_entropy": "dst_entropy_sketch",
    "src_entropy": "src_entropy_sketch",
    "sport_entropy": "sport_entropy_sketch",
    "dport_entropy": "dport_entropy_sketch",
    "top_src_share": "top_src_share_sketch",
    "distinct_src_port53": "distinct_src_port53_hll",
}
LABELS = ["label_10", "label_25", "label_50"]
DETECTORS = ["percentile", "ewma", "cusum"]


def read_features(folder, size):
    path = folder / f"features_{size:g}s.csv"
    d = pd.read_csv(path)
    required = {"epoch_start", "pkts", *HIST, *SKETCH.values(),
                *(f for f in FEATURES if f != "hist_dist")}
    missing = required - set(d.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    d = d.sort_values("epoch_start").reset_index(drop=True)
    if d.empty or not np.isfinite(d[list(required)].to_numpy(float)).all():
        raise ValueError(f"{path}: empty or non-finite required data")
    t = d.epoch_start.to_numpy(float)
    if len(t) > 1 and not np.allclose(np.diff(t), size, rtol=0, atol=1e-6):
        raise ValueError(f"{path}: duplicate or non-contiguous epochs")
    if not np.allclose(t / size, np.round(t / size), rtol=0, atol=1e-6):
        raise ValueError(f"{path}: epochs not aligned to the requested duration")
    if (d.pkts < 0).any() or (d[HIST] < 0).any().any():
        raise ValueError(f"{path}: negative packet/histogram counts")
    if not np.array_equal(d[HIST].sum(axis=1).to_numpy(), d.pkts.to_numpy()):
        raise ValueError(f"{path}: histogram counts do not sum to pkts")
    return d


def read_development(folder, size):
    d = read_features(folder, size)
    path = folder / f"labels_{size:g}s.csv"
    lab = pd.read_csv(path)
    required = ["epoch_start", "pkts", *LABELS]
    if not set(required).issubset(lab.columns):
        raise ValueError(f"{path}: expected columns {required}")
    if lab.epoch_start.duplicated().any():
        raise ValueError(f"{path}: duplicate epoch_start")
    if len(lab) != len(d):
        raise ValueError(f"{path}: feature and label row counts differ")
    d = d.merge(lab[required].rename(columns={"pkts": "label_pkts"}),
                on="epoch_start", how="left", validate="one_to_one")
    if d[["label_pkts", *LABELS]].isna().any().any():
        raise ValueError(f"{path}: missing matching epoch or label")
    if not np.array_equal(d.pkts.to_numpy(), d.label_pkts.to_numpy()):
        raise ValueError(f"{path}: feature and label packet counts differ")
    for col in LABELS:
        if not d[col].isin([-1, 0, 1]).all():
            raise ValueError(f"{path}: invalid values in {col}")
        d[col] = d[col].astype(int)
    return d.drop(columns="label_pkts")


def hist_profile(d):
    p = d[HIST].to_numpy(float)
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1)


def matrix(d, mode, profile):
    """Use one histogram distance and 16 other scalar features."""
    cols = []
    for f in FEATURES:
        if f == "hist_dist":
            cols.append(0.5 * np.abs(hist_profile(d) - profile).sum(axis=1))
        else:
            col = SKETCH.get(f, f) if mode == "sketch" else f
            cols.append(d[col].to_numpy(float))
    return np.column_stack(cols)


def calibrate(x):
    mu = x.mean(axis=0)
    return {
        "lo": np.percentile(x, 1, axis=0),
        "hi": np.percentile(x, 99, axis=0),
        "mu": mu,
        "sd": np.maximum(x.std(axis=0), 0.01 * np.abs(mu) + 1e-6),
    }


def percentile_flags(x, st):
    return (x < st["lo"]) | (x > st["hi"])


def ewma_flags(x, st, m, k=3.0, alpha=0.1):
    """Original EWMA rule; freeze all running statistics during alarms."""
    mu = st["mu"].copy()
    var = st["sd"] ** 2
    floor = 0.5 * st["sd"]
    flags = np.zeros(x.shape, dtype=bool)
    for i, row in enumerate(x):
        sd = np.maximum(np.sqrt(var), floor)
        delta = row - mu
        flags[i] = np.abs(delta) / sd > k
        if flags[i].sum() < m:
            mu += alpha * delta
            var = (1 - alpha) * (var + alpha * delta * delta)
    return flags


def cusum_flags(x, st, kappa=0.5, h=5.0):
    """Original two-sided CUSUM on calibrated z-scores, capped at 2h."""
    z = (x - st["mu"]) / st["sd"]
    sp = np.zeros(x.shape[1])
    sn = np.zeros(x.shape[1])
    flags = np.zeros(x.shape, dtype=bool)
    for i, row in enumerate(z):
        sp = np.minimum(2 * h, np.maximum(0, sp + row - kappa))
        sn = np.minimum(2 * h, np.maximum(0, sn - row - kappa))
        flags[i] = (sp > h) | (sn > h)
    return flags


def score(y, pred):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=bool)
    known = y != -1
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    def div(a, b):
        return a / b if b else float("nan")
    return dict(
        TP=tp, FP=fp, TN=tn, FN=fn,
        precision=div(tp, tp + fp),
        recall=div(tp, tp + fn),
        F1=div(2 * tp, 2 * tp + fp + fn),
        FPR=div(fp, fp + tn),
        FNR=div(fn, fn + tp),
        attack_epochs=tp + fn, benign_epochs=tn + fp,
        indeterminate_epochs=int((~known).sum()),
        scored_epochs=int(known.sum()),
    )


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calibration", type=Path, default=CALIBRATION)
    ap.add_argument("--development", type=Path, default=DEVELOPMENT)
    ap.add_argument("--benign-eval", type=Path, nargs="+",
                    help="Optional separate benign evaluation feature folders; default: none")
    ap.add_argument("--output", type=Path, default=OUTPUT)
    ap.add_argument("--sizes", type=float, nargs="+", default=[0.5, 1, 5],
                    choices=[0.5, 1, 5])
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--k", type=float, default=3.0)
    ap.add_argument("--kappa", type=float, default=0.5)
    ap.add_argument("--h", type=float, default=5.0)
    a = ap.parse_args()
    if not (0 < a.alpha <= 1 and a.k > 0 and a.kappa >= 0 and a.h > 0):
        ap.error("Invalid EWMA/CUSUM parameters")
    if len(set(a.sizes)) != len(a.sizes):
        ap.error("Epoch sizes must be unique")
    return a


def main():
    a = parse_args()
    cal_path = a.calibration.resolve()
    dev_path = a.development.resolve()
    if cal_path == dev_path:
        raise ValueError("Calibration and development must be separate")
    benign = [p.resolve() for p in (a.benign_eval or [])]
    if len(set(benign)) != len(benign) or cal_path in benign or dev_path in benign:
        raise ValueError("Duplicate or overlapping calibration/development/evaluation folders")
    # Protect against accidentally using the reserved testing directory.
    if any("testing" in [s.lower() for s in p.parts]
           for p in [cal_path, dev_path, *benign]):
        raise ValueError("This script is for development only; testing is reserved")
    output = a.output.resolve()
    if output in [cal_path, dev_path, *benign]:
        raise ValueError("Output must be separate from input folders")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}. Use --output with a new folder.")
    # Validate presence of all required input files before starting.
    for size in a.sizes:
        for folder in [cal_path, dev_path, *benign]:
            path = folder / f"features_{size:g}s.csv"
            if not path.is_file():
                raise FileNotFoundError(path)
        path = dev_path / f"labels_{size:g}s.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
    # Check all primary ground-truth classes before creating any output.
    problems = []
    for size in a.sizes:
        dev = read_development(dev_path, size)
        counts = dev["label_10"].value_counts()
        n_attack = int(counts.get(1, 0))
        n_benign = int(counts.get(0, 0))
        n_unknown = int(counts.get(-1, 0))
        print(f"{size:g}s development labels: attack={n_attack}, "
              f"benign={n_benign}, indeterminate={n_unknown}")
        if n_attack == 0 or (n_benign == 0 and not benign):
            problems.append(f"{size:g}s: attack={n_attack}, benign={n_benign}, "
                            f"indeterminate={n_unknown}")
    if problems:
        raise SystemExit(
            "Cannot tune m with both classes represented: " + "; ".join(problems)
            + ". If development has no known benign epochs, provide separate "
              "benign evaluation data via --benign-eval. Do not reuse the "
              "calibration epochs as evaluation negatives.")
    output.mkdir(parents=True, exist_ok=True)
    print(f"Calibration: {cal_path}")
    print(f"Development: {dev_path}")
    print(f"Benign evaluation captures: {len(benign)}")
    if not benign:
        print("Evaluation: CIC2019 development only; no extra benign partitions.")
    else:
        print("Evaluation: CIC2019 development plus explicitly supplied benign captures.")
    print("Primary label: label_10; sensitivity: label_25 and label_50 at fixed m.")
    print("Percentile: original two-sided 1st/99th percentile rule.")
    sweep, best, sensitivity, calibration_rows, source_rows = [], [], [], [], []
    manifest = {
        "status": "running", "calibration": str(cal_path),
        "development": str(dev_path), "benign_evaluation": [str(p) for p in benign],
        "benign_selection": "development_only" if not benign else "explicit",
        "primary_label": "label_10", "sensitivity_labels": LABELS[1:],
        "m_values": list(range(1, len(FEATURES) + 1)),
        "tie_break": "highest F1, lowest FPR, smallest m",
        "features": FEATURES, "sketch_columns": SKETCH,
        "sizes": a.sizes, "modes": ["exact", "sketch"],
        "parameters": {"percentile_lower": 1, "percentile_upper": 99,
                       "ewma_alpha": a.alpha, "ewma_k": a.k,
                       "cusum_kappa": a.kappa, "cusum_h": a.h},
        "state_policy": "reset at each separate capture; retain chronological unknown epochs in detector state",
        "metrics_policy": "exclude -1 only when scoring; undefined ratios are blank",
        "pooling": "micro-averaged confusion counts across development and benign evaluation epochs",
    }
    manifest_path = output / "run_config.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for size in a.sizes:
        cal = read_features(cal_path, size)
        dev = read_development(dev_path, size)
        # Each capture is a separate sequence, not a concatenated time series.
        frames = [dev]
        names = [f"CIC2019/{dev_path.name}"]
        for folder in benign:
            d = read_features(folder, size)
            for col in LABELS:
                d[col] = 0
            frames.append(d)
            names.append(f"CIC2017/{folder.name}")
        y = {col: np.concatenate([d[col].to_numpy(int) for d in frames])
             for col in LABELS}
        if not (np.any(y["label_10"] == 1) and np.any(y["label_10"] == 0)):
            raise ValueError(f"{size:g}s: both known attack and benign epochs are needed for m tuning")
        print(f"\n{size:g}s: calibration={len(cal)}, "
              f"development={len(dev)}, benign evaluation={sum(map(len, frames[1:]))}, "
              f"primary attack={(y['label_10']==1).sum()}, "
              f"primary benign={(y['label_10']==0).sum()}, "
              f"primary unknown={(y['label_10']==-1).sum()}", flush=True)
        profile = hist_profile(cal).mean(axis=0)
        pd.DataFrame({"bin": HIST, "benign_mean_share": profile}).to_csv(
            output / f"histogram_profile_{size:g}s.csv", index=False)
        for mode in ("exact", "sketch"):
            st = calibrate(matrix(cal, mode, profile))
            for j, f in enumerate(FEATURES):
                calibration_rows.append(dict(epoch=size, mode=mode, feature=f,
                    source_column=SKETCH.get(f, f) if mode == "sketch" else f,
                    **{key: float(val[j]) for key, val in st.items()}))
            xs = [matrix(d, mode, profile) for d in frames]
            metadata = pd.concat([
                d[["epoch_start", "pkts", *LABELS]].assign(source=name)
                for d, name in zip(frames, names)
            ], ignore_index=True)
            for detector in DETECTORS:
                print(f"  {mode} / {detector}: evaluating m=1..17", flush=True)
                def flags_for_m(m):
                    if detector == "percentile":
                        return np.concatenate([percentile_flags(x, st) for x in xs])
                    if detector == "cusum":
                        return np.concatenate([cusum_flags(x, st, a.kappa, a.h) for x in xs])
                    return np.concatenate([ewma_flags(x, st, m, a.k, a.alpha) for x in xs])
                # Only EWMA needs recomputation for every m: alarm controls adaptation.
                static = None if detector == "ewma" else flags_for_m(1)
                best_key, best_flags, best_row = None, None, None
                for m in range(1, len(FEATURES) + 1):
                    flags = flags_for_m(m) if static is None else static
                    pred = flags.sum(axis=1) >= m
                    row = dict(epoch=size, mode=mode, detector=detector, m=m,
                               ground_truth="label_10", calibration_epochs=len(cal),
                               **score(y["label_10"], pred))
                    sweep.append(row)
                    key = (row["F1"], -row["FPR"], -m)
                    if best_key is None or key > best_key:
                        best_key, best_flags, best_row = key, flags, row
                best.append(best_row)
                m = best_row["m"]
                votes = best_flags.sum(axis=1)
                pred = votes >= m
                for col in LABELS[1:]:
                    sensitivity.append(dict(epoch=size, mode=mode, detector=detector,
                        m=m, ground_truth=col, **score(y[col], pred)))
                start = 0
                for d, name in zip(frames, names):
                    stop = start + len(d)
                    source_rows.append(dict(epoch=size, mode=mode, detector=detector,
                        m=m, source=name, ground_truth="label_10",
                        **score(y["label_10"][start:stop], pred[start:stop])))
                    start = stop
                result = metadata.copy()
                result["m"] = m
                result["anomalous_features"] = votes
                result["prediction"] = pred.astype(int)
                result["scored_primary"] = (y["label_10"] != -1).astype(int)
                for j, f in enumerate(FEATURES):
                    result[f"flag_{f}"] = best_flags[:, j].astype(int)
                result.to_csv(output / f"predictions_{size:g}s_{mode}_{detector}.csv", index=False)
                print(f"    best m={m}, F1={best_row['F1']:.6f}, "
                      f"FPR={best_row['FPR']:.6f}", flush=True)
        # Save cumulative tables after each epoch duration.
        for filename, rows in [
            ("m_sweep.csv", sweep), ("results.csv", best),
            ("sensitivity.csv", sensitivity), ("calibration_stats.csv", calibration_rows),
            ("per_source_results.csv", source_rows),
        ]:
            pd.DataFrame(rows).to_csv(output / filename, index=False)
    manifest["status"] = "complete"
    manifest["configurations"] = len(best)
    manifest["m_trials"] = len(sweep)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nBest development configurations:")
    print(pd.DataFrame(best)[["epoch", "mode", "detector", "m", "F1",
                              "precision", "recall", "FPR", "FNR"]].round(5).to_string(index=False))
    print(f"\nResults saved in {output}")


if __name__ == "__main__":
    main()
