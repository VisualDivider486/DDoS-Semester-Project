"""DNS amplification: single-feature and group ablation, development only.

Place beside baseline_full_v2.py. Uses the baseline's actual detector
functions, feature definitions, calibration and scoring. No PCAP reads.
First reproduce the full baseline against its saved results.csv; stop on
any mismatch. Each ablation starts from the full 17-feature set.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import baseline_full_v2 as base

ROOT = Path(r"C:\Users\kwsta\Downloads\project")
BENIGN_ROOT = ROOT / "2.benign traffic 10gb" / "features"
CALIBRATION = BENIGN_ROOT / "partition_00000_20170703135558"
BENIGN_EVAL = BENIGN_ROOT / "partition_00048_20170703203558"
DEVELOPMENT = ROOT / "1.5_cic2019_split_sel_dev_test" / "development"
OUTPUT = ROOT / "6.redundancy_analysis" / "feature_ablation"
GROUPS = {
    "traffic_volume": ["pkt_rate", "udp_byte_rate", "large_pkts"],
    "ip_distribution": ["src_entropy", "dst_entropy", "top_src_share"],
    "dns_specific": ["sport53_pkts", "sport53_bytes", "port53_share_udp",
                     "distinct_src_port53"],
    "packet_size": ["avg_bytes_per_pkt", "hist_dist", "large_pkts"],
    "port_distribution": ["sport_entropy", "dport_entropy"],
}
FEATURES = list(base.FEATURES)
METRICS = ["F1", "precision", "recall", "FPR", "FNR"]
COUNTS = ["TP", "FP", "TN", "FN", "attack_epochs", "benign_epochs",
          "indeterminate_epochs", "scored_epochs"]
KEYS = ["epoch", "mode", "detector"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calibration", type=Path, default=CALIBRATION)
    ap.add_argument("--development", type=Path, default=DEVELOPMENT)
    ap.add_argument("--benign-eval", type=Path, default=BENIGN_EVAL)
    ap.add_argument("--baseline-results", type=Path,
                    default=Path(__file__).resolve().with_name("results.csv"),
                    help="Original full baseline results.csv (default: beside this script)")
    ap.add_argument("--output", type=Path, default=OUTPUT)
    ap.add_argument("--sizes", nargs="+", type=float, choices=[.5, 1, 5],
                    default=[.5, 1, 5])
    ap.add_argument("--alpha", type=float, default=.1)
    ap.add_argument("--k", type=float, default=3.)
    ap.add_argument("--kappa", type=float, default=.5)
    ap.add_argument("--h", type=float, default=5.)
    a = ap.parse_args()
    if len(set(a.sizes)) != len(a.sizes):
        ap.error("Duplicate epoch sizes.")
    if not (0 < a.alpha <= 1 and a.k > 0 and a.kappa >= 0 and a.h > 0):
        ap.error("Invalid detector parameters.")
    return a


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def optimize(xs, st, y, detector, a):
    """Sweep every legal m. Separate captures reset all detector state."""
    n = xs[0].shape[1]
    if detector == "percentile":
        static = np.concatenate([base.percentile_flags(x, st) for x in xs])
    elif detector == "cusum":
        static = np.concatenate([base.cusum_flags(x, st, a.kappa, a.h) for x in xs])
    elif detector == "ewma":
        static = None
    else:
        raise ValueError(f"Unknown detector {detector}")
    votes_static = None if static is None else static.sum(axis=1)
    best_key, best, best_pred = None, None, None
    sweep = []
    for m in range(1, n + 1):
        # EWMA's alarm-dependent adaptation must be recomputed for every
        # retained subset AND every m. Slicing old EWMA flags is invalid.
        if votes_static is None:
            votes = np.concatenate([
                base.ewma_flags(x, st, m, a.k, a.alpha).sum(axis=1) for x in xs
            ])
        else:
            votes = votes_static
        pred = votes >= m
        row = dict(m=m, **base.score(y, pred))
        sweep.append(row)
        key = (row["F1"], -row["FPR"], -m)
        if best_key is None or key > best_key:
            best_key, best, best_pred = key, row, pred
    return best, best_pred, sweep


def load_reference(path, sizes):
    ref = pd.read_csv(path)
    required = set(KEYS + ["m", "ground_truth", "calibration_epochs"] + METRICS + COUNTS)
    if not required.issubset(ref.columns):
        raise ValueError(f"Baseline CSV missing columns: {sorted(required - set(ref.columns))}")
    ref = ref[ref.epoch.isin(sizes)].copy()
    expected = {(s, mode, d) for s in sizes for mode in ("exact", "sketch")
                for d in base.DETECTORS}
    actual = set(ref[KEYS].itertuples(index=False, name=None))
    if actual != expected or ref.duplicated(KEYS).any() or not (ref.ground_truth == "label_10").all():
        raise ValueError("Reference must contain one label_10 baseline result per configuration.")
    return ref.set_index(KEYS)


def check_reference(actual, expected, key):
    errors = []
    for col in ["m", "calibration_epochs"] + COUNTS:
        if actual[col] != expected[col]:
            errors.append(f"{col}: reproduced={actual[col]}, saved={expected[col]}")
    for col in METRICS:
        if not np.isclose(actual[col], expected[col], rtol=0, atol=1e-10, equal_nan=True):
            errors.append(f"{col}: reproduced={actual[col]}, saved={expected[col]}")
    if errors:
        raise ValueError(f"Full baseline reproduction failed for {key}: "
                         + "; ".join(errors)
                         + ". Check original datasets, detector parameters and baseline version.")


def add_comparison(row, reference):
    row.update({f"baseline_{col}": reference[col] for col in ["m"] + METRICS + COUNTS})
    row.update({f"delta_{col}": row[col] - reference[col] for col in METRICS + COUNTS})
    row["delta_m"] = row["m"] - reference["m"]
    # No arbitrary acceptable-loss threshold: report exact non-degradation
    # flags as descriptive screening, not proof of equivalence.
    row["F1_not_lower"] = bool(row["F1"] >= reference["F1"] - 1e-12)
    row["FPR_not_higher"] = bool(row["FP"] <= reference["FP"])
    row["FNR_not_higher"] = bool(row["FN"] <= reference["FN"])
    row["no_worse_F1_FPR_FNR"] = (row["F1_not_lower"] and row["FPR_not_higher"]
                                  and row["FNR_not_higher"])
    return row


def write_summary(results, output):
    d = pd.DataFrame(results)
    summary = d.groupby(["ablation_type", "ablation", "removed_features",
                         "n_retained"], sort=False, dropna=False).agg(
        configurations=("F1", "size"),
        mean_delta_F1=("delta_F1", "mean"),
        worst_delta_F1=("delta_F1", "min"),
        max_delta_FPR=("delta_FPR", "max"),
        max_delta_FNR=("delta_FNR", "max"),
        F1_not_lower_count=("F1_not_lower", "sum"),
        no_worse_count=("no_worse_F1_FPR_FNR", "sum"),
    ).reset_index()
    summary = summary.sort_values(["no_worse_count", "worst_delta_F1",
                                   "mean_delta_F1"], ascending=False)
    summary.to_csv(output / "ablation_summary.csv", index=False)


def main():
    a = parse_args()
    cal_path, dev_path, benign_path = [p.resolve() for p in
                                      (a.calibration, a.development, a.benign_eval)]
    inputs = [cal_path, dev_path, benign_path]
    output = a.output.resolve()
    ref_path = a.baseline_results.resolve()
    if len(set(inputs)) != 3:
        raise ValueError("Calibration, development and benign evaluation must be separate.")
    if any("testing" in [s.lower() for s in p.parts] for p in [*inputs, ref_path, output]):
        raise ValueError("Testing is reserved.")
    if any(output == p or p in output.parents for p in inputs):
        raise ValueError("Output must be separate from input folders.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Output already exists and is not empty: {output}. Use --output.")
    if not ref_path.is_file():
        raise FileNotFoundError(f"{ref_path}: copy your original baseline results.csv beside "
                                "this script or specify --baseline-results with its path.")
    if len(FEATURES) != 17 or len(set(FEATURES)) != 17:
        raise ValueError("Expected the original 17-feature baseline.")
    if any(not set(g).issubset(FEATURES) for g in GROUPS.values()):
        raise ValueError("Unknown group feature.")
    reference = load_reference(ref_path, a.sizes)
    experiments = [("single", f, [f]) for f in FEATURES]
    experiments += [("group", name, group) for name, group in GROUPS.items()]
    contexts = {}
    verified = []
    # Preflight: reproduce every requested baseline before any ablation.
    for size in a.sizes:
        cal = base.read_features(cal_path, size)
        dev = base.read_development(dev_path, size)
        benign = base.read_features(benign_path, size)
        for label in base.LABELS:
            benign[label] = 0
        frames = [dev, benign]
        y = {label: np.concatenate([d[label].to_numpy(int) for d in frames])
             for label in base.LABELS}
        if not (np.any(y["label_10"] == 0) and np.any(y["label_10"] == 1)):
            raise ValueError(f"{size:g}s: both primary label classes are required.")
        profile = base.hist_profile(cal).mean(axis=0)
        for mode in ("exact", "sketch"):
            st = base.calibrate(base.matrix(cal, mode, profile))
            xs = [base.matrix(d, mode, profile) for d in frames]
            contexts[size, mode] = (xs, st, y)
            for detector in base.DETECTORS:
                key = (size, mode, detector)
                best, _, _ = optimize(xs, st, y["label_10"], detector, a)
                row = dict(epoch=size, mode=mode, detector=detector,
                           ground_truth="label_10", calibration_epochs=len(cal), **best)
                check_reference(row, reference.loc[key], key)
                verified.append(row)
                print(f"Verified full baseline: {size:g}s / {mode} / {detector}", flush=True)

    # All references now match; use recomputed full-precision values.
    refs = {(r["epoch"], r["mode"], r["detector"]): r for r in verified}
    output.mkdir(parents=True, exist_ok=True)
    config = dict(status="running", calibration=str(cal_path), development=str(dev_path),
                  benign_evaluation=str(benign_path), baseline_results=str(ref_path),
                  baseline_results_sha256=digest(ref_path),
                  baseline_module_sha256=digest(Path(base.__file__)),
                  input_sha256={str(folder / f"features_{size:g}s.csv"):
                                digest(folder / f"features_{size:g}s.csv")
                                for size in a.sizes for folder in inputs},
                  label_sha256={str(dev_path / f"labels_{size:g}s.csv"):
                                digest(dev_path / f"labels_{size:g}s.csv") for size in a.sizes},
                  sizes=a.sizes, modes=["exact", "sketch"], detectors=base.DETECTORS,
                  features=FEATURES, groups=GROUPS, primary_label="label_10",
                  sensitivity_labels=base.LABELS[1:],
                  parameters=dict(alpha=a.alpha, k=a.k, kappa=a.kappa, h=a.h,
                                  percentile_lower=1, percentile_upper=99),
                  tie_break="highest F1, lowest FPR, smallest m",
                  ablation_policy="each removal starts independently from all 17 features",
                  delta_policy="reduced minus reproduced full baseline; positive FPR/FNR delta is worse",
                  state_policy="reset between captures; EWMA recomputed for every subset and m",
                  measurement_policy="feature-level only; no claims of measured operation savings",
                  numpy_version=np.__version__, pandas_version=pd.__version__)
    manifest = output / "run_config.json"
    manifest.write_text(json.dumps(config, indent=2), encoding="utf-8")
    pd.DataFrame(verified).to_csv(output / "baseline_reproduced.csv", index=False)
    results, sweep_rows, sensitivity = [], [], []
    for size in a.sizes:
        for mode in ("exact", "sketch"):
            xs, st, y = contexts[size, mode]
            for detector in base.DETECTORS:
                ref = refs[size, mode, detector]
                print(f"\n{size:g}s / {mode} / {detector}: {len(experiments)} ablations", flush=True)
                for kind, name, removed in experiments:
                    keep = [i for i, f in enumerate(FEATURES) if f not in removed]
                    retained = [FEATURES[i] for i in keep]
                    reduced_xs = [x[:, keep] for x in xs]
                    reduced_st = {k: v[keep] for k, v in st.items()}
                    meta = dict(epoch=size, mode=mode, detector=detector,
                                ablation_type=kind, ablation=name,
                                removed_features=";".join(removed),
                                retained_features=";".join(retained),
                                n_removed=len(removed), n_retained=len(keep))
                    best, pred, trials = optimize(reduced_xs, reduced_st, y["label_10"],
                                                  detector, a)
                    results.append(add_comparison(dict(**meta, ground_truth="label_10",
                                                       **best), ref))
                    sweep_rows.extend(dict(**meta, ground_truth="label_10", **t) for t in trials)
                    for label in base.LABELS[1:]:
                        sensitivity.append(dict(**meta, ground_truth=label, m=best["m"],
                                                **base.score(y[label], pred)))
                    print(f"  {kind}/{name}: m={best['m']}, F1={best['F1']:.6f}, "
                          f"delta F1={best['F1']-ref['F1']:+.6f}", flush=True)
                # Save after each completed detector/epoch/mode configuration.
                for filename, rows in [
                    ("ablation_results.csv", results),
                    ("ablation_m_sweep.csv", sweep_rows),
                    ("ablation_sensitivity.csv", sensitivity),
                ]:
                    pd.DataFrame(rows).to_csv(output / filename, index=False)
                write_summary(results, output)
    expected_results = len(verified) * len(experiments)
    expected_trials = len(verified) * sum(17 - len(g) for _, _, g in experiments)
    if len(results) != expected_results or len(sweep_rows) != expected_trials:
        raise RuntimeError("Unexpected ablation result counts.")
    config.update(status="complete", baseline_configurations=len(verified),
                  ablation_configurations=len(results), threshold_trials=len(sweep_rows),
                  sensitivity_rows=len(sensitivity))
    manifest.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nCompleted {len(results)} ablations and {len(sweep_rows)} threshold trials.")
    print(f"Results saved in {output}")


if __name__ == "__main__":
    main()
