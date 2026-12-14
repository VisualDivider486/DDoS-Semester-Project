"""SYN feature selection using the DNS team's percentile validation procedure."""
import argparse
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from baseline import EXPANDED, calibrate, evaluate, percentile_flags, write_csv
from extract import prepare

FEATURES = list(EXPANDED)


def best_vote(flags, labels, features):
    """Maximise validation F1, then minimise FPR, then take the smallest m."""
    counts = flags[features].sum(axis=1).to_numpy()
    thresholds = np.arange(1, len(features) + 1)
    predictions = counts[:, None] >= thresholds
    tp = predictions[labels].sum(axis=0)
    fp = predictions[~labels].sum(axis=0)
    f1 = 2 * tp / (labels.sum() + tp + fp)
    fpr = fp / (~labels).sum()
    index = np.lexsort((thresholds, fpr, -f1))[0]
    return dict(m=int(thresholds[index]), F1=float(f1[index]), FPR=float(fpr[index]))


def select(cal, val, folder, tag, cutoff):
    block = pd.concat([cal, val], ignore_index=True)
    corr = block[FEATURES].corr(method="spearman")
    corr.to_csv(folder / f"correlation_{tag}.csv", na_rep="NA", index_label="feature")
    pairs = [(a, b, corr.at[a, b]) for a, b in combinations(FEATURES, 2)
             if abs(corr.at[a, b]) >= cutoff]
    pd.DataFrame(pairs, columns=["feature_a", "feature_b", "rho"]).to_csv(
        folder / f"strong_pairs_{tag}.csv", index=False)
    # Match the DNS tie-break for undefined correlations while keeping NA in the CSV.
    strength = corr.abs().fillna(0)
    mi = pd.Series(mutual_info_classif(block[FEATURES].to_numpy(float),
                                      block.label.to_numpy(), random_state=0), index=FEATURES)
    ranks = mi.rank(ascending=False, method="min")
    stats = calibrate(cal[FEATURES].to_numpy(float).tolist())
    flags = pd.DataFrame(percentile_flags(val[FEATURES].to_numpy(float), stats), columns=FEATURES)
    labels = val.label.to_numpy(bool)
    remaining = FEATURES.copy()
    full = best_vote(flags, labels, remaining)
    curve = [dict(features_left=len(remaining), **full, removed_to_get_here="",
                  features=" ".join(remaining))]
    summary = {}
    while len(remaining) > 1:
        candidates = []
        for feature in remaining:
            rest = [item for item in remaining if item != feature]
            result = best_vote(flags, labels, rest)
            similarity = strength.loc[feature, rest]
            if len(remaining) == len(FEATURES):
                partner = similarity.idxmax() if similarity.max() > 0 else ""
                summary[feature] = dict(feature=feature, MI=mi[feature], MI_rank=int(ranks[feature]),
                    most_correlated_with=partner, abs_rho=similarity.max() if partner else None,
                    F1_without=result["F1"], delta_F1=result["F1"] - full["F1"],
                    m_without=result["m"], FPR_without=result["FPR"])
            # DNS elimination ties prefer higher redundancy, lower MI, then later column.
            key = (result["F1"], similarity.max(), -mi[feature], FEATURES.index(feature))
            candidates.append((key, feature, rest, result))
        _, removed, remaining, chosen = max(candidates, key=lambda item: item[0])
        summary[removed]["removal_order"] = len(curve)
        curve.append(dict(features_left=len(remaining), **chosen, removed_to_get_here=removed,
                          features=" ".join(remaining)))
    summary[remaining[0]]["removal_order"] = len(FEATURES)
    pd.DataFrame(summary.values()).sort_values("removal_order").to_csv(
        folder / f"redundancy_{tag}.csv", index=False)
    # Select a point on the validation curve before evaluating the test set.
    eligible = [row for row in curve if row["features_left"] >= 1]
    best = max(curve, key=lambda row: (row["F1"], -row["FPR"], -row["features_left"]))
    for row in curve:
        row["selected"] = row is best
    pd.DataFrame(curve).to_csv(folder / f"elimination_{tag}.csv", index=False)
    plot_results(corr, curve, best, folder, tag)
    return curve, best


def plot_results(corr, curve, best, folder, tag):
    fig, ax = plt.subplots(figsize=(10, 9), constrained_layout=True)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("lightgray")
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap=cmap)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90)
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    ax.set_title(f"Spearman correlation on calibration and validation | {tag}")
    fig.colorbar(image, ax=ax, shrink=0.75, label="Spearman ρ   (grey = undefined)")
    fig.savefig(folder / f"corr_{tag}.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    counts = [row["features_left"] for row in curve]
    ax.plot(counts, [row["F1"] for row in curve], "o-", color="#155f79")
    ax.scatter(best["features_left"], best["F1"], color="#d45518", s=95, zorder=3,
               label=f"Selected {best['features_left']} features, m = {best['m']}")
    ax.set_xticks(counts)
    ax.invert_xaxis()
    ax.set_ylim(-0.02, 1.04)
    ax.set(xlabel="Features remaining", ylabel="Validation F1",
           title=f"Progressive elimination with percentile voting | {tag}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="best")
    fig.savefig(folder / f"elimination_{tag}.png", dpi=160)
    plt.close(fig)


def run_size(size, frame, folder, cutoff):
    tag = f"{size:g}s"
    if not np.isfinite(frame[FEATURES].to_numpy(float)).all():
        raise ValueError(f"{tag}: missing or non-finite measurements")
    cal = frame[frame.split == "calibration"]
    val = frame[frame.split == "validation"]
    test = frame[frame.split == "test"]
    if len(cal) * size != 500 or set(cal.label) != {0}:
        raise ValueError(f"{tag}: calibration must contain 500 benign seconds")
    if set(val.label) != {0, 1} or set(test.label) != {0, 1}:
        raise ValueError(f"{tag}: validation and test must each contain both classes")
    print(f"{tag} | {frame.label_method.iloc[0]} labels | calibration {len(cal)}, "
          f"validation {len(val)} ({val.label.sum()} attack), test {len(test)} ({test.label.sum()} attack)")
    for name, data in [("calibration", cal), ("validation", val), ("test", test)]:
        data.to_csv(folder / f"{name}_{tag}.csv", index=False)
    curve, best = select(cal, val, folder, tag, cutoff)
    full = curve[0]
    # The original evaluator calibrates on the first 500 seconds. Exclude validation.
    path = folder / f"eval_{tag}.csv"
    pd.concat([cal, test]).to_csv(path, index=False)
    reports = []
    for name, choice in [("full", full), ("selected", best)]:
        features = tuple(choice["features"].split())
        votes = choice["m"]
        predictions, results = evaluate(path, size, 500, votes, features)
        write_csv(folder / f"predictions_{name}_{tag}.csv", predictions)
        for result in results:
            reports.append(dict(feature_set=name, n_features=len(features), m=votes,
                                features=choice["features"], **result))
            print(f"{name:8} {len(features):2} features  m={votes:2}  {result['detector']:10} "
                  f"test F1 {result['F1']:.3f}  FP {result['FP']}  FN {result['FN']}")
    write_csv(folder / f"comparison_{tag}.csv", reports)
    sweep = []
    for row in curve:
        features = tuple(row["features"].split())
        _, results = evaluate(path, size, 500, row["m"], features)
        for r in results:
            sweep.append(dict(n_features=len(features), m=row["m"], selected=row["selected"],
                              features=row["features"], val_F1=row["F1"], val_FPR=row["FPR"], **r))
    write_csv(folder / f"sweep_{tag}.csv", sweep)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcaps", type=Path, default=Path("pcaps"))
    parser.add_argument("--sizes", type=float, nargs="+", choices=(0.5, 1, 5), default=[0.5, 1, 5])
    parser.add_argument("--output-dir", type=Path, required=True, help="New results directory")
    parser.add_argument("--corr", type=float, default=0.90, help="Strong-pair reporting threshold")
    parser.add_argument("--reuse-1s", type=Path, help="Existing expanded CSV folder for --sizes 1")
    parser.add_argument("--switch-atk", "--switch_ATK", action="store_true", help="swap attacks: SYN5mil for validation, SYN_chunk_00000 for test")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture-labels", action="store_true", help="Use the original capture intervals")
    mode.add_argument("--packet-labels", type=Path, help="Directory of per-packet label CSV files")
    args = parser.parse_args()
    args.sizes = list(dict.fromkeys(args.sizes))
    if args.reuse_1s and (args.sizes != [1] or args.packet_labels):
        parser.error("--reuse-1s requires --sizes 1 --capture-labels")
    if not 0 < args.corr <= 1:
        parser.error("Use a correlation threshold above zero and at most one")
    out = args.output_dir
    if out.exists():
        parser.error(f"{out} exists. Choose a new output directory.")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp) / "results"
            stage.mkdir()
            for size, data in prepare(args):
                run_size(size, data, stage, args.corr)
            stage.rename(out)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print("Saved", out)


if __name__ == "__main__":
    main()
