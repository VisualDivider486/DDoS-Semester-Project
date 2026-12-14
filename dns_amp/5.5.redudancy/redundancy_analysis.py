"""DNS amplification: development-only feature redundancy screening.

Place next to baseline_full_v2.py. Reuse its exact feature definitions and
input validation, including the calibration-derived histogram distance.
No detector fitting, feature removal, PCAP processing or testing access.

Dependencies: numpy, pandas, matplotlib.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from baseline_full_v2 import FEATURES, read_features, read_development, hist_profile, matrix

ROOT = Path(r"C:\Users\kwsta\Downloads\project")
BENIGN_ROOT = ROOT / "2.benign traffic 10gb" / "features"
CALIBRATION = BENIGN_ROOT / "partition_00000_20170703135558"
BENIGN_EVAL = BENIGN_ROOT / "partition_00048_20170703203558"
DEVELOPMENT = ROOT / "1.5_cic2019_split_sel_dev_test" / "development"
OUTPUT = ROOT / "6.redundancy_analysis" / "correlation_mi"


def discretize(x, bins):
    """Approximate equal-frequency bins without splitting identical values.

    Preserve distinct values if their number is <= bins. Otherwise choose
    the cumulative-count boundaries closest to the desired quantiles.
    Duplicate boundaries collapse, so fewer than bins may be occupied.
    """
    values, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    if len(values) <= bins:
        return inverse
    boundaries = np.cumsum(counts)[:-1]
    targets = len(x) * np.arange(1, bins) / bins
    cuts = np.unique([np.argmin(np.abs(boundaries - t)) + 1 for t in targets])
    return np.searchsorted(cuts, inverse, side="right")


def entropy(x):
    p = np.unique(x, return_counts=True)[1] / len(x)
    return float(-np.sum(p * np.log2(p)))


def mi(x, y):
    """Empirical discrete mutual information in bits."""
    _, xi = np.unique(x, return_inverse=True)
    _, yi = np.unique(y, return_inverse=True)
    ny = int(yi.max()) + 1
    counts = np.bincount(xi * ny + yi,
                         minlength=(int(xi.max()) + 1) * ny).reshape(-1, ny)
    p = counts / len(x)
    independent = p.sum(axis=1, keepdims=True) * p.sum(axis=0, keepdims=True)
    mask = p > 0
    return max(0.0, float(np.sum(p[mask] * np.log2(p[mask] / independent[mask]))))


def mi_matrices(x, bins):
    z = [discretize(x[:, j], bins) for j in range(x.shape[1])]
    h = np.array([entropy(v) for v in z])
    k = len(z)
    raw = np.zeros((k, k))
    normalized = np.full((k, k), np.nan)
    for i in range(k):
        for j in range(i, k):
            v = h[i] if i == j else mi(z[i], z[j])
            raw[i, j] = raw[j, i] = v
            if h[i] + h[j] > 0:
                normalized[i, j] = normalized[j, i] = np.clip(
                    2 * v / (h[i] + h[j]), 0, 1)
    return z, h, raw, normalized


def heatmap(df, path, title, signed):
    fig, ax = plt.subplots(figsize=(12, 10))
    cmap = plt.get_cmap("RdBu_r" if signed else "viridis").copy()
    cmap.set_bad("#d9d9d9")
    values = df.to_numpy()
    im = ax.imshow(np.ma.masked_invalid(values), cmap=cmap,
                   vmin=-1 if signed else 0, vmax=1, interpolation="nearest")
    ax.set_xticks(np.arange(len(FEATURES)))
    ax.set_yticks(np.arange(len(FEATURES)))
    ax.set_xticklabels(FEATURES, rotation=55, ha="right", fontsize=9)
    ax.set_yticklabels(FEATURES, fontsize=9)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            v = values[i, j]
            if np.isfinite(v):
                rgba = cmap(im.norm(v))
                luminance = .299 * rgba[0] + .587 * rgba[1] + .114 * rgba[2]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=6.5, color="black" if luminance > .55 else "white")
            else:
                ax.text(j, i, "NA", ha="center", va="center", fontsize=6, color="#555555")
    ax.set_title(title, fontsize=13, pad=15)
    fig.colorbar(im, ax=ax, shrink=.78, pad=.025)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", type=Path, default=CALIBRATION)
    p.add_argument("--development", type=Path, default=DEVELOPMENT)
    p.add_argument("--benign-eval", type=Path, default=BENIGN_EVAL)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--sizes", nargs="+", type=float, choices=[.5, 1, 5], default=[.5, 1, 5])
    p.add_argument("--bins", type=int, default=5)
    p.add_argument("--corr-threshold", type=float, default=.9)
    p.add_argument("--nmi-threshold", type=float, default=.8)
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()
    if not (2 <= a.bins <= 20 and 0 < a.corr_threshold <= 1 and 0 < a.nmi_threshold <= 1):
        p.error("Use 2..20 bins and screening thresholds in (0, 1].")
    if len(set(a.sizes)) != len(a.sizes):
        p.error("Duplicate epoch sizes.")
    return a


def main():
    a = args()
    cal_path, dev_path, benign_path = [p.resolve() for p in
                                      (a.calibration, a.development, a.benign_eval)]
    inputs = [cal_path, dev_path, benign_path]
    output = a.output.resolve()
    if len(set(inputs)) != 3:
        raise ValueError("Calibration, development and benign evaluation must be separate.")
    if any("testing" in [s.lower() for s in p.parts] for p in inputs):
        raise ValueError("Testing is reserved.")
    if any(output == p or p in output.parents for p in inputs):
        raise ValueError("Output must be separate from input folders.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Output already exists and is not empty: {output}. Use --output.")
    # Validate all inputs before creating output.
    data = {}
    for size in a.sizes:
        cal = read_features(cal_path, size)
        dev = read_development(dev_path, size)
        benign = read_features(benign_path, size)
        y = np.concatenate([dev.label_10.to_numpy(int), np.zeros(len(benign), dtype=int)])
        if min(np.sum(y == 0), np.sum(y == 1)) < 2:
            raise ValueError(f"{size:g}s: need at least two known epochs in each class.")
        data[size] = (cal, dev, benign, y)
    output.mkdir(parents=True, exist_ok=True)
    config = dict(status="running", calibration=str(cal_path), development=str(dev_path),
                  benign_evaluation=str(benign_path), sizes=a.sizes, features=FEATURES,
                  modes=["exact", "sketch"], groups=["benign", "attack", "combined"],
                  label="label_10", unknown_policy="exclude label -1",
                  histogram="baseline total variation distance from mean calibration histogram",
                  mi_estimator="empirical discrete MI in bits, approximate equal-frequency bins; ties preserved",
                  mi_bins=a.bins, binning_scope="fit separately within each group; relevance uses combined bins",
                  nmi="2*I(X;Y)/(H(X)+H(Y)); undefined if both entropies zero",
                  relevance="I(X;label) in bits and I(X;label)/H(label)",
                  constant_policy="Pearson and Spearman undefined for constant features; NA not zero",
                  corr_threshold=a.corr_threshold, nmi_threshold=a.nmi_threshold,
                  thresholds_policy="exploratory flags only; no automatic removal",
                  plots=not a.no_plots,
                  numpy_version=np.__version__, pandas_version=pd.__version__,
                  matplotlib_version=matplotlib.__version__)
    manifest = output / "run_config.json"
    manifest.write_text(json.dumps(config, indent=2), encoding="utf-8")
    pairs, stats, relevance, group_counts = [], [], [], []
    for size, (cal, dev, benign, y) in data.items():
        profile = hist_profile(cal).mean(axis=0)
        pd.DataFrame({"bin": [f"hist{i}" for i in range(12)],
                      "benign_mean_share": profile}).to_csv(
                          output / f"histogram_profile_{size:g}s.csv", index=False)
        known = y != -1
        print(f"\n{size:g}s: calibration={len(cal)}, benign={np.sum(y==0)}, "
              f"attack={np.sum(y==1)}, excluded unknown={np.sum(~known)}", flush=True)
        for mode in ("exact", "sketch"):
            x = np.concatenate([matrix(dev, mode, profile), matrix(benign, mode, profile)])
            for group, mask in (("benign", y == 0), ("attack", y == 1), ("combined", known)):
                folder = output / f"{size:g}s" / mode / group
                folder.mkdir(parents=True)
                sub = x[mask]
                n = len(sub)
                meta = dict(epoch=size, mode=mode, group=group, n_epochs=n)
                group_counts.append(dict(**meta, attack_epochs=int(np.sum(y[mask]==1)),
                                         benign_epochs=int(np.sum(y[mask]==0))))
                df = pd.DataFrame(sub, columns=FEATURES)
                # Rank with average ties; Pearson on ranks equals Spearman.
                pearson = df.corr(method="pearson")
                spearman = df.rank(method="average").corr(method="pearson")
                constant = df.nunique().to_numpy() == 1
                for c in (pearson, spearman):
                    c.iloc[constant, :] = np.nan
                    c.iloc[:, constant] = np.nan
                z, h, raw, nmi = mi_matrices(sub, a.bins)
                tables = {"pearson": pearson, "spearman": spearman,
                          "mutual_information_bits": pd.DataFrame(raw, index=FEATURES, columns=FEATURES),
                          "normalized_mutual_information": pd.DataFrame(nmi, index=FEATURES, columns=FEATURES)}
                for name, table in tables.items():
                    table.to_csv(folder / f"{name}.csv", index_label="feature")
                    if not a.no_plots and name != "mutual_information_bits":
                        title = name.replace("_", " ").title()
                        heatmap(table, folder / f"{name}.png",
                                f"{title} | {size:g}s | {mode} | {group} | n={n}",
                                name in ("pearson", "spearman"))
                for i, f in enumerate(FEATURES):
                    stats.append(dict(**meta, feature=f, unique_values=int(df[f].nunique()),
                                      constant=bool(constant[i]), min=float(sub[:,i].min()),
                                      max=float(sub[:,i].max()), mean=float(sub[:,i].mean()),
                                      std=float(sub[:,i].std()), occupied_mi_bins=len(np.unique(z[i])),
                                      binned_entropy_bits=h[i]))
                    if group == "combined":
                        target = y[mask]
                        hy = entropy(target)
                        v = mi(z[i], target)
                        relevance.append(dict(epoch=size, mode=mode, feature=f, n_epochs=n,
                                              mi_bits=v, label_entropy_bits=hy,
                                              fraction_label_entropy=np.clip(v/hy, 0, 1),
                                              occupied_mi_bins=len(np.unique(z[i]))))
                    for j in range(i+1, len(FEATURES)):
                        p, s, m = pearson.iat[i,j], spearman.iat[i,j], nmi[i,j]
                        strong_p = bool(np.isfinite(p) and abs(p) >= a.corr_threshold)
                        strong_s = bool(np.isfinite(s) and abs(s) >= a.corr_threshold)
                        strong_m = bool(np.isfinite(m) and m >= a.nmi_threshold)
                        pairs.append(dict(**meta, feature_1=f, feature_2=FEATURES[j],
                                          pearson=p, spearman=s, mi_bits=raw[i,j], nmi=m,
                                          strong_pearson=strong_p, strong_spearman=strong_s,
                                          strong_nmi=strong_m,
                                          candidate=strong_p or strong_s or strong_m))
                print(f"  {mode:6} / {group:8}: {n} epochs, "
                      f"{constant.sum()} constant features", flush=True)
    pair_df = pd.DataFrame(pairs)
    pair_df.to_csv(output / "all_feature_pairs.csv", index=False)
    candidates = pair_df[pair_df.candidate].copy()
    candidates["max_abs_correlation"] = candidates[["pearson","spearman"]].abs().max(axis=1)
    candidates.sort_values(["epoch","mode","group","max_abs_correlation","nmi"],
                           ascending=[True,True,True,False,False]).to_csv(
                               output / "redundancy_candidates.csv", index=False)
    pd.DataFrame(stats).to_csv(output / "feature_statistics.csv", index=False)
    pd.DataFrame(group_counts).to_csv(output / "group_counts.csv", index=False)
    pd.DataFrame(relevance).sort_values(["epoch","mode","mi_bits"],
                                      ascending=[True,True,False]).to_csv(
                                          output / "feature_label_mi.csv", index=False)
    config.update(status="complete", analysis_groups=len(group_counts),
                  pair_rows=len(pairs), candidate_rows=len(candidates),
                  relevance_rows=len(relevance))
    manifest.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nSaved {len(group_counts)} analysis groups, {len(pairs)} feature-pair rows, "
          f"{len(candidates)} candidate rows and {len(relevance)} relevance rows.")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
