"""From dns_amp/5.5.redudancy/redundancy_analysis.py at f0604fb."""
import numpy as np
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
