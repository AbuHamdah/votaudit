"""Crossed variance components for repeated measurements under two controls.

Arrays use reader, run, control order. Replicate 0 is always the original fit.
No reader-specific data are retained by the public summary.
"""
from functools import lru_cache
from itertools import combinations
import numpy as np

COMPONENTS = ("P", "H", "T", "E")


@lru_cache(maxsize=16)
def _design(k):
    m = np.array([[2*k, k, 2, 1], [0, k, 0, 1], [0, 0, 2, 1], [0, 0, 0, 1]], float)
    subsets = []
    for size in (3, 2, 1):
        for active in combinations(range(4), size):
            a = m[:, active]
            subsets.append((list(active), a.T, np.linalg.pinv(a).T))
    return np.linalg.inv(m).T, subsets


def _nnls(s, k):
    """Full projection in mean-square space. Enumerate all faces on the boundary."""
    inverse, subsets = _design(k)
    raw = s @ inverse
    negative = np.any(raw < 0, axis=1)
    fit = raw.copy()
    if not negative.any():
        return raw, fit
    obs = s[negative]
    out = np.zeros_like(obs)
    best = np.sum(obs**2, axis=1)
    for ix, mt, pinv in subsets:
        trial = obs @ pinv
        loss = np.sum((trial @ mt - obs)**2, axis=1)
        update = (loss < best) & np.all(trial >= 0, axis=1)
        out[update] = 0
        out[np.ix_(update, ix)] = trial[update]
        best[update] = loss[update]
    fit[negative] = out
    return raw, fit


def _ratio(x, y):
    # Zero signal with no persistent error and positive run error has limit zero.
    return np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y > 0)


def _counts(signal, persistent, error, target):
    """Smallest positive integer meeting target, or positive infinity."""
    signal, persistent, error = np.broadcast_arrays(signal, persistent, error)
    gap = signal * ((1 - target) / target) - persistent
    tol = 16*np.finfo(float).eps * (signal + persistent)
    result = np.full(signal.shape, np.inf)
    result[(signal > 0) & (error == 0) & (gap >= -tol)] = 1
    positive = (signal > 0) & (gap > tol) & (error > 0)
    v = error[positive] / gap[positive]
    result[positive] = np.maximum(1, np.ceil(v - 32*np.finfo(float).eps*np.maximum(1, v)))
    return result


def _weights(n, draws, rng):
    if not draws:
        return np.ones((1, n))
    order = rng.integers(0, n, size=(draws, n))
    order += np.arange(draws)[:, None] * n
    freq = np.bincount(order.ravel(), minlength=draws*n).reshape(draws, n)
    return np.vstack((np.ones(n), freq))


def _prepare(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or min(x.shape[:2]) < 2 or x.shape[2] != 2:
        raise ValueError("Use a complete array of shape (readers >= 2, runs >= 2, 2 controls).")
    if not np.isfinite(x).all():
        raise ValueError("Resolve missing or infinite cells before fitting.")
    x = x - x.mean(axis=0, keepdims=True)
    if not np.any(x):
        raise ValueError("No between-reader variation.")
    return x


def _fits(x, draws, rng, full=True):
    """All study estimates in one batch, using a common resample for every column."""
    n, k, _ = x.shape
    if k == 2:
        l = .5 * np.array([[1,1,1,1], [1,-1,1,-1], [1,1,-1,-1], [1,-1,-1,1]])
        z = x.reshape(n, 4) @ l.T
    else:
        # Normalised Helmert contrasts, including a constant first row.
        h = np.ones((k, k)) / np.sqrt(k)
        for j in range(1, k):
            h[j, :j] = 1 / np.sqrt(j*(j+1))
            h[j, j] = -j / np.sqrt(j*(j+1))
            h[j, j+1:] = 0
        u = (x[:, :, 0]+x[:, :, 1]) @ h.T / np.sqrt(2)
        v = (x[:, :, 0]-x[:, :, 1]) @ h.T / np.sqrt(2)
        z = np.column_stack((u[:, 0], v[:, 0], u[:, 1:], v[:, 1:]))
    fixed = {"A": x[:, :, 0]}
    if full:
        fixed.update(B=x[:, :, 1], mean=x.mean(axis=2))
    # Mean variance across runs and variance of the mean suffice for a fixed target.
    design = [z]
    for y in fixed.values():
        design.extend((y, y.mean(axis=1, keepdims=True)))
    z = np.column_stack(design)
    w = _weights(n, draws, rng)
    vv = np.maximum((w @ (z*z) - (w @ z)**2/n)/(n-1), 0.)
    s = np.column_stack((vv[:, :2], vv[:, 2:k+1].mean(1), vv[:, k+1:2*k].mean(1)))
    raw, fit = _nnls(s, k)
    inputs = {}
    P, H, T, E = fit.T
    for m in (1, 2):
        inputs["random"+str(m)] = (P, H/m, T+E/m)
    for c, name in enumerate(fixed):
        j = 2*k + c*(k+1)
        diag = vv[:, j:j+k].mean(1)
        mean_var = vv[:, j+k]
        noise = np.maximum(k*(diag - mean_var)/(k-1), 0.)
        inputs["fixed"+name] = (np.maximum(diag-noise, 0.), np.zeros_like(diag), noise)
    return s, raw, fit, inputs


def _summary(a, is_count=False):
    x = np.asarray(a, dtype=float)
    d = {"estimate": float(x[0])}
    if x.size > 1:
        method = "inverted_cdf" if is_count else "linear"
        ok = ~np.isnan(x[1:])
        lo, hi = (np.quantile(x[1:][ok], [.025, .975], method=method)
                  if ok.any() else (np.nan, np.nan))
        d.update(lower=float(lo), upper=float(hi), defined=int(ok.sum()))
    return d


def audit_study(values, *, target=.80, bootstrap=10000, seed=172904, runs=(1,2,4,6,10)):
    """Estimate P, H, T, E, shares and D-study projections for two controls.

    values is a complete reader x run x control array, ordered A then B.
    The default 95% intervals resample whole readers. Set bootstrap=0 to skip.
    Returns a dictionary of raw and nonnegative estimates, projected reliability
    and minimum run counts for two random and three fixed designs.
    Positive infinity means the target is unreachable. A constant measurement
    gives no defined reliability, represented by NaN.
    """
    if not isinstance(bootstrap, (int, np.integer)) or bootstrap < 0:
        raise ValueError("bootstrap must be a nonnegative integer.")
    if not 0 < target < 1:
        raise ValueError("target must be strictly between zero and one.")
    runs = tuple(runs)
    if any(not isinstance(k, (int, np.integer)) or k < 1 for k in runs):
        raise ValueError("runs must contain positive integers.")
    x = _prepare(values)
    gen = np.random.default_rng(seed)
    chunks = []
    remaining = bootstrap
    while True:
        n = min(remaining, max(1, 2_000_000//len(x)))
        chunks.append(_fits(x, n, gen))
        remaining -= n
        if remaining == 0:
            break

    def stack(items):
        items = list(items)
        return np.concatenate([items[0]] + [v[1:] for v in items[1:]])

    s, raw, fit = (stack(batch[j] for batch in chunks) for j in range(3))
    total = fit.sum(axis=1)
    out = dict(readers=len(x), observed_runs=x.shape[1], target=float(target),
               resamples=int(bootstrap), boundary=bool(np.any(raw[0]<0)),
               boundary_resamples=int(np.sum((raw[1:]<0).any(axis=1))),
               mean_squares=s[0].tolist(), components={}, projections={})
    for col, key in enumerate(COMPONENTS):
        rel = np.divide(fit[:, col], total, out=np.full_like(total, np.nan), where=total>0)
        out["components"][key] = dict(raw=float(raw[0, col]),
                                       fitted=_summary(fit[:, col]), share=_summary(rel))
    for name in chunks[0][3]:
        a, b, c = (stack(part[3][name][j] for part in chunks) for j in range(3))
        limit = _ratio(a, a+b)
        minimum = _counts(a, b, c, target)
        none = a+b+c <= 0
        minimum[none] = np.nan
        limit[none] = np.nan
        projection = {"limit": _summary(limit), "runs": _summary(minimum, True),
                      "unreachable_resamples": int(np.isinf(minimum[1:]).sum()),
                      "reliability": {}}
        for r in runs:
            gr = _ratio(a, a+b+c/r)
            gr[none] = np.nan
            projection["reliability"][int(r)] = _summary(gr)
        out["projections"][name] = projection
    return out
