"""Binary decision accounting and untied cross-group pair comparisons."""
from itertools import combinations
import numpy as np


def decompose(calls, names=None, *, individual=False):
    """Partition the probability of disagreement between distinct grid cells.

    Provide 0/1 calls of shape (reader, factor1, ..., factorD). Each axis
    is one factor. To treat preprocessing as one factor reshape its axes
    before calling this function. Every combination has equal weight.
    Shares divide the mean contributions by the mean disagreement.
    When calls never differ, contributions are zero and shares are undefined.
    """
    y = np.asarray(calls)
    if y.ndim < 2 or not y.size or not np.isin(y, [0,1]).all():
        raise ValueError("Supply a nonempty complete grid of binary decisions.")
    d = y.ndim - 1
    names = list(names) if names is not None else [f"factor_{i+1}" for i in range(d)]
    if len(names) != d or not all(isinstance(n,str) and n for n in names) or len(set(names))!=d:
        raise ValueError("Supply a unique nonempty name for each factor.")
    active = tuple(i for i,s in enumerate(y.shape[1:]) if s > 1)
    if not active:
        raise ValueError("At least two measurement settings are required.")
    if len(active) > 12:
        raise ValueError("Collapse or select factors explicitly before the exponential expansion.")
    n = len(y)
    x = y.astype(float)
    k = x.size // n
    q = x.reshape(n,k).mean(1)
    scale = 2*k/(k-1)
    exact = scale*q*(1-q)
    parts = np.zeros((n,d))
    interactions = []
    for r in range(1,len(active)+1):
        for u in combinations(active,r):
            ignore = tuple(j+1 for j in active if j not in u)
            v = x.mean(axis=ignore,keepdims=True) if ignore else x
            for j in u:
                v = v - v.mean(axis=j+1, keepdims=True)
            f = scale*(v.reshape(n,-1)**2).mean(axis=1)
            parts[:,list(u)] += f[:,None]/r
            interactions.append({"factors":[names[j] for j in u],
                                 "disagreement":float(f.mean())})
    if not np.allclose(parts.sum(1), exact, atol=2e-12, rtol=2e-12):
        raise ArithmeticError("Disagreement did not close for each reader.")
    total = float(exact.mean())
    result = {"readers":n, "settings":k, "disagreement":total,
              "contributions":dict(zip(names,parts.mean(0).tolist())),
              "shares":dict(zip(names,(parts.mean(0)/total).tolist() if total else [None]*d)),
              "interactions":interactions}
    if individual:
        result["by_reader"] = {"positive_fraction":q.tolist(), "disagreement":exact.tolist(),
                               "contributions":dict(zip(names,parts.T.tolist()))}
    return result


def pairs(scores, labels, *, lower=True, ties="raise"):
    """Return a 2x2 concordance table for a common set of case-control pairs.

    scores is reader x 2 controls or reader x run x 2 controls (average runs).
    Group 1 is expected to score lower by default. Ties under either control
    raise an error unless ties='exclude' is chosen. Exclusion changes the
    estimand to the same untied pairs under both controls.
    """
    v = np.asarray(scores,dtype=float)
    labels = np.asarray(labels)
    if v.ndim==3 and v.shape[1]:
        v = v.mean(1)
    if v.ndim!=2 or v.shape[1]!=2 or not np.isfinite(v).all():
        raise ValueError("Supply finite scores under two controls.")
    if labels.shape!=(len(v),) or not np.array_equal(np.unique(labels),[0,1]):
        raise ValueError("One 0/1 label per reader and both groups are required.")
    if ties not in ("raise","exclude"):
        raise ValueError("Allowed ties options are 'raise' and 'exclude'.")
    cases, others = v[labels==1],v[labels==0]
    table = np.zeros((2,2), dtype=np.int64)
    n_tied = 0
    # A row at a time bounds memory even when there are many pairs.
    for row in cases:
        valid = np.all(row != others,axis=1)
        n_tied += int((~valid).sum())
        ok = row < others[valid] if lower else row > others[valid]
        table += np.bincount(2*ok[:,0].astype(int)+ok[:,1],minlength=4).reshape(2,2)
    if n_tied and ties=="raise":
        raise ValueError("Tied scores violate Proposition 1. Use ties='exclude' for a restricted analysis.")
    n = int(table.sum())
    if n==0:
        raise ValueError("No common untied pairs remain.")
    w,g,l,c = map(int,table.ravel())
    rev = (g+l)/n
    auc_a,auc_b=(l+c)/n,(g+c)/n
    avg=(auc_a+auc_b)/2
    return dict(total_pairs=len(cases)*len(others), excluded=n_tied, pairs=n,
                table_A_rows_B_columns=table.tolist(), both_wrong=w, gains=g, losses=l,
                both_correct=c, reversal=rev, auc_A=auc_a, auc_B=auc_b, mean_auc=avg,
                P_plus_plus=c/n, P_minus_minus=w/n)


def compare_pairs(before, after):
    """Use only if both tables describe exactly the same equally weighted pairs."""
    if before["pairs"]!=after["pairs"] or before["excluded"] or after["excluded"]:
        raise ValueError("Use the same untied pairs. Align the population first.")
    gain = before["reversal"] - after["reversal"]
    delta = after["mean_auc"] - before["mean_auc"]
    return {"reversal_reduction":gain,"delta_mean_auc":delta,
            "required_auc_change":gain/2,
            "change_in_stable_error":after["P_minus_minus"]-before["P_minus_minus"],
            "stable_error_increased":after["both_wrong"]>before["both_wrong"]}
