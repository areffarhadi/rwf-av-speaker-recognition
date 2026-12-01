"""Metrics of the paper (same definitions as the verification harness).
EER: one step per sorted trial, EER = (FAR+FRR)/2 at the first argmin |FAR-FRR|.
minDCF: normalised, P_target 0.01, C_miss = C_fa = 1.   ROCCH-EER: BOSARIS / pyllr.
95 % CI: bootstrap over enrollment speakers (one-way), B = 1000; the draws depend only on the trial set.
Paired p-values: two-way (enrollment and test speakers) seed-aware bootstrap, two-sided, the paper's final test."""
import hashlib
import numba
import numpy as np


def eer_sweep(scores, labels):
    s = np.asarray(scores, np.float64); l = np.asarray(labels).astype(np.int64)
    i = np.argsort(s); l = l[i]
    P = int(l.sum()); N = len(l) - P
    if P == 0 or N == 0:
        return None
    frr = np.cumsum(l == 1) / P; far = (N - np.cumsum(l == 0)) / N
    k = int(np.argmin(np.abs(far - frr)))
    return float((far[k] + frr[k]) / 2)


def min_dcf(scores, labels, p_target=0.01):
    s = np.asarray(scores, np.float64); l = np.asarray(labels).astype(np.int64)
    l = l[np.argsort(s)]
    P = int(l.sum()); N = len(l) - P
    pm = np.concatenate([[0], np.cumsum(l == 1)]) / max(1, P)
    pf = np.concatenate([[N], N - np.cumsum(l == 0)]) / max(1, N)
    return float((p_target * pm + (1 - p_target) * pf).min() / min(p_target, 1 - p_target))


def _pav_widths(y):
    v, w = [], []
    for x in y:
        v.append(float(x)); w.append(1)
        while len(v) >= 2 and v[-2] >= v[-1]:
            n = w[-2] + w[-1]
            v[-2] = v[-2] + (w[-1] / n) * (v[-1] - v[-2]); w[-2] = n
            v.pop(); w.pop()
    return w


def rocch_eer(scores, labels):
    s = np.asarray(scores, np.float64); l = np.asarray(labels).astype(np.int64)
    y = l[np.lexsort((l == 0, s))].astype(np.float64)
    Nt = int(l.sum()); Nn = len(l) - Nt
    cs = np.concatenate([[0.0], np.cumsum(y)])
    edge = np.concatenate([[0], np.cumsum(_pav_widths(y))])
    miss = cs[edge]; fa = len(l) - edge - (cs[-1] - miss)
    pm, pf = miss / Nt, fa / Nn
    eer = 0.0
    for i in range(len(pf) - 1):
        XY = np.array([[pf[i], pm[i]], [pf[i + 1], pm[i + 1]]]); d = XY[0] - XY[1]
        e = 0.0 if np.min(np.abs(d)) == 0 else 1.0 / np.linalg.solve(XY, np.ones(2)).sum()
        eer = max(eer, e)
    return float(eer)


def trialset_seed(tag, rows):
    return int(hashlib.md5((tag + "|").encode() + np.ascontiguousarray(rows).tobytes()).hexdigest()[:8], 16)


def bootstrap_counts(spk, B, seed):
    uniq, inv = np.unique(spk, return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, len(uniq), size=(B, len(uniq)))
    return np.stack([np.bincount(d, minlength=len(uniq)) for d in draws]).astype(np.float64), inv, len(uniq)


@numba.njit(parallel=True, cache=False)
def _kernel(l, a, b, two_way, C, pt):
    B, n = C.shape[0], l.shape[0]
    eer = np.empty(B); dcf = np.empty(B)
    for r in numba.prange(B):
        P = 0.0; N = 0.0
        for i in range(n):
            w = C[r, a[i]]
            if l[i] == 1:
                P += w
            else:
                N += w * C[r, b[i]] if two_way else w
        if P <= 0.0 or N <= 0.0:
            eer[r] = np.nan; dcf[r] = np.nan
            continue
        fn = 0.0; cn = 0.0; best = np.inf; be = np.nan; dm = np.inf
        for i in range(n):
            w = C[r, a[i]]
            if l[i] == 1:
                fn += w
            else:
                cn += w * C[r, b[i]] if two_way else w
            far = (N - cn) / N; frr = fn / P; d = abs(far - frr)
            if d < best:
                best = d; be = (far + frr) / 2.0
            v = pt * frr + (1.0 - pt) * far
            if v < dm:
                dm = v
        eer[r] = be; dcf[r] = min(dm, 1.0 - pt) / pt
    return eer, dcf


def boot(scores, labels, a, b, two_way, C, pt=0.01):
    """Weighted EER and minDCF of every bootstrap draw (NaN if a draw has one class only)."""
    o = np.argsort(np.asarray(scores, np.float64))
    return _kernel(np.asarray(labels)[o].astype(np.int8), np.asarray(a, np.int64)[o], np.asarray(b, np.int64)[o], bool(two_way), np.ascontiguousarray(C), pt)


def list_counts(name, n_spk, B):
    """Two-way bootstrap of the paper: one draw over all speakers of the trial list, shared by all cells and systems; plus 3 backbone seeds per draw."""
    seed = int(hashlib.md5(("phase4_twoway|" + name).encode()).hexdigest()[:8], 16)
    draws = np.random.default_rng(seed).integers(0, n_spk, size=(B, n_spk))
    C = np.stack([np.bincount(d, minlength=n_spk) for d in draws]).astype(np.float64)
    return C, np.random.default_rng(seed + 7919).integers(0, 3, size=(B, 3))


def paired_p(x, y):
    d = np.asarray(x) - np.asarray(y); d = d[np.isfinite(d)]
    return float(min(1.0, 2.0 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1))) if len(d) else float("nan")


def ci95(x):
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [float("nan")] * 2
