"""Candidate pairs including self-pairs, in one indexed UV grid."""

import numpy as np
from scipy.spatial import cKDTree

import sheet_reduce as sr

active = np.zeros((48, 6), bool)
for i, t in sr.FACES.items():
    if t:
        active[i, np.array(t).ravel()] = True


def bbox(p, ids):
    ix = sr.six(ids, p["width"], p["cols"])
    act = active[p["z"][ids]]
    first = np.argmax(act, axis=1)
    ix = np.where(act, ix, ix[np.arange(len(ids)), first, None])
    assert ix.min() >= 0 and ix.max() < len(p["m"])
    xyz = p["m"][ix]
    assert np.isfinite(xyz).all() and (xyz != -1).all()
    lo = xyz.min(1).astype("d")
    hi = xyz.max(1).astype("d")
    return lo, hi, (lo + hi) / 2, ((hi - lo) / 2).max(1)


class Spatial:
    # Each box contains all dense vertices and therefore all subsequent choices.
    # Single indexed object. The first endpoint must have changed in this pass.
    def __init__(self, m, dense):
        self.p = dict(
            width=m.shape[1], cols=dense.shape[1], m=m.reshape(-1, 3), z=dense.ravel()
        )
        self.idx = np.flatnonzero(self.p["z"] != 32).astype("i4")
        lo, hi, mid, rad = bbox(self.p, self.idx)
        self.lo = lo
        self.hi = hi
        e = np.frexp(rad)[1]
        self.groups = []
        for power in np.unique(e):
            ids = np.flatnonzero(e == power)
            self.groups.append((cKDTree(mid[ids]), rad[ids].max(), ids))

    def pairs(self, changed):
        changed = changed.ravel()
        buf = []
        size = 0
        for I in sr.batches(changed, 4096):
            l, h, mid, r = bbox(self.p, I)
            for tree, R, idx in self.groups:
                hits = tree.query_ball_point(
                    mid, r=r + R + 1e-8, p=np.inf, return_sorted=True
                )
                ns = np.fromiter(map(len, hits), int, count=len(I))
                if not ns.any():
                    continue
                k = np.repeat(np.arange(len(I)), ns)
                pos = idx[np.concatenate(hits).astype(int)]
                j = self.idx[pos]
                keep = (
                    (~changed[j] | (I[k] <= j))
                    & (self.lo[pos] <= h[k]).all(1)
                    & (self.hi[pos] >= l[k]).all(1)
                )
                if keep.any():
                    arr = np.column_stack((I[k[keep]], j[keep])).astype("i4")
                    size += len(arr)
                    buf.append(arr)
                if size >= 100000:
                    yield np.concatenate(buf)
                    buf = []
                    size = 0
        if buf:
            yield np.concatenate(buf)


def refine(z, conflicts, d2, tol):
    # Start with current splits. Any infeasible mixed neighbor returns to full.
    # Existing mandatory splits, including those from rounded midpoints, persist.
    full = z < 32
    bits = np.where(full, z & 7, 0).astype("u1")
    ids = np.unique(conflicts[:, :2])
    ids = ids[full.ravel()[ids] & (z.ravel()[ids] != 7)]
    assert len(ids) > 0
    bits.ravel()[ids] = 7
    while True:
        sr.union_edges(bits)
        # Re-evaluate only changed edge sets. No other parent can change median.
        altered = full & (bits != (z & 7))
        y = z.copy()
        taken = np.flatnonzero(altered)
        b = bits.ravel()[taken]
        y.ravel()[taken] = 7
        mixed = taken[b != 7]
        if not len(mixed):
            break
        u = bits.ravel()[mixed]
        errors = np.where((u[:, None] & sr.BITS) != 0, d2[mixed], np.inf)
        index = errors.argmin(1)
        bad = errors[np.arange(len(mixed)), index] > tol * tol
        if not bad.any():
            y.ravel()[mixed] = u | (index.astype("u1") << 3)
            break
        bits.ravel()[mixed[bad]] = 7
    assert (sr.COUNT[y] >= sr.COUNT[z]).all() and int(sr.COUNT[y].sum()) > int(
        sr.COUNT[z].sum()
    )
    assert (y.ravel()[ids] == 7).all()
    return y, len(ids)
