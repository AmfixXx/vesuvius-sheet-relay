"""Contact changes for parent pairs affected by simplification, excluding shared UV topology."""

import time
from fractions import Fraction as F
from itertools import combinations

import numpy as np

import sheet_reduce as sr

from . import contact_cuda as cu


def sub(p, q):
    return tuple(x - y for x, y in zip(p, q))


def ip(p, q):
    return sum(x * y for x, y in zip(p, q))


def cp(p, q):
    a, b, c = p
    d, e, f = q
    return (b * f - c * e, c * d - a * f, a * e - b * d)


def norm(p):
    return cp(sub(p[1], p[0]), sub(p[2], p[0]))


def integer(x, y):
    v = np.concatenate((x, y), axis=0).astype("d")
    d = max(z.as_integer_ratio()[1] for z in v.flat)
    t = [tuple(int(z * d) for z in row) for row in v]
    assert np.array_equal(np.array(t, dtype="d") / d, v)
    return t[:3], t[3:]


def interval(t, d, k):
    cut = [p[k] for p, r in zip(t, d) if r == 0]
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        if d[i] * d[j] < 0:
            cut.append(F(t[i][k] * d[j] - t[j][k] * d[i], d[j] - d[i]))
    return min(cut), max(cut)


def extreme(a, b):
    # All extreme points of a bounded barycentric feasibility polytope.
    # An extreme point uses at most rank(A) linearly independent columns.
    A = [[x[i] for x in a] + [-x[i] for x in b] + [0] for i in range(3)]
    A.extend([[1, 1, 1, 0, 0, 0, 1], [0, 0, 0, 1, 1, 1, 1]])

    def eliminate(rows, n):
        B = [list(map(F, row)) for row in rows]
        r = 0
        for j in range(n):
            sel = next((k for k in range(r, len(B)) if B[k][j]), None)
            if sel is None:
                continue
            B[r], B[sel] = B[sel], B[r]
            h = B[r][j]
            B[r] = [q / h for q in B[r]]
            for l in range(len(B)):
                if l != r and B[l][j]:
                    g = B[l][j]
                    B[l] = [q - g * w for q, w in zip(B[l], B[r])]
            r += 1
        return B, r

    R, r = eliminate(A, 6)
    if any(v[-1] for v in R[r:]):
        return
    for basis in combinations(range(6), r):
        B, n = eliminate([[v[i] for i in basis] + [v[-1]] for v in R[:r]], r)
        if n < r or any(v[-1] < 0 for v in B):
            continue
        yield tuple(
            sum(a[i][j] * v[-1] for i, v in zip(basis, B) if i < 3) for j in range(3)
        )


def extra(p, shared):
    if not shared:
        return True
    if len(shared) == 1:
        return p != shared[0]
    assert len(shared) == 2
    a, b = shared
    if a == b:
        return p != a
    return any(cp(sub(p, a), sub(b, a))) or ip(sub(p, a), sub(p, b)) > 0


def closed(x, y, shared):
    # 1 transverse interiors, 2 boundary point/line, 4 coplanar, 8 degenerate.
    a, b = integer(x, y)
    common = [a[i] for i in shared]
    u, v = norm(a), norm(b)
    da = [ip(sub(t, b[0]), v) for t in a]
    db = [ip(sub(t, a[0]), u) for t in b]
    if min(da) > 0 or max(da) < 0 or min(db) > 0 or max(db) < 0:
        return 0
    d = cp(u, v)
    if any(d):
        if len(common) >= 2:
            return 0
        k = max(range(3), key=lambda j: abs(d[j]))
        l, r = interval(a, da, k)
        m, n = interval(b, db, k)
        lo, hi = max(l, m), min(r, n)
        if lo > hi or (lo == hi and common and lo == common[0][k]):
            return 0
        return 1 if lo < hi and min(da) < 0 < max(da) and min(db) < 0 < max(db) else 2
    kind = 4 if any(u) and any(v) else 8
    if kind == 4 and len(common) == 2:
        # Project onto the normal of the shared edge, within the plane.
        p, q = common
        m = next(z for z in a if z not in common)
        n = next(z for z in b if z not in common)
        return 4 if ip(cp(sub(q, p), sub(m, p)), cp(sub(q, p), sub(n, p))) > 0 else 0
    return kind if any(extra(t, common) for t in extreme(a, b)) else 0


def exact(p, codes, pairs, mask):
    # A set bit only requests an exact predicate, never establishes contact.
    keep = np.flatnonzero(mask)
    out = np.zeros(len(pairs), "u1")
    if not len(keep):
        return out
    I, J = pairs[keep].T
    A = sr.six(I, p["width"], p["cols"])
    B = sr.six(J, p["width"], p["cols"])
    z = codes.ravel()
    pos = p["m"]
    for u, v in np.ndindex(4, 4):
        rows = np.flatnonzero(mask[keep] & (1 << (4 * u + v)))
        if not len(rows):
            continue
        assert (sr.COUNT[z[I[rows]]] > u).all() and (sr.COUNT[z[J[rows]]] > v).all()
        a = A[rows[:, None], sr.TRI[z[I[rows]], u]]
        b = B[rows[:, None], sr.TRI[z[J[rows]], v]]
        common = (a[:, :, None] == b[:, None, :]).any(2)
        for k, x, y, shared in zip(keep[rows], pos[a], pos[b], common, strict=True):
            out[k] |= closed(x, y, np.flatnonzero(shared))
    return out


def scan(filt, space, dense, z, changed):
    flags = []
    boxes = 0
    selected = 0
    gpu = 0.0
    cpu = 0.0
    z0 = cu.device(dense)
    z1 = cu.device(z)
    for pairs in space.pairs(changed):
        boxes += len(pairs)
        t = time.monotonic()
        q = cu.device(pairs)
        a = filt(z0, q)
        b = filt(z1, q)
        gpu += time.monotonic() - t
        t = time.monotonic()
        selected += int(((a | b) > 0).sum())
        before = exact(space.p, dense, pairs, a)
        after = exact(space.p, z, pairs, b)
        which = (before | after) > 0
        if which.any():
            rows = np.column_stack(
                (np.sort(pairs[which], axis=1), before[which], after[which])
            )
            flags.append(rows)
        cpu += time.monotonic() - t
    table = np.concatenate(flags) if flags else np.empty((0, 4), "i4")
    assert len(np.unique(table[:, :2], axis=0)) == len(table)
    return table, dict(boxes=boxes, exact=selected, device_s=gpu, narrow_s=cpu)
