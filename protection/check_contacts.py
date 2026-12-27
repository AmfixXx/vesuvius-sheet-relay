"""Audit an actual OBJ and its restored raster; never read optimizer decisions."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import relay
import sheet_audit as sa
import sheet_reduce as sr
import verify_obj

from . import contact_cuda as cu
from .guard import rebuilt


def extract(obj, m, v, scale):
    # Recover the *actual* UV triangulation from the emitted faces, ignoring their order.
    h, w = v.shape
    with Path(obj).open("rb") as fp:
        info, _ = relay.footer(fp)
    cells = sr.complete(v)
    dense = 32 + sr.cover(cells)
    cols = dense.shape[1]
    vertex_ids = np.empty(info["vertices"], dtype=np.int64)

    def key(face):
        i, j, k = sorted(face)
        return i * 36 + j * 6 + k

    unique = sorted({key(t) for faces in sr.FACES.values() for t in faces})
    bits = np.zeros(216, "i8")
    bits[unique] = 1 << np.arange(len(unique))
    masks = np.zeros(dense.size, "i8")
    with Path(obj).open("rb") as f:
        for i in range(0, len(vertex_ids), 16384):
            n = min(len(vertex_ids) - i, 16384)
            text = [f.readline() for _ in range(3 * n)]
            uv = (
                np.fromstring(b" ".join(x[3:] for x in text[1::3]), sep=" ").reshape(
                    n, 2
                )
                * scale
            )
            x, y = np.rint(uv).astype(np.int64).T
            vertex_ids[i : i + n] = y * w + x
        # Convert a local 3x3 stencil into A B C M N P in either parent.
        lookup = np.array([0, 3, 1, 5, 4, -1, 2, -1, -1])
        for i in range(0, info["faces"], 24576):
            n = min(info["faces"] - i, 24576)
            raw = b" ".join(f.readline()[2:] for _ in range(n)).replace(b"/", b" ")
            ids = np.fromstring(raw, dtype="i8", sep=" ").reshape(n, 3, 3)[:, :, 0]
            y, x = np.divmod(vertex_ids[ids - 1], w)
            ix = x.sum(1) // 6
            iy = y.sum(1) // 6
            dx = x - 2 * ix[:, None]
            dy = y - 2 * iy[:, None]
            bottom = (dx + dy).sum(1) > 6
            assert np.all((dx + dy).sum(1) != 6)
            parent = 2 * (iy * cols + ix) + bottom
            a = dx + 3 * dy
            a[bottom] = 8 - a[bottom]
            assert ((a >= 0) & (a <= 8)).all()
            tri = np.sort(lookup[a], axis=1)
            assert tri.min() >= 0
            flag = bits[tri @ np.array([36, 6, 1])]
            assert flag.min() > 0
            np.bitwise_or.at(masks, parent, flag)
    z = np.full(dense.size, 255, "u1")
    for code, faces in sr.FACES.items():
        flag = sum(bits[key(t)] for t in faces)
        # 7 and 47 denote the identical complete triangulation.
        z[masks == flag] = code
    z = z.reshape(dense.shape)
    z[(z == 47) & (dense == 47) & (dense.sum(2) == 94)[..., None]] = 7
    assert (z != 255).all() and int(sr.COUNT[z].sum()) == info["faces"]
    sa.audit_domain(z, cells, np.zeros_like(cells))
    return z, dense


def broad(m, dense, moving):
    # A separate broad phase. Build the tree on simplified parents, visit
    # every source parent. Bound each box with a Euclidean ball, not L-infinity.
    width = m.shape[1]
    cols = dense.shape[1]
    live = np.zeros((48, 6), bool)
    for k, g in sr.FACES.items():
        if g:
            live[k, np.unique(g)] = True

    def box(ids):
        a = sr.six(ids, width, cols)
        sel = live[dense.ravel()[ids]]
        b = np.where(sel, a, a[np.arange(len(ids)), sel.argmax(1), None])
        points = m.reshape(-1, 3)[b]
        l = points.min(1).astype("d")
        h = points.max(1).astype("d")
        return l, h, (l + h) / 2, np.linalg.norm(h - l, axis=1) / 2

    ii = np.flatnonzero(moving)
    if not len(ii):
        return
    lo, hi, c, r = box(ii)
    power = np.frexp(r)[1]
    forest = []
    for p in np.unique(power):
        q = np.flatnonzero(power == p)
        forest.append((q, cKDTree(c[q]), r[q].max()))
    buffered = []
    n = 0
    for ids in sr.batches(dense != 32, 4096):
        l, h, mid, rad = box(ids)
        for group, tree, limit in forest:
            hits = tree.query_ball_point(mid, rad + limit + 1.0e-7, return_sorted=True)
            sizes = np.fromiter(map(len, hits), int, count=len(ids))
            if not sizes.any():
                continue
            u = np.repeat(np.arange(len(ids)), sizes)
            v0 = group[np.concatenate(hits).astype(int)]
            keep = ~moving.ravel()[ids[u]] | (ids[u] <= ii[v0])
            keep &= (lo[v0] <= h[u]).all(1) & (hi[v0] >= l[u]).all(1)
            if keep.any():
                pairs = np.stack((ids[u[keep]], ii[v0[keep]]), axis=1).astype("i4")
                buffered.append(pairs)
                n += len(pairs)
            if n > 100000:
                yield np.concatenate(buffered)
                n = 0
                buffered = []
    if n:
        yield np.concatenate(buffered)


def audit(source, obj, restored, tol, resources, zero_missing=False):
    v0 = verify_obj.verify(source, obj, restored, tol, zero_missing)
    m, v, scale = verify_obj.read(source, zero_missing)
    m2, valid2, _ = verify_obj.read(restored)
    z, dense = extract(obj, m, v, scale)
    assert np.array_equal(rebuilt(m, z)[valid2], m2[valid2])
    moving = sr.COUNT[z] < sr.COUNT[dense]
    assert (dense[moving] == 47).all()
    for i in sr.batches((dense != 32) & ~moving):
        a = sr.six(i, m.shape[1], dense.shape[1])
        ids = np.nonzero(np.arange(4)[None, :] < sr.COUNT[dense.ravel()[i], None])
        tri = a[ids[0][:, None], sr.TRI[dense.ravel()[i[ids[0]]], ids[1]]]
        assert np.array_equal(m.reshape(-1, 3)[tri], m2.reshape(-1, 3)[tri])
    original = cu.Filter(resources, m)
    back = cu.Filter(resources, m2)
    dd = cu.device(dense)
    ss = cu.device(z)
    observed = 0
    for pairs in broad(m, dense, moving):
        q = cu.device(pairs)
        observed += len(pairs)
        assert not original(dd, q).any(), "possible contact in original"
        assert not original(ss, q).any(), "possible contact in OBJ"
        assert not back(dd, q).any(), "possible contact on restored grid"
    return z, dict(**v0, pairs=observed, moving=int(moving.sum()))
