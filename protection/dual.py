"""Additional uniform diagonal for *restored* grids. OBJ keeps its original split.
Experimental. No mixed diagonal, continuous motion or warning-list guarantee.
"""

import time
from pathlib import Path

import numpy as np

from . import guard
from .guard import Spatial, cu, refine, require, sa, so, sr


def incident(mask, dense):
    active = np.zeros_like(dense, dtype=bool)
    for ids, who in sr.triangles(dense, mask.shape[1]):
        active.ravel()[who[mask.ravel()[ids].any(1)]] = True
    return active


def implicated(space, mesh, active, dense, resources):
    """Only mark vertices belonging to an actual bit in the conservative pair mask."""
    engine = cu.Filter(resources, mesh)
    dd = cu.device(dense)
    marked = np.zeros(mesh.shape[:2], bool)
    tests = found = 0
    for pairs in space.pairs(active):
        tests += len(pairs)
        h = engine(dd, cu.device(pairs))
        sel = np.flatnonzero(h)
        if not len(sel):
            continue
        row, bits = np.nonzero(h[sel, None] & (1 << np.arange(16)))
        found += len(row)
        for side, slot in enumerate((bits // 4, bits % 4)):
            ids = pairs[sel[row], side]
            code = dense.ravel()[ids]
            assert (slot < sr.COUNT[code]).all()
            vv = sr.six(ids, mesh.shape[1], dense.shape[1])
            ix = vv[np.arange(len(ids))[:, None], sr.TRI[code, slot]]
            assert ix.min() >= 0 and ix.max() < mesh.shape[0] * mesh.shape[1]
            marked.ravel()[ix.ravel()] = True
    return marked, [tests, found]


def reverse(m, back, cells, resources):
    # Rebuild BOTH indices: forward source parent bounds need not contain
    # a restored vertex in mirrored coordinates, even on an odd grid.
    dense = 32 + sr.cover(cells[:, ::-1])
    moved = (m != back).any(2)[:, ::-1]
    active = incident(moved, dense)
    if not active.any():
        return np.zeros_like(moved), [[0, 0], [0, 0]]
    keep = np.zeros_like(moved)
    history = []
    for a in (m, back):
        p = np.ascontiguousarray(a[:, ::-1])
        marked, stats = implicated(Spatial(p, dense), p, active, dense, resources)
        keep |= marked & moved
        history.append(stats)
    return keep[:, ::-1].copy(), history


def extend(m, v, z, tol, resources):
    """Start with an audited guard.protect result. Only add subdivisions."""
    require(__debug__ and z.dtype == np.uint8, "checked subdivision codes required")
    z = z.copy()
    cells = sr.complete(v)
    dense = 32 + sr.cover(cells)
    _, d2, _ = sr.metrics(m, z < 32, tol)
    src = cu.Filter(resources, m)
    space = Spatial(m, dense)
    history = []
    while True:
        t = time.perf_counter()
        before = int(sr.COUNT[z].sum())
        back = guard.rebuilt(m, z)
        keep, stats = reverse(m, back, cells, resources)
        # Re-evaluate the original split after every change, including the OBJ.
        direct, proof = guard.screen(
            space, (z < 32) & (z != 7), src, src, cu.Filter(resources, back), dense, z
        )
        nodes = incident(keep, dense)
        assert not (nodes & ((z >= 32) | (z == 7))).any()
        owners = np.union1d(direct.ravel(), np.flatnonzero(nodes))
        info = dict(
            faces=before,
            mirrored=stats,
            restore_vertices=int(keep.sum()),
            parents=int(nodes.sum()),
            forward_pairs=len(direct),
            forward=proof,
        )
        history.append(info)
        if not len(owners):
            info["seconds"] = time.perf_counter() - t
            break
        z, n = refine(z, np.column_stack([owners, owners]), d2, tol)
        assert int(sr.COUNT[z].sum()) > before
        info.update(seconds=time.perf_counter() - t, forced=n)
    audit = sa.compare(z, m, cells, np.zeros_like(cells), tol)
    require(audit["exceed"] == 0, "tolerance exceeded")
    return z, dict(history=history, maximum=audit["maximum"], faces=audit["faces"])


def pack(folder, output, tolerance, resources):
    path = Path(output)
    if path.exists():
        raise FileExistsError(path)
    m, v, scale = so.read_grid(folder)
    z, first = guard.protect(m, v, tolerance, resources)
    zz, second = extend(m, v, z, tolerance, resources)
    data = guard.emit(path, m, v, scale, zz, tolerance)
    return dict(first=first, second=second, file=data)
