"""Preserve original triangle contacts in both a compact OBJ and its grid reconstruction."""

import hashlib
import time
from pathlib import Path

import numpy as np

import relay
import sheet_audit as sa
from relay import require, so, sr

from . import contact_cuda as cu
from .contacts import Spatial, refine


def rebuilt(m, z):
    # The only omitted lattice sites are midpoints of unsplit parent edges.
    grid = m.copy().reshape(-1, 3)
    p = m.reshape(-1, 3)
    for ids in sr.batches((z < 32) & (z != 7)):
        six = sr.six(ids, m.shape[1], z.shape[1])
        a, k = np.nonzero((z.ravel()[ids, None] & sr.BITS) == 0)
        grid[six[a, k + 3]] = p[six[a, k]] * np.float32(0.5) + p[
            six[a, (k + 1) % 3]
        ] * np.float32(0.5)
    return grid.reshape(m.shape)


def screen(space, active, original, coarse, back, dense, z):
    # Only an unresolved pair with at least one currently changed element can require action.
    owners = []
    n = 0
    counts = np.zeros(4, np.int64)
    changed = (z < 32) & (z != 7)
    d = cu.device(dense)
    s = cu.device(z)
    for rows in space.pairs(active):
        rows = rows[changed.ravel()[rows].any(1)]
        if not len(rows):
            continue
        n += len(rows)
        q = cu.device(rows)
        x = original(d, q) > 0
        y = coarse(s, q) > 0
        w = back(d, q) > 0
        hits = x | y | w
        counts += [int(b.sum()) for b in (x, y, w, hits)]
        if hits.any():
            owners.append(rows[hits])
    conflicts = np.concatenate(owners) if owners else np.empty((0, 2), "i4")
    return conflicts, dict(boxes=n, unresolved=counts.tolist())


def protect(m, v, tol, resources, mask=None):
    if not __debug__:
        raise RuntimeError("Run without -O")
    require(np.isfinite(tol) and 0 <= tol <= 1.0e9, "invalid tolerance")
    require(
        m.dtype == np.float32 and m.size < 2**31 and m.shape == (*v.shape, 3),
        "expected one float32 grid",
    )
    require(
        np.isfinite(m[v]).all() and (m[v] >= 0).all() and (m[v] < 2**24).all(),
        "invalid coordinate range",
    )
    cells = sr.complete(v)
    require(cells.any(), "no complete cells")
    dense = 32 + sr.cover(cells)
    z, plan = so.plan_for_import(m, v, tol, mask)
    _, d2, _ = sr.metrics(m, z < 32, tol)
    src = cu.Filter(resources, m)
    space = Spatial(m, dense)
    history = []
    active = (z < 32) & (z != 7)
    while True:
        t = time.perf_counter()
        before = int(sr.COUNT[z].sum())
        back = cu.Filter(resources, rebuilt(m, z))
        conflicts, stats = screen(space, active, src, src, back, dense, z)
        stats.update(
            faces=before, changed=int(active.sum()), duration=time.perf_counter() - t
        )
        history.append(stats)
        if not len(conflicts):
            break
        new, forced = refine(z, conflicts, d2, tol)
        active = z != new
        z = new
        stats["forced"] = forced
        require(int(sr.COUNT[z].sum()) > before, "non-progressing refinement")
    audit = sa.compare(z, m, cells, np.zeros_like(cells) if mask is None else mask, tol)
    require(audit["exceed"] == 0, "tolerance exceeded")
    return z, dict(
        history=history,
        maximum=audit["maximum"],
        source=audit["reference"],
        base=plan["faces"],
        faces=audit["faces"],
    )


def emit(file, m, v, scale, z, tol):
    cells = sr.complete(v)
    desc = so.write_obj(file, m, scale, z)
    with Path(file).open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    info = dict(
        shape=list(v.shape),
        scale=scale.tolist(),
        vertices=desc["vertices"],
        faces=desc["triangles"],
        cells=relay.mask_hash(cells),
        payload=digest,
        tolerance=float(tol),
    )
    info["check"] = hashlib.sha256(relay.canonical(info)).hexdigest()
    with Path(file).open("ab") as f:
        f.write(relay.MARK + relay.canonical(info) + b"\n")
    return dict(**desc, bytes_total=Path(file).stat().st_size)
