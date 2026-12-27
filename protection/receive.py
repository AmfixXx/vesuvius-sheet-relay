"""Receive one previously validated local transfer with a separately trusted manifest.
No live VC3D project or volume association. Never edit inputs. Run without -O.
"""

import hashlib
import json
import shutil
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np
import tifffile

import relay

from . import companion as cp
from .companion import require

clock = time.perf_counter


def sha(f):
    with Path(f).open("rb") as u:
        return hashlib.file_digest(u, "sha256").hexdigest()


def load(p):
    return json.loads(Path(p).read_bytes())


def valid(x):
    return np.isfinite(x).all(-1) & (x >= 0).all(-1)


def sig(x):
    return cp.sig(x).hex()


def read(p):
    x = np.stack([tifffile.imread(p / (k + ".tif")) for k in "xyz"], -1)
    require(x.dtype == np.dtype("<f4") and x.ndim == 3, "expected float32 XYZ")
    return x, load(p / "meta.json")


def bbox(x):
    pts = x[valid(x)]
    return [pts.min(0).tolist(), pts.max(0).tolist()]


def grid(p, x, scale):
    p.mkdir()
    for i, c in enumerate("xyz"):
        tifffile.imwrite(p / (c + ".tif"), x[:, :, i], metadata=None)
    a = dict(
        type="seg", format="tifxyz", uuid=str(uuid.uuid4()), scale=scale, bbox=bbox(x)
    )
    with (p / "meta.json").open("x") as f:
        json.dump(a, f, allow_nan=False)


def checkbase(obj, copy, m):
    require(sha(obj) == m["base_obj"], "different base OBJ")
    require(not (copy / "mask.tif").exists(), "unexpected mask in restored copy")
    x, meta = read(copy)
    require(list(x.shape) == m["shape"], "base dimensions differ")
    require(sig(x) == m["base_xyz"], "wrong or edited base")
    require(
        set(meta) == {"type", "format", "uuid", "scale", "bbox"}
        and meta["format"] == "tifxyz"
        and meta["type"] == "seg"
        and meta["scale"] == m["scale"]
        and meta["bbox"] == bbox(x),
        "base metadata mismatch",
    )
    return x


def finish(temp, dest):
    require(not dest.exists() and not dest.is_symlink(), "destination exists")
    temp.rename(dest)


def accept(manifest, archive, dest, task, expected, obj=None, copy=None):
    """Trusted manifest is external to the payload. Choices concern a single fixed source."""
    t0 = clock()
    require(__debug__, "do not disable checks")
    require(task in ("viewer", "dense", "both", "list"), "unknown request")
    require(sha(manifest) == expected, "wrong case or changed manifest")
    m = load(manifest)
    require(m["format"] == "sheet-relay-delivery-v1", "unknown manifest")
    require(task in m["tasks"], "no receipt for this task")
    require(
        archive.stat().st_size == m["bytes"] and sha(archive) == m["sha"],
        "incomplete or different delivery",
    )
    require(
        not dest.exists() and not dest.is_symlink() and dest.parent.is_dir(),
        "choose a new destination",
    )
    if copy:
        require(
            not dest.resolve().is_relative_to(copy.resolve()), "destination in base"
        )
    if obj:
        require(
            obj.is_file() and dest.resolve() != obj.resolve(),
            "expected standalone OBJ file",
        )
    kind = m["kind"]
    require(
        task
        in {
            "relay": ("viewer", "dense", "both"),
            "same": ("dense",),
            "patch": ("dense",),
            "lossless": ("dense",),
            "list": ("list",),
        }.get(kind, ()),
        "invalid task for payload",
    )
    scale = m["scale"]
    require(len(scale) == 2 and all(v > 0 for v in scale), "scale")
    temp = dest.parent / (".receive-" + uuid.uuid4().hex + ".partial")
    times = {"check": clock() - t0}
    t1 = clock()
    if kind in ("patch", "list", "same", "lossless"):
        require(
            copy is not None and obj is not None,
            "supply the old OBJ and unmodified dense copy",
        )
        x = checkbase(obj, copy, m)
        times["base"] = clock() - t1
        t1 = clock()
        if kind == "list":
            lists = cp.receive(
                archive.read_bytes(), m["base_obj"], x, 1, bytes.fromhex(m["source"])
            )
            require(task == "list", "a list is not a mesh")
            temp.mkdir()
            f = temp / "crossings.json"
            with f.open("x") as fp:
                json.dump({k: sorted(v) for k, v in lists.items()}, fp)
            require(
                load(f)
                == {
                    str(k): [[list(i), list(j)] for i, j in sorted(v)]
                    for k, v in lists.items()
                },
                "list write",
            )
            finish(temp, dest)
            return dict(
                task=task,
                kind=kind,
                seconds=clock() - t0,
                pairs=[len(lists[i]) for i in [0, 1]],
            )
        if kind == "same":
            require(sig(x) == m["output"], "unexpected change")
            return dict(
                task=task,
                kind=kind,
                output=sig(x),
                seconds=clock() - t0,
                times=times,
                existing=True,
            )
        y = cp.receive(
            archive.read_bytes(), m["base_obj"], x, 3, bytes.fromhex(m["source"])
        )
        require(sig(y) == m["output"], "unexpected grid")
        if kind == "lossless":
            require(sig(y) == m["source"], "lossless XYZ differs from source")
        require(
            np.array_equal(relay.sr.complete(valid(x)), relay.sr.complete(valid(y))),
            "different cells",
        )
        temp.mkdir()
        grid(temp / "grid", y, scale)
    elif kind == "relay":
        with zipfile.ZipFile(archive) as z:
            require(z.namelist() == ["mesh.obj"], "unexpected entries")
            temp.mkdir()
            with z.open("mesh.obj") as source, (temp / "mesh.obj").open("xb") as target:
                shutil.copyfileobj(source, target)
            require(sha(temp / "mesh.obj") == m["files"]["mesh.obj"], "invalid OBJ")
        times["unzip"] = clock() - t1
        t1 = clock()
        if task in ("dense", "both"):
            relay.restore(temp / "mesh.obj", temp / "grid")
    else:
        raise ValueError("unknown delivery type")
    times["restore_or_write"] = clock() - t1
    t1 = clock()
    h = None
    if task in ("dense", "both"):
        g, meta = read(temp / "grid")
        h = sig(g)
        require(
            h == m["output"] and meta["scale"] == scale and list(g.shape) == m["shape"],
            "unexpected decoded surface",
        )
        require(meta["bbox"] == bbox(g), "stale bounding box")
    finish(temp, dest)
    times["reread"] = clock() - t1
    return dict(
        task=task,
        kind=kind,
        output=h,
        seconds=clock() - t0,
        times=times,
        existing=False,
    )
