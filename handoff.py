"""Sheet Relay 1.1. Make a checked delivery or a sidecar for one trusted, unchanged Relay export."""

import argparse
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np

import relay
import verify_obj
from protection import companion as cp
from protection import receive as rx
from protection.companion import require
from protection.crossings import census, differences, participants


def source_data(folder):
    require(
        not (folder / "mask.tif").exists(),
        "resolve mask.tif into -1 triplets before using this tool",
    )
    m, v, scale = relay.so.read_grid(folder)
    require(
        min(v.shape) >= 2 and m.size < 2**31 and m.dtype == np.dtype("<f4"),
        "expected a little-endian float32 raster with <2^31 scalars",
    )
    require(
        np.array_equal(v, rx.valid(m)) and np.all(m[v] < 2**24), "invalid coordinates"
    )
    require(
        np.all(np.isfinite(m)) and np.all(m[~v] == -1),
        "use finite coordinates and complete -1 triplets for missing vertices",
    )
    cells = relay.sr.complete(v)
    require(cells.any(), "no complete cells")
    return m, scale.tolist(), relay.vertices(cells)


def gpu():
    # Keep CPU-only sidecar creation and receipt independent of CUDA packages.
    from protection import contact_cuda

    return contact_cuda.load()


def verify_base(folder, obj, work, tol):
    m, scale, own = source_data(folder)
    old = work / "restored"
    relay.restore(obj, old)
    report = verify_obj.verify(folder, obj, old, tol)
    x, meta = rx.read(old)
    require(
        np.array_equal(rx.valid(x), own) and meta["scale"] == scale,
        "incompatible restored grid",
    )
    return m, scale, x, old, report


def mesh_contacts(m, scale, obj, resources):
    """Measure changes using actual emitted faces, including pairs within one parent."""
    from protection import changes, check_contacts, contact_cuda, contacts

    sr = relay.sr
    codes, dense = check_contacts.extract(obj, m, rx.valid(m), np.array(scale))
    changed = sr.COUNT[codes] < sr.COUNT[dense]
    table = np.empty((0, 4), "i4")
    if changed.any():
        table, _ = changes.scan(
            contact_cuda.Filter(resources, m),
            contacts.Spatial(m, dense),
            dense,
            codes,
            changed,
        )
    a, b = table[:, 2:].T
    return dict(
        added=int(((a == 0) & (b != 0)).sum()),
        lost=int(((a != 0) & (b == 0)).sum()),
        retyped=int(((a != 0) & (b != 0) & (a != b)).sum()),
        same_exposed=int(((a != 0) & (a == b)).sum()),
    )


def make_delivery(dest, volume, kind, m, scale, data, y, work, base=None, old=None):
    """Publish only after a trial readback. The manifest digest must travel separately."""
    stage = work / "ready"
    stage.mkdir()
    files = {}
    tasks = {
        "relay": ["viewer", "dense", "both"],
        "patch": ["dense"],
        "lossless": ["dense"],
        "same": ["dense"],
        "list": ["list"],
    }[kind]
    package = stage / ("payload.zip" if kind != "same" else "unchanged")
    if kind == "relay":
        files["mesh.obj"] = rx.sha(data)
        with zipfile.ZipFile(
            package, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as z:
            info = zipfile.ZipInfo("mesh.obj", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.file_size = data.stat().st_size
            with data.open("rb") as f, z.open(info, "w") as member:
                shutil.copyfileobj(f, member)
    else:
        with package.open("xb") as f:
            f.write(data)
    doc = dict(
        format="sheet-relay-delivery-v1",
        volume=volume,
        source=rx.sig(m),
        scale=scale,
        shape=list(m.shape),
        output=rx.sig(y) if y is not None else None,
        kind=kind,
        tasks=tasks,
        files=files,
        name=package.name,
        sha=rx.sha(package),
        bytes=package.stat().st_size,
    )
    if base is not None:
        doc.update(base_obj=rx.sha(base), base_xyz=rx.sig(rx.read(old)[0]))
    manifest = stage / "manifest.json"
    with manifest.open("x", encoding="utf8", newline="\n") as f:
        json.dump(doc, f, indent=1, allow_nan=False)
    pin = rx.sha(manifest)
    rx.accept(manifest, package, work / "trial", tasks[-1], pin, base, old)
    receipt = dict(
        expected=pin,
        volume=volume,
        tasks=tasks,
        kind=kind,
        payload_bytes=doc["bytes"],
        manifest_bytes=manifest.stat().st_size,
    )
    rx.finish(stage, dest)
    return receipt


def prepare(a, work):
    m, scale, x, old, report = verify_base(a.source, a.obj, work, a.tolerance)
    info = {"geometry": report, "mode": a.mode}
    y = x.copy()
    kind = "patch"
    if a.mode == "lossless":
        kind = "lossless"
        y = m.copy()
    else:
        ref = census(a.selfcross, work, "source", m)
        if a.mode == "list":
            data = cp.indexes(rx.sha(a.obj), x, cp.sig(m), ref)
            info["delivery"] = make_delivery(
                a.dest, a.volume, "list", m, scale, data, None, work, a.obj, old
            )
            return info
        current = census(a.selfcross, work, "base", x)
        info["before"] = differences(ref, current, m, x)
        if info["before"]["ok"]:
            kind = "same"
        else:
            # One union of source and copy, then a fresh whole-grid check.
            mask = participants(ref, m) | participants(current, m)
            y[mask] = m[mask]
            actual = census(a.selfcross, work, "union", y)
            info["after"] = differences(ref, actual, m, y)
            require(
                info["after"]["ok"],
                "one-pass correction is insufficient. Use the original or request --mode lossless",
            )
    data = b"" if kind == "same" else cp.correction(rx.sha(a.obj), x, y, cp.sig(m))
    info["changed_nodes"] = int((x != y).any(2).sum())
    info["delivery"] = make_delivery(
        a.dest, a.volume, kind, m, scale, data, y, work, a.obj, old
    )
    return info


def guarded(a, work):
    from threadpoolctl import threadpool_limits

    resources = gpu()
    from protection import check_contacts, dual

    obj = work / "protected.obj"
    with threadpool_limits(1):
        source_data(a.source)
        plan = dual.pack(a.source, obj, a.tolerance, resources)
        old = work / "restored"
        relay.restore(obj, old)
        _, geometry = check_contacts.audit(a.source, obj, old, a.tolerance, resources)
        m, scale, own = source_data(a.source)
        x, meta = rx.read(old)
        require(
            np.array_equal(rx.valid(x), own) and meta["scale"] == scale,
            "restoration mismatch",
        )
        ref = census(a.selfcross, work, "source", m)
        after = census(a.selfcross, work, "protected", x)
        check = differences(ref, after, m, x)
        require(check["ok"], "restored contacts differ. Keep the original")
        receipt = make_delivery(a.dest, a.volume, "relay", m, scale, obj, x, work)
    return dict(
        geometry=geometry,
        dense=check,
        delivery=receipt,
        ordinary_faces=plan["first"]["base"],
        protected_faces=plan["second"]["faces"],
    )


def compare(a, work):
    m, scale, x, _, geometry = verify_base(a.source, a.obj, work, a.tolerance)
    ref = census(a.selfcross, work, "source", m)
    actual = census(a.selfcross, work, "restored", x)
    report = dict(
        geometry=geometry,
        dense=differences(ref, actual, m, x),
        unsupported=int((rx.valid(m) & ~rx.valid(x)).sum()),
    )
    if a.mesh_contacts:
        report["obj"] = mesh_contacts(m, scale, a.obj, gpu())
    return report


def run(a):
    require(__debug__, "run without -O")
    if a.command == "receive":
        manifest = a.bundle / "manifest.json"
        require(rx.sha(manifest) == a.expected, "wrong case or changed manifest")
        meta = rx.load(manifest)
        require(meta["name"] in ("payload.zip", "unchanged"), "unknown payload")
        require(meta["volume"] == a.volume, "wrong volume label")
        if getattr(a, "exact", False):
            require(
                a.task == "dense" and meta["kind"] == "lossless",
                "a lossless XYZ delivery is required",
            )
        return rx.accept(
            manifest, a.bundle / meta["name"], a.dest, a.task, a.expected, a.obj, a.copy
        )
    require(np.isfinite(a.tolerance) and 0 <= a.tolerance <= 1e9, "invalid tolerance")
    if a.command == "prepare" and a.mode != "lossless":
        require(a.selfcross is not None, "supply --selfcross or choose --mode lossless")
    parent = None
    if a.command != "compare":
        require(a.volume.strip(), "empty volume label")
        require(
            not a.dest.exists() and not a.dest.is_symlink() and a.dest.parent.is_dir(),
            "choose a new destination with an existing parent",
        )
        require(
            not a.dest.resolve().is_relative_to(a.source.resolve()),
            "destination in source",
        )
        parent = a.dest.parent.resolve()
    with tempfile.TemporaryDirectory(dir=parent, prefix="relay-") as name:
        return {"prepare": prepare, "export": guarded, "compare": compare}[a.command](
            a, Path(name)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd, desc in [
        ("export", "create a new contact-protected OBJ delivery (CUDA)"),
        ("prepare", "check or update a dense copy of an existing Relay OBJ"),
        ("compare", "measure restoration against the source"),
    ]:
        p = sub.add_parser(cmd, help=desc)
        p.add_argument("source", type=Path)
        if cmd != "export":
            p.add_argument("obj", type=Path)
        if cmd != "compare":
            p.add_argument("dest", type=Path)
            p.add_argument("--volume", required=True, help="agreed scan identifier")
        p.add_argument(
            "--selfcross",
            type=Path,
            required=cmd != "prepare",
            help="path to Windcheck v0.3.2 selfcross executable",
        )
        p.add_argument("--tolerance", type=float, default=0.5)
        if cmd == "prepare":
            p.add_argument(
                "--mode", choices=["union", "lossless", "list"], default="union"
            )
        if cmd == "compare":
            p.add_argument(
                "--mesh-contacts",
                action="store_true",
                help="also audit OBJ contact changes (CUDA)",
            )
    p = sub.add_parser("receive", help="verify a trusted delivery offline (CPU only)")
    p.add_argument("bundle", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("task", choices=["dense", "viewer", "both", "list"])
    p.add_argument(
        "--expected", required=True, help="separately trusted SHA-256 of manifest.json"
    )
    p.add_argument("--volume", required=True)
    p.add_argument(
        "--exact", action="store_true", help="require a lossless XYZ delivery"
    )
    for k in ("obj", "copy"):
        p.add_argument("--" + k, type=Path)
    try:
        result = run(parser.parse_args())
        print(json.dumps(result, indent=2, allow_nan=False))
    except (
        AssertionError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RuntimeError,
        ImportError,
        OSError,
        zipfile.BadZipFile,
        subprocess.CalledProcessError,
    ) as exc:
        parser.error(str(exc) or "geometry check failed. Keep the source")


if __name__ == "__main__":
    main()
