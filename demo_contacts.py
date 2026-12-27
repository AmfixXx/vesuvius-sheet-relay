"""Two nearby surfaces in one grid, with a tiny real crossing. No papyrus data."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

import handoff
import relay
from protection import receive as rx


def fixture(folder, width=7, peak=True):
    # A missing row separates the two patches in UV. The lower patch rises
    # through the other one at (1,1). Its height change is below the tolerance.
    y, x = np.mgrid[0:11, 0:width]
    m = np.stack((10 + x, 10 + y % 6, 20 + 0.125 * (y > 5)), axis=2).astype("<f4")
    m[5] = -1
    if peak:
        m[1, 1, 2] = 20.375
    folder.mkdir()
    for i, k in enumerate("xyz"):
        tifffile.imwrite(folder / (k + ".tif"), m[:, :, i], metadata=None)
    (folder / "meta.json").write_text(
        json.dumps(dict(format="tifxyz", scale=[1, 1])), "utf8"
    )
    return m


def demo(root, engine=None, gpu=False):
    if gpu and not engine:
        raise ValueError("--gpu also needs --selfcross")
    root.mkdir(exist_ok=False)
    m = fixture(root / "source")
    original = root / "ordinary.obj"
    base = root / "restored"
    stats, _ = relay.pack(root / "source", original, 0.5)
    relay.restore(original, base)
    before, _ = rx.read(base)
    result = dict(
        cells=48,
        dense_faces=stats["dense"],
        ordinary_faces=stats["faces"],
        reference_gap=float(m[1, 1, 2] - m[7, 1, 2]),
        ordinary_gap=float(before[1, 1, 2] - before[7, 1, 2]),
    )
    for mode in (
        ["lossless"] + (["union"] if engine else []) + (["export"] if gpu else [])
    ):
        bundle = root / (mode + "-delivery")
        common = dict(
            source=root / "source",
            obj=original,
            tolerance=0.5,
            volume="synthetic",
            selfcross=engine,
        )
        receipt = handoff.run(
            argparse.Namespace(
                command="export" if mode == "export" else "prepare",
                mode=mode,
                dest=bundle,
                **common,
            )
        )
        # Same process stands in for a trusted sender and receiver in this example.
        pin = receipt["delivery"]["expected"]
        target = root / mode
        task = "both" if mode == "export" else "dense"
        handoff.run(
            argparse.Namespace(
                command="receive",
                bundle=bundle,
                dest=target,
                task=task,
                expected=pin,
                volume="synthetic",
                obj=original if task == "dense" else None,
                copy=base if task == "dense" else None,
            )
        )
        grid, _ = rx.read(target / "grid")
        assert grid[1, 1, 2] == m[1, 1, 2]
        result[mode] = receipt
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--selfcross", type=Path)
    p.add_argument("--gpu", action="store_true")
    args = p.parse_args()
    print(json.dumps(demo(args.directory, args.selfcross, args.gpu), indent=2))
