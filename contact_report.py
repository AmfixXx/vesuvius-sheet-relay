"""Recompute the aggregate table, optionally verify local inputs and draw the chart."""

import argparse
import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def verify_inputs(folder):
    for sheet in rows("contact_inputs.csv"):
        root = folder / sheet["sheet"]
        for k in ("meta", "x", "y", "z"):
            path = root / (k + (".json" if k == "meta" else ".tif"))
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != sheet[k + "_sha256"]:
                    raise ValueError(f"wrong input file {path}")
        print(sheet["sheet"], "matched all four files")


def changes(row, variant):
    return sum(int(row[variant + "_obj_" + k]) for k in ("added", "lost", "retyped"))


def size(row, key):
    return int(row[key + "_bytes"]) + int(row[key + "_manifest_bytes"])


def summarize(data):
    totals = {
        k: sum(size(r, k) for r in data)
        for k in ("source", "full", "ordinary", "dual", "existing", "lossless", "pairs")
    }
    totals["mixed"] = sum(
        size(
            r,
            "ordinary"
            if not (changes(r, "ordinary") or int(r["ordinary_obj_same_exposed"]))
            else "full",
        )
        for r in data
    )
    for k in [
        "cells",
        "unsupported",
        "full_faces",
        "ordinary_faces",
        "dual_faces",
        "union_changed_nodes",
    ]:
        print(k, sum(int(r[k]) for r in data))
    for k in ["ordinary", "dual"]:
        print(k, "changed OBJ pairs", sum(changes(r, k) for r in data))
        for d in (0, 1):
            print(
                k,
                "diagonal",
                d,
                "added / lost",
                *[
                    sum(int(r[f"{k}_{op}_d{d}"]) for r in data)
                    for op in ("added", "lost")
                ],
            )
    for key, n in totals.items():
        print(key, "bytes including manifests", n)
    print(f"Reduction vs. mixed: {1 - totals['dual'] / totals['mixed']:.2%}")
    return totals


def plot(path, regular, bold, data, totals):
    from PIL import Image, ImageDraw, ImageFont

    scale = 2
    image = Image.new("RGB", (1400 * scale, 710 * scale), "white")
    d = ImageDraw.Draw(image)
    ink = "#152f40"
    muted = "#465e6b"
    teal = "#007367"
    rust = "#b75125"
    blue = "#426996"
    pale = "#e6eef1"

    def text(x, y, s, size=23, color=ink, strong=False, anchor="lt"):
        f = ImageFont.truetype(bold if strong else regular, size * scale)
        d.text((x * scale, y * scale), s, font=f, fill=color, anchor=anchor)

    def rect(x, y, w, h, color):
        if w > 0:
            d.rectangle(
                (x * scale, y * scale, (x + w) * scale, (y + h) * scale), fill=color
            )

    text(
        42,
        35,
        "Sheet Relay   /   Contact protection on six complete surfaces",
        38,
        ink,
        True,
    )
    text(
        43,
        96,
        "PHerc.0139 (five surfaces) and PHerc.0814 (one surface)    •    0.5 voxel tolerance",
        25,
        muted,
    )
    rect(42, 151, 1315, 2, pale)
    text(43, 184, "Changes in OBJ contact pairs", 29, ink, True)
    text(43, 234, "Surface", 21, muted)
    text(230, 234, "Ordinary export", 21, rust, True)
    text(590, 234, "Protected", 21, teal, True, "rt")
    for i, r in enumerate(data):
        y = 289 + i * 49
        label = r["sheet"] if i < 5 else "0814 / 46527"
        text(43, y, label)
        n = changes(r, "ordinary")
        rect(231, y + 2, 6 * n, 16, rust)
        text(472, y, str(n), 23, ink, True, "rt")
        text(590, y, str(changes(r, "dual")), 23, teal, True, "rt")
    rect(644, 182, 2, 395, pale)
    text(698, 184, "Six deliveries including manifests", 29, ink, True)
    text(699, 234, "ZIP and JSON, decimal MB", 21, muted)
    for i, (k, label, color) in enumerate(
        [
            ("full", "Full OBJ", blue),
            ("mixed", "Ordinary where safe, otherwise full", blue),
            ("dual", "Protected OBJ", teal),
            ("source", "Original TIFXYZ, requires a converter for OBJ", muted),
        ]
    ):
        y = 280 + i * 78
        text(699, y, label, 22, ink, k == "dual")
        n = totals[k] / 1e6
        rect(699, y + 34, n * 14, 17, color)
        text(1349, y + 29, f"{n:.2f}", 23, color, True, "rt")
    rect(42, 609, 1315, 2, pale)
    text(
        42,
        639,
        "Protection kept the measured contacts. Full XYZ and isolated samples require the source or a lossless update.",
        22,
        muted,
    )
    with path.open("xb") as f:
        image.resize((1400, 710), Image.Resampling.LANCZOS).save(f, format="PNG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, help="directory with one folder per sheet ID"
    )
    parser.add_argument(
        "--plot", nargs=3, metavar=("NEW_PNG", "REGULAR_FONT", "BOLD_FONT")
    )
    args = parser.parse_args()
    if args.inputs:
        verify_inputs(args.inputs)
    data = rows("contact_results.csv")
    totals = summarize(data)
    if args.plot:
        plot(Path(args.plot[0]), *args.plot[1:], data, totals)
