"""Read the two uniform triangle layouts through an external Windcheck v0.3.2 selfcross."""

import csv
import json
import struct
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

import sheet_reduce as sr

from .companion import require
from .receive import valid


def census(executable, work, name, grid):
    """Check all full quads, without a longest-edge cutoff. One sheet per atlas."""
    exe = Path(executable).resolve(strict=True)
    mask = valid(grid)
    cells = sr.complete(mask)
    atlas = work / (name + ".bin")
    with atlas.open("xb") as f:
        f.write(struct.pack("<4sIIiII", b"WCAT", 1, 1, 0, *mask.shape))
        f.write(grid.astype("<f4", copy=False).tobytes())
        f.write(mask.astype("u1").tobytes())
    result = {}
    for diagonal in (0, 1):
        target = work / f"{name}-{diagonal}.csv"
        command = [
            str(exe),
            atlas.name,
            target.name,
            "2",
            "40",
            "1",
            str(diagonal),
            "0",
            "0.001",
        ]
        p = subprocess.run(command, cwd=work, capture_output=True, check=True)
        meta = json.loads(p.stdout)
        require(
            meta["diagonal"] == diagonal
            and meta["maxedge"] == 0
            and meta["exclude"] == 1
            and meta["triangles"] == 2 * int(cells.sum())
            and meta["quads_dropped"] == 0,
            "unexpected selfcross settings or incomplete grid",
        )
        seen = set()
        found = set()
        counts = Counter()
        with target.open(newline="", encoding="ascii") as f:
            rd = csv.DictReader(f)
            require(
                rd.fieldnames
                == "v1,u1,v2,u2,verdict,penetration,angle_deg,tri1,tri2".split(","),
                "expected Windcheck v0.3.2 single-sheet CSV",
            )
            for row in rd:
                pair = tuple(
                    sorted(
                        tuple(int(row[key + side]) for key in ("v", "u", "tri"))
                        for side in "12"
                    )
                )
                for v, u, t in pair:
                    require(
                        0 <= v < cells.shape[0]
                        and 0 <= u < cells.shape[1]
                        and cells[v, u]
                        and t in (0, 1),
                        "invalid triangle in selfcross CSV",
                    )
                require(
                    pair not in seen
                    and max(abs(pair[0][i] - pair[1][i]) for i in (0, 1)) > 1,
                    "duplicate or adjacent pair in selfcross CSV",
                )
                seen.add(pair)
                verdict = row["verdict"]
                require(
                    verdict in ("transverse", "coplanar", "grazing"), "unknown verdict"
                )
                counts[verdict] += 1
                if verdict == "transverse":
                    found.add(pair)
        require(
            all(counts[k] == meta[k] for k in ("transverse", "coplanar", "grazing")),
            "incomplete selfcross output",
        )
        result[diagonal] = found
    return result


def participants(rows, grid):
    marked = np.zeros(grid.shape[:2], bool)
    corners = (((0, 1, 3), (0, 3, 2)), ((0, 1, 2), (1, 3, 2)))
    for diagonal, pairs in rows.items():
        for pair in pairs:
            for v, u, t in pair:
                for i in corners[diagonal][t]:
                    marked[v + i // 2, u + i % 2] = True
    return marked


def differences(reference, actual, source, copy):
    changed = (source != copy).any(2)
    moved = int((changed & participants(reference, source)).sum())
    added = [len(actual[i] - reference[i]) for i in (0, 1)]
    lost = [len(reference[i] - actual[i]) for i in (0, 1)]
    return dict(
        reference=[len(reference[i]) for i in (0, 1)],
        added=added,
        lost=lost,
        moved=moved,
        ok=not (moved or sum(added) or sum(lost)),
    )
