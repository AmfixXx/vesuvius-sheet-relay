"""Binary sidecar for a known, unchanged Relay export. Coordinate arrays in native voxel XYZ.
The object identity is an integrity binding, not an attestation of origin or volume.
"""

import hashlib
import io
import struct
import zipfile

import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sig(x):
    return hashlib.sha256(x.tobytes()).digest()


def head(kind, obj, x, y, ref):
    require(
        x.dtype == np.dtype("<f4") and y.shape == x.shape and x.shape[2:] == (3,),
        "grid",
    )
    return (
        struct.pack("<4sBII", b"VCR1", kind, *x.shape[:2])
        + bytes.fromhex(obj)
        + sig(x)
        + sig(y)
        + ref
    )


def pack(blob):
    f = io.BytesIO()
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr(
            zipfile.ZipInfo("index.bin", date_time=(2026, 1, 1, 0, 0, 0)),
            blob,
            compress_type=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        )
    return f.getvalue()


def ids(rows, width):
    def tri(t):
        v, u, t = t
        return 2 * (v * width + u) + t

    return np.array(sorted((tri(a), tri(b)) for a, b in rows), dtype="<u4").reshape(
        -1, 2
    )


def indexes(obj, x, ref, pairs):
    data = head(1, obj, x, x, ref)
    for d in (0, 1):
        p = ids(pairs[d], x.shape[1] - 1)
        data += (
            struct.pack("<I", len(p))
            + p.T.copy().view("u1").reshape(2, -1, 4).transpose(0, 2, 1).tobytes()
        )
    return pack(data)


def correction(obj, x, y, ref):
    diff = x.view("<u4") ^ y.view("<u4")
    mask = diff.any(-1)
    data = (
        head(3, obj, x, y, ref)
        + np.packbits(mask).tobytes()
        + diff[mask].T.copy().view("u1").reshape(3, -1, 4).transpose(0, 2, 1).tobytes()
    )
    return pack(data)


def receive(buf, obj, x, kind, ref):
    require(x.dtype == np.dtype("<f4") and x.ndim == 3 and x.shape[2] == 3, "grid")
    h, w = x.shape[:2]
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        require(
            z.namelist() == ["index.bin"]
            and z.infolist()[0].file_size <= max(4096, 128 * h * w),
            "archive",
        )
        a = z.read("index.bin")
    require(
        a[:13] == struct.pack("<4sBII", b"VCR1", kind, h, w)
        and a[13:45] == bytes.fromhex(obj),
        "file",
    )
    require(a[45:77] == sig(x) and a[109:141] == ref, "input")
    data = a[141:]
    if kind == 3:
        n = (h * w + 7) // 8
        m = (
            np.unpackbits(np.frombuffer(data[:n], dtype="u1"), count=h * w)
            .astype(bool)
            .reshape(h, w)
        )
        require(len(data) == n + 12 * int(m.sum()), "length")
        r = (
            np.frombuffer(data[n:], dtype="u1")
            .reshape(3, 4, -1)
            .transpose(2, 0, 1)
            .copy()
            .view("<u4")
            .reshape(-1, 3)
        )
        y = x.copy(order="C")
        y.view("<u4")[m] ^= r
        require(sig(y) == a[77:109], "reconstruction")
        return y
    require(kind == 1 and a[77:109] == a[45:77], "kind")
    pairs = {}
    for d in (0, 1):
        n = struct.unpack_from("<I", data)[0]
        u = (
            np.frombuffer(data[4 : 4 + 8 * n], dtype="u1")
            .reshape(2, 4, n)
            .transpose(2, 0, 1)
            .copy()
            .view("<u4")
            .reshape(n, 2)
        )
        require(
            np.all(u[:, 0] < u[:, 1]) and np.all(u < 2 * (h - 1) * (w - 1)),
            "pair range",
        )

        def t(i):
            q, b = divmod(int(i), 2)
            return (*divmod(q, w - 1), b)

        pairs[d] = {(t(i), t(j)) for i, j in u}
        require(len(pairs[d]) == n, "pair count")
        data = data[4 + 8 * n :]
    require(not data, "unexpected data")
    return pairs
