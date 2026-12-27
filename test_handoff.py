"""Run with python -m unittest test_handoff. Optional engine and GPU tests are opt-in."""

import argparse
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

import handoff
import relay
from demo_contacts import fixture
from protection import receive as rx

ENGINE = os.environ.get("RELAY_SELFCROSS")
GPU = bool(ENGINE and os.environ.get("RELAY_TEST_GPU") == "1")


class Delivery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.obj = self.root / "old.obj"
        self.src = self.root / "source"
        self.old = self.root / "old"
        self.dest = self.root / "result"
        self.bundle = self.root / "delivery"
        self.xyz = fixture(self.src)
        relay.pack(self.src, self.obj, 0.5)
        relay.restore(self.obj, self.old)

    def send(self, mode="lossless", command="prepare"):
        result = handoff.run(
            argparse.Namespace(
                command=command,
                source=self.src,
                dest=self.bundle,
                obj=self.obj,
                volume="demo",
                selfcross=ENGINE,
                mode=mode,
                tolerance=0.5,
            )
        )
        self.pin = result["delivery"]["expected"]
        return result

    def get(self, **changes):
        args = dict(
            command="receive",
            bundle=self.bundle,
            dest=self.dest,
            task="dense",
            volume="demo",
            expected=self.pin,
            obj=self.obj,
            copy=self.old,
        )
        args.update(changes)
        return handoff.run(argparse.Namespace(**args))

    def test_lossless(self):
        old_hash = rx.sha(self.obj)
        before, meta = rx.read(self.old)
        self.assertNotEqual(rx.sig(before), rx.sig(self.xyz))
        self.assertEqual(self.send()["delivery"]["kind"], "lossless")
        self.get(exact=True)
        grid, new = rx.read(self.dest / "grid")
        self.assertEqual(rx.sig(grid), rx.sig(self.xyz))
        self.assertNotEqual(meta["uuid"], new["uuid"])
        self.assertEqual(rx.sha(self.obj), old_hash)
        self.assertEqual(rx.sig(rx.read(self.old)[0]), rx.sig(before))
        with self.assertRaises(ValueError):
            self.get()
        with self.assertRaises(ValueError):
            self.send()

    def test_isolated_vertex(self):
        # Extend the raster without adding a full cell. Restore omits the lone point.
        m = np.pad(self.xyz, ((0, 2), (0, 0), (0, 0)), constant_values=-1)
        m[-1, -1] = [55, 22, 10]
        self.src = self.root / "isolated"
        self.src.mkdir()
        (self.src / "meta.json").write_text('{"scale":[1,1]}')
        for i, k in enumerate("xyz"):
            tifffile.imwrite(self.src / (k + ".tif"), m[:, :, i])
        self.obj = self.root / "isolated.obj"
        self.old = self.root / "isolated_copy"
        relay.pack(self.src, self.obj, 0.5)
        relay.restore(self.obj, self.old)
        self.assertTrue((rx.read(self.old)[0][-1, -1] == -1).all())
        self.send()
        self.get()
        self.assertEqual(rx.sig(rx.read(self.dest / "grid")[0]), rx.sig(m))

    def test_wrong_inputs(self):
        self.send()
        for bad in [
            dict(volume="other"),
            dict(expected="0" * 64),
            dict(task="viewer"),
            dict(obj=self.old / "x.tif"),
            dict(copy=None),
            dict(dest=self.old / "nested"),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.get(**bad)
            self.assertFalse(self.dest.exists())
        z = rx.read(self.old)[0].copy()
        z[1, 2, 2] += 1
        wrong = self.root / "wrong"
        rx.grid(wrong, z, [1, 1])
        with self.assertRaisesRegex(ValueError, "edited base"):
            self.get(copy=wrong)
        short = self.bundle / "payload.zip"
        short.write_bytes(short.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "delivery"):
            self.get()
        self.assertFalse(self.dest.exists())

    def test_refuse_new_conflict_after_union(self):
        # A newly exposed non-local crossing after the one permitted step.
        ref = {0: {((0, 0, 0), (6, 0, 0))}, 1: set()}
        current = {0: set(), 1: set()}
        extra = {0: ref[0] | {((1, 1, 1), (7, 1, 1))}, 1: set()}
        with (
            patch.object(handoff, "census", side_effect=[ref, current, extra]),
            patch(__name__ + ".ENGINE", "stub"),
            self.assertRaisesRegex(ValueError, "insufficient"),
        ):
            self.send("union")
        self.assertFalse(self.bundle.exists())

    def test_no_fallback(self):
        with (
            patch.object(
                handoff, "guarded", side_effect=RuntimeError("GPU unavailable")
            ),
            self.assertRaises(RuntimeError),
        ):
            self.send(command="export")
        self.assertFalse(self.bundle.exists())

    @unittest.skipUnless(ENGINE, "set RELAY_SELFCROSS to the selfcross executable")
    def test_union(self):
        report = self.send("union")
        self.assertEqual(report["before"]["lost"], [6, 6])
        self.assertTrue(report["after"]["ok"])
        self.assertEqual(report["changed_nodes"], 1)
        with self.assertRaisesRegex(ValueError, "lossless XYZ"):
            self.get(exact=True)
        self.get()
        self.assertEqual(rx.sig(rx.read(self.dest / "grid")[0]), rx.sig(self.xyz))

    @unittest.skipUnless(ENGINE, "set RELAY_SELFCROSS")
    def test_list_only(self):
        self.send("list")
        with self.assertRaises(ValueError):
            self.get()
        self.assertEqual(self.get(task="list")["pairs"], [6, 6])
        self.assertFalse((self.dest / "grid").exists())

    @unittest.skipUnless(ENGINE, "set RELAY_SELFCROSS")
    def test_keep(self):
        self.src = self.root / "flat"
        fixture(self.src, peak=False)
        self.obj = self.root / "flat.obj"
        self.old = self.root / "flat_copy"
        relay.pack(self.src, self.obj, 0.5)
        relay.restore(self.obj, self.old)
        self.assertEqual(self.send("union")["delivery"]["kind"], "same")
        # Reinterpreting the bytes changes UV adjacency without changing the hash.
        x, _ = rx.read(self.old)
        reshaped = x.reshape(x.shape[1], x.shape[0], 3)
        wrong = self.root / "reshaped"
        rx.grid(wrong, reshaped, [1, 1])
        self.assertEqual(rx.sig(reshaped), rx.sig(x))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.get(copy=wrong)
        self.assertTrue(self.get()["existing"])
        self.assertFalse(self.dest.exists())

    @unittest.skipUnless(GPU, "set RELAY_SELFCROSS and RELAY_TEST_GPU=1")
    def test_odd_and_even(self):
        for width in (7, 8):
            with self.subTest(width=width):
                self.src = self.root / f"fold{width}"
                m = fixture(self.src, width)
                self.bundle = self.root / f"protected{width}"
                self.dest = self.root / f"new{width}"
                report = self.send(command="export")
                self.assertEqual(report["dense"]["reference"], [6, 6])
                self.assertTrue(report["dense"]["ok"])
                self.assertLess(report["ordinary_faces"], report["protected_faces"])
                self.get(task="both", obj=None, copy=None)
                grid, _ = rx.read(self.dest / "grid")
                self.assertEqual(grid[1, 1, 2], m[1, 1, 2])
                obj = self.dest / "mesh.obj"
                out = handoff.run(
                    argparse.Namespace(
                        command="compare",
                        source=self.src,
                        obj=obj,
                        tolerance=0.5,
                        selfcross=ENGINE,
                        mesh_contacts=True,
                    )
                )
                self.assertEqual(sum(out["obj"].values()), 0)
                self.assertTrue(out["dense"]["ok"])


if __name__ == "__main__":
    unittest.main()
