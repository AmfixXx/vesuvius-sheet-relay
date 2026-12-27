# Sheet Relay

**Take a TIFXYZ sheet into an OBJ viewer and recover its complete cells from the original OBJ.** Sheet Relay simplifies the mesh where the surface allows it. It keeps holes open, carries the original raster frame in a comment and includes a reader that recovers cells along the outer boundary and around holes.

## Version 1.1 · Protect contacts or update an existing copy

Two parts of a sheet can be closer than the permitted coordinate error. Simplifying either one can create or erase an intersection even when every grid cell survives. The optional [contact workflow](CONTACTS.md) checks the written OBJ and the grid recovered from it. The original `relay.py` commands and file format remain unchanged.

| What the recipient needs | What to send |
|---|---|
| A working master, original metadata or a grid they can convert locally | The original TIFXYZ. It was the smallest complete starting point in the six-surface comparison. |
| A ready-to-view OBJ that preserves the measured contacts | A protected export, or an ordinary export if it already passes the checks. |
| An updated grid from a Relay OBJ and its unchanged restoration already on hand | A small correction or a confirmation that the grid passes. This leaves the original OBJ unchanged. |
| Every original XYZ sample from that existing copy | A lossless XYZ sidecar. The output gets a new identity. |

On six complete surfaces from PHerc.0139 and PHerc.0814, ordinary export changed 43 contact pairs across three surfaces. Protected export changed **zero** in these checks. Its six deliveries took **13.83% fewer bytes** than using ordinary OBJ where it passed and full OBJ elsewhere. The measured local stages took **48.15 s vs 29.99 s**. All gains in contact preservation came from PHerc.0139.

![Contact changes on each surface and delivery sizes for four routes](figures/contacts.png)

Try a CPU-only update with `python demo_contacts.py contact-example` after installing the base requirements. [Run the protected export](CONTACTS.md) · [See the six-surface comparison](CONTACT_BENCHMARK.md) · [Original 1.0 snapshot](https://github.com/AmfixXx/vesuvius-sheet-relay/tree/4d781a534a7795f93c118079d0218f60d12fbd97)

## Original round-trip benchmark

On four public PHerc.1667 patches, the OBJ files went from **2,178 MB to 742 MB**. The Relay reader recovered **8,999,001 of 8,999,001 complete cells**. The largest displacement measured on the four meshes was under half a voxel at the same UV position. Keep the source files. The process is lossy in XYZ and discards vertices outside every complete cell.

![File sizes and lost or added cells for all four PHerc.1667 patches](figures/comparison.png)

## Try it in a new directory

Use Python 3.11 or newer in a virtual environment. Run from this directory. The demo creates a small synthetic sheet, an OBJ and a separate TIFXYZ folder named `restored`. No download is needed after installing dependencies.

```sh
python -m pip install -r requirements.txt
python demo.py example
python verify_obj.py example/source example/sheet.obj example/restored --tolerance 0.5
```

Expect 4,578 cells, 2,963 faces and 442 unit steps along the boundaries. Open `example/sheet.obj` in a viewer. A viewer can discard OBJ comments on save, so keep the original file for the return trip.

![A synthetic sheet before and after a half-open raster pass and after restore](figures/example.png)

## Use your own sheet

Work on a copy. Both output paths must be new.

```sh
python relay.py pack input.tifxyz sheet.obj --tolerance 0.5
python relay.py restore sheet.obj recovered.tifxyz
python verify_obj.py input.tifxyz sheet.obj recovered.tifxyz --tolerance 0.5
```

1. **Pack** takes a folder with `meta.json` containing positive `scale` values [sx, sy] and equally sized 2D float32 files `x.tif`, `y.tif`, `z.tif`. Coordinates are nonnegative. Missing vertices can be (-1,-1,-1) or nonfinite. A partial -1 sentinel is an error. An optional unsigned or binary vertex mask `mask.tif` uses nonzero for valid. Add `--zero-missing` to pack and verify if (0,0,0) marks a missing vertex in your data. Install imagecodecs separately if your TIFF compression needs it.
2. **Inspect or transfer** the OBJ. Coordinates stay in the source XYZ system. The texture coordinates are metric grid coordinates (column/sx, row/sy), which can exceed one. Indices for position, UV and area-weighted normal match. To keep a region dense, supply `--protect cells.tif` to pack. This mask has height H−1 and width W−1. Set nonzero values only on complete cells. The encoder also keeps cells sharing their corners dense and can refine further to maintain matching edges.
3. **Restore** takes just the original Relay OBJ. It writes the supported XYZ rasters in the original frame and a fresh metadata file with a new UUID and bounding box. It does not copy annotations, auxiliary channels or the original UUID. Unsupported addresses receive -1. Editing, reordering, reformatting or changing line endings invalidates this return path. Use only your own trusted files. Checksums detect accidental changes and do not authenticate files.
4. **Verify** reads the actual faces and the restored rasters independently of the encoder. Check that the command succeeds and review `continuous` and `restored` in XYZ units. Run without Python optimization flags. If any check fails, keep the source and reject that conversion. A deliberately extreme precision case is documented in [the method](METHOD.md).

The optional `--force` mode fully splits a parent after an interior check fails. Default mode tries a smaller compatible split first. A tolerance of 0.5 means half a voxel when the input is in voxels. It is not a percentage of triangles to keep.

## Using the VC3D command line

The OBJ can also go through the two stages separately. If you have the VC3D tools used in the [benchmark](BENCHMARK.md), you can check the original-scale native import against Relay before closing its boundary.

```sh
vc_obj2tifxyz sheet.obj native.tifxyz --tifxyz-source=input.tifxyz
python relay.py restore sheet.obj checked.tifxyz --via native.tifxyz
```

Use the same input for scale and no extra UV downsampling. The optional check compares the expected crop and sampled positions with the actual import. It refuses incompatible raster conventions. The new data come from the OBJ. The native importer alone still drops the boundary samples observed in the dense baseline. The dedicated reader is what recovers them.

## When to use it

This is for exchanging surface geometry at known UV addresses while keeping intentional gaps. It can save transferring a dense OBJ and avoid reintroducing a bridge or losing an edge solely through raster coverage. If a smaller rough preview is all you need, the native stride-two output was smaller and faster to export. For exact original XYZ, isolated samples, a working master or edits made by another application, keep the original TIFXYZ.

The original round-trip test measures agreement with the supplied triangle surface. Ordinary export alone can change 3D intersections. The optional checks cover specific contact tests on the original and restored geometry. Neither workflow establishes sheet identity, bounds changes to normals or ink predictions, or certifies an edited mesh. This is a standalone CLI. There is no patch to VC3D's GUI, SLIM or its renderer.

[Reproduce the measurements](BENCHMARK.md) · [Geometry and precision](METHOD.md) · [All measured rows](results.csv) · [MIT license](LICENSE)

By Szymon Turkiewicz (AmfixXx). OpenAI Codex assisted with implementation, experiments, analysis and documentation. Thanks to the Vesuvius Challenge community, the VC3D developers and Will Stevens for the public inputs. The repository contains code, synthetic examples and aggregate measurements. Obtain the source sheets separately under the applicable data terms.
