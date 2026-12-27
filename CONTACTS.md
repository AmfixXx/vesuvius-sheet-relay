# Contact protection and delivery

A small coordinate error can reverse which of two nearby surfaces is in front. Use this workflow for a **single** trusted sheet. Keep the master. The sender needs the original geometry. A recipient can check the delivery and restore a new copy on a CPU.

## Try it on two synthetic patches

From a clean checkout, use Python 3.11 or newer, run without `-O`, and choose new output directories.

```sh
python -m pip install -r requirements.txt
python demo_contacts.py contact-example
```

Open `contact-example/ordinary.obj` and compare the two grids at row 1 and row 7, column 1. Both patches have the same XY at those addresses. The first point starts **0.250 above** the second and lands **0.125 below** after ordinary simplification. All 48 complete cells survive. The CPU demo creates a lossless update in `lossless-delivery`, checks it against the retained OBJ and grid, and writes the recovered XYZ in `lossless/grid`. No GPU, external executable or papyrus download is needed for this example.

### To check transverse crossings

Build the [Windcheck v0.3.2 selfcross engine](https://github.com/joe-carr-data/windcheck/blob/v0.3.2/engines/selfcross.cpp) separately. It is an external dependency, credited to the Windcheck project. For example, from a checkout of that tag on a system with Clang and C++17, run `clang++ -O3 -std=c++17 -pthread -o selfcross engines/selfcross.cpp`. Use the absolute path to the executable below. On Windows supply the path to `selfcross.exe`.

```sh
python demo_contacts.py crossing-example --selfcross /path/to/selfcross
```

The first restoration loses **6 transverse triangle pairs under each diagonal**. The one-pass update changes one grid node. The final full-grid comparison reports `added: [0, 0]`, `lost: [0, 0]` and `moved: 0`. The two counts describe alternative triangulations of the same sheet. Do not sum them.

### To export a protected OBJ

Install SciPy and threadpoolctl in the same environment, then install a CUDA build of PyTorch suitable for your NVIDIA driver. An NVRTC runtime is required. The tested configuration was Windows x64, Python 3.12.10, NumPy 2.5.5, tifffile 2026.11.26, SciPy 1.18.1, threadpoolctl 3.8.0 and PyTorch 2.11.0+cu128. On Windows the loader looks for the NVRTC DLL in `torch/lib`. On Linux it looks for `libnvrtc.so.12` and `libcuda.so.1`. The Linux path is untested here. Export stops on missing CUDA support.

```sh
python -m pip install scipy threadpoolctl
python demo_contacts.py protected-example --selfcross /path/to/selfcross --gpu
```

The dense surface has 96 faces. Ordinary export uses 24. Protected export uses **40** and preserves the six transverse pairs under each diagonal after recovery. Open `protected-example/export/mesh.obj` in a viewer. The recovered grid is in `protected-example/export/grid`. Save edits separately. A modified OBJ can no longer be used for this return trip.

## Work with your own files

Use an unmodified folder with `meta.json` and three equally sized 2D float32 rasters `x.tif`, `y.tif`, `z.tif`. Supply a positive two-element scale and finite, nonnegative coordinates below 2²⁴ in voxel units. The new workflow requires the triplet (−1, −1, −1) for missing samples. It treats (0, 0, 0) as valid. Resolve external masks and other missing conventions on a separate copy before use. Keep the scale, mask convention and scan consistent. These examples use 0.5 voxel tolerance. Set `--tolerance` explicitly when checking a different tolerance.

### A. The recipient needs a new, viewable OBJ

The sender runs the following command. Replace `scan-A` with an agreed scan identifier.

```sh
python handoff.py export source.tifxyz delivery --selfcross /path/to/selfcross --volume scan-A
```

The sender checks the output, archives the OBJ and tests the delivery. Transfer the resulting folder. Give the recipient the printed `delivery.expected` SHA-256 through a separate trusted channel, together with the intended scan and surface identity. The hash identifies the specific manifest. Computing it from the received folder alone would allow an accidental swap of the entire delivery to go undetected.

The recipient replaces `TRUSTED_SHA256` with that value and runs this command.

```sh
python handoff.py receive delivery new-copy both --volume scan-A --expected TRUSTED_SHA256
```

This produces `new-copy/mesh.obj` and `new-copy/grid`. Choose `viewer` instead of `both` for just the OBJ. The ordinary `relay.py restore` command still works on the original extracted OBJ.

### B. The recipient already has an ordinary Relay OBJ and its restoration

Start with the exact OBJ and the unmodified output of `python relay.py restore ordinary.obj restored`. The sender also has the source and a copy of that OBJ. Do not substitute an OBJ re-saved by a viewer. To check for changes and prepare a **single-pass** repair, run the following command on the sender side.

```sh
python handoff.py prepare source.tifxyz ordinary.obj update --volume scan-A --selfcross /path/to/selfcross
```

Send the update folder and convey the trusted digest as above. The recipient runs the following command.

```sh
python handoff.py receive update corrected dense --volume scan-A --expected TRUSTED_SHA256 --obj ordinary.obj --copy restored
```

- A `same` receipt checks the existing grid. The result reports `existing: true`. No new output directory is created.
- A `patch` writes `corrected/grid` with a fresh UUID and bounding box. It changes the restored grid only. It cannot change a contact in the OBJ displayed by the viewer.
- To recover **all** original XYZ samples including unsupported nodes, append `--mode lossless` to the sender command. This variant needs no selfcross engine. It encodes the bitwise difference against the existing restoration. Add `--exact` to the recipient command to require a `lossless` delivery. The receiver verifies the recovered XYZ against the source digest. It does not copy original metadata or annotations.
- To send only the source list of transverse pairs, append `--mode list` and request `list` instead of `dense` on receipt. The result is `crossings.json` in the new directory, indexed by diagonal. Each triangle is identified by its zero-based row, column and local triangle index.

If the one-pass correction creates another discrepancy the sender rejects it. Use the source or request the lossless option. Do not use partial output after an interrupted run. Never reassign annotations by filename or UUID alone. Hash checks detect changes and bind files together. They cannot establish provenance or prove alignment to a scan.

## Check the files yourself

```sh
python handoff.py compare source.tifxyz ordinary.obj --selfcross /path/to/selfcross
python handoff.py compare source.tifxyz new-copy/mesh.obj --selfcross /path/to/selfcross --mesh-contacts
```

Both commands measure a fresh restoration of the given OBJ against the source. The optional `--mesh-contacts` also counts changed parent pairs on the actual OBJ and requires the GPU dependencies. A completed comparison can report differences. Inspect `dense.ok` and the separate `obj` counts. A successful comparison process alone is not an approval.

Run `python test_relay.py` for the original checks and `python -m unittest -v test_handoff` for the new checks. Set the environment variable `RELAY_SELFCROSS` to the path of the executable for the external checks. Also set `RELAY_TEST_GPU=1` for protected export tests on odd and even widths. Tests with unavailable opt-in settings are skipped.

[Six-surface results, methods and limits](CONTACT_BENCHMARK.md) · [Base file format](METHOD.md)
