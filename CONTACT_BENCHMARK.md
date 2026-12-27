# Contact preservation on six complete surfaces

**The improvement was local.** On three PHerc.0139 surfaces, the ordinary export changed 43 contact pairs in total. The protected export preserved the measured contacts on all six surfaces. On the other three, including PHerc.0814, the ordinary and protected OBJ files were byte-identical. An ordinary OBJ that already passes the checks is worth keeping.

[Workflow and runnable example](CONTACTS.md) · [Per-surface measurements](contact_results.csv) · [Source identifiers and SHA-256](contact_inputs.csv) · [Original comparison on PHerc.1667](BENCHMARK.md)

![Per-surface changes in OBJ contacts and six-file delivery costs](figures/contacts.png)

## What was measured

The six surfaces are separate complete TIFXYZ grids, selected by availability, manuscript and grid size (up to 300,000 addresses) before measuring contact changes. These were previously inspected for other geometry questions. They were outside the documented development set for the contact correction. Five come from one manuscript and are not independent replications. No training was involved. Voxel size is 9.362 µm on PHerc.0139 and 2.399 µm on PHerc.0814. A 0.5 voxel tolerance corresponds to 4.681 and 1.1995 µm respectively.

The table reports added and lost pairs separately relative to the source. **OBJ** counts pairs of parent regions where triangle contact changed. **D0** and **D1** count nonlocal transverse triangle pairs after restoration using two different uniform diagonals. These are different units. Do not add them together. The final column counts distinct displaced grid nodes from source crossing triangles across the two layouts.

| Surface | Complete cells | Ordinary OBJ added / lost | Ordinary D0 added / lost | Ordinary D1 added / lost | Displaced nodes |
|---|---:|---:|---:|---:|---:|
| PHerc.0139 w035 | 62,913 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| PHerc.0139 w039 | 103,483 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| PHerc.0139 w040 | 109,257 | 2 / 1 | 1 / 1 | 3 / 3 | 12 |
| PHerc.0139 w041 | 107,934 | 2 / 4 | 7 / 10 | 12 / 8 | 11 |
| PHerc.0139 w044 | 108,695 | 24 / 10 | 78 / 58 | 88 / 70 | 40 |
| PHerc.0814 46527 | 174,143 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| Total | 666,425 | 28 / 15 | 86 / 69 | 103 / 81 | 63 |

With protected export all three change counts and the displaced-node count were zero on each surface. There were 315 source transverse pairs under each layout. Excluding w044 leaves nine changed OBJ pairs across two surfaces. PHerc.0814 had no source transverse pairs, so it cannot demonstrate sensitivity to loss of a crossing.

Both exports kept all complete cells. Neither retained the 89 isolated or otherwise unsupported vertices among 671,609 valid input nodes. Of those 89, 65 were on PHerc.0814. Both versions stayed within 0.5 voxel in the continuous OBJ comparison and at restored supported nodes. The protected meshes used 868,915 triangles, 178 more than ordinary Relay and fewer than the 1,332,850 in full export.

## Which files to send

All sizes below include ZIP payloads and the corresponding JSON manifests from the benchmark. Each delivery uses a separately trusted manifest digest. Allow another 64 bytes per digest if sent as ASCII hex, plus the cost of the trusted channel. Decimal MB in the figure. Files were copied locally. Network transfer and human interaction were not timed.

| Starting with no files | Meets the requested condition | Total bytes | Local stages (s) |
|---|---:|---:|---:|
| Original TIFXYZ for grid work | 6/6 | 6,620,946 | 3.62 |
| Full VC3D OBJ for viewing | 6/6 | 36,393,217 | 18.30 |
| Ordinary Relay OBJ with contact checks required | 3/6 | 25,207,098 | 23.90 |
| Ordinary OBJ where it passes, full elsewhere | 6/6 | 29,258,308 | 29.99 |
| Protected OBJ for viewing | 6/6 | 25,212,685 | 48.15 |
| Protected OBJ for viewing and restoration | 6/6 | 25,212,685 | 52.74 |

The protected delivery adds 5,587 bytes compared with ordinary Relay. Relative to the combination of ordinary and full OBJ it saves **4,045,623 bytes (13.83%)** at an additional **18.16 seconds** of local processing. A faster connection can favor the simpler route. Original TIFXYZ is smaller still if the recipient can do their own conversion. Full conversion and verification on this machine took about 10.44 seconds on top of a source-only delivery.

| Recipient already has the unchanged Relay OBJ and its restoration | Accepted | Total bytes | Sender has base (s) | Sender rebuilds base (s) |
|---|---:|---:|---:|---:|
| Check only | 3/6 | 4,038 | 3.74 | 10.10 |
| Confirm three, send original for three | 6/6 | 3,261,736 | 4.70 | 11.06 |
| Confirm three, one-pass update for three | 6/6 | 5,716 | 5.48 | 11.84 |
| Send lossless XYZ differences for all six | 6/6 | 1,108,124 | 6.42 | 12.78 |
| Just send both pair lists for each grid | 6/6 lists | 6,662 | 3.23 | 9.59 |

The three one-pass corrections changed 12, 11 and 55 nodes. They occupied 1,624 bytes plus 2,067 bytes for manifests. The other three confirmations added 2,025 bytes. The one-pass procedure restores the union of participants in the source and copy, then checks the entire result again. All three corrections passed. An iterative alternative starting with source participants alone left 12 and 11 excess pairs on w044 after its first step. It converged on the second step, saving just 63 bytes overall. We ship the simpler one-pass approach with refusal on failure. A correction to the dense grid leaves the existing OBJ unchanged.

When the three passing ordinary files can be retained, only **13,888,466 new bytes** are needed to replace the other three viewing files with protected ones. A second identical delivery costs zero extra transfer if all files and trusted manifests are cached. Recheck them before use.

### Timing and scope of the measurements

The recorded run took 106.43 s for all alternatives and controls together. Per-route times combine measured stages for preparation, conversion, checking, packaging, copying and reopening the requested files. Mixed routes include checking the ordinary version first. Reused full-grid checks on byte-identical XYZ were charged at their first-run cost in the route tables. Startup (2.95 s, including input checks) and CUDA initialization (0.455 s) are separate. These are single-run local estimates. They do not predict end-user time.

The test harness accepted 63 of 93 requests. It refused 12 for geometry and 18 for unsupported tasks. It also rejected 24 damaged or mismatched inputs and 10 swaps across surfaces with the same UUID. We checked the recorded geometries and readbacks independently of the manifest decisions. All tested outcomes matched the specified task. This did not test a human operator or measure community adoption.

The comparison used the development packaging harness. The public CLI has a versioned manifest, a volume-label check and a trial receipt before publishing a delivery. Manifest lengths, packaging overhead and times can differ from the recorded run. During release testing we verified the same payload digests for 24 archived cases across these surfaces and checked the ordinary OBJ contact counts and protected geometry with the release code.

## Reproduce the comparison

1. Run `python contact_report.py` from this checkout to recompute the pair and byte totals from the CSV. No external data or GPU are needed.
2. Obtain the public grids separately and respect the applicable data terms. See [Vesuvius Challenge data formats](https://scrollprize.org/data). [Input folders](contact_inputs.csv) identify each source. Place `meta.json`, `x.tif`, `y.tif` and `z.tif` in a folder named for the sheet ID under `inputs`. Run `python contact_report.py --inputs inputs` to check all 24 hashes. No datasets are redistributed here.
3. Install the [optional dependencies](CONTACTS.md). Use one new output directory per sheet. For example, from the repository root with w044 and the external selfcross binary, run the commands below.

```sh
python relay.py pack inputs/w044 w044.obj --tolerance 0.5
python handoff.py compare inputs/w044 w044.obj --selfcross /path/to/selfcross --mesh-contacts
python handoff.py prepare inputs/w044 w044.obj w044-update --volume PHerc0139-9.362um --selfcross /path/to/selfcross
python handoff.py export inputs/w044 w044-delivery --volume PHerc0139-9.362um --selfcross /path/to/selfcross
python handoff.py receive w044-delivery w044-copy both --volume PHerc0139-9.362um --expected TRUSTED_SHA256
python handoff.py compare inputs/w044 w044-copy/mesh.obj --selfcross /path/to/selfcross --mesh-contacts
```

Replace `TRUSTED_SHA256` with the value reported by **export** for this delivery. For the existing-copy workflow see [the separate recipient example](CONTACTS.md). Expect 24 added and 10 lost OBJ parent contacts on ordinary w044. The protected file has 158,325 faces and zero changes in these checks.

For the full baseline run `vc_tifxyz2obj inputs/w044 full.obj` using [VC3D](https://github.com/ScrollPrize/villa/commit/c8f498097390750cf514c4029281f332ed863a15). The Windows executable in the comparison had SHA-256 `8c55b8a9c3332d3ac085f49742623cff38b4ba724ad3a1e622560f63ee1854ff`. We checked the full face set against the complete cells, rounded metric UVs back to grid indices with a residual below 0.01 pixel and compared referenced XYZ at float32 precision. Single OBJ ZIPs used the entry `mesh.obj`. Source ZIPs used the four filenames above. Compression used DEFLATE level 6.

## What the two checks mean

- **OBJ geometry.** Group source triangles by the parent regions defined in [the method](METHOD.md). Evaluate pairs with at least one changed region, including self-pairs. The GPU filter rejects separated pairs. For counting, unresolved pairs are classified with integer and rational predicates on the float32 inputs, ignoring shared indexed vertices and edges. Compare presence and type of contacts between the same parent IDs. There were no changed types among retained pairs. In ordinary export 115 further pairs had the same nonzero class with a modified participant. Protected export left no such pairs exposed.
- **Protection.** The exporter keeps uncertain regions dense and propagates edge splits until conforming. It checks the source, OBJ and restoration. For the other diagonal it mirrors the grid and builds separate spatial indices for the source and restored vertices. A restored midpoint can move outside its former parent box in that layout. The OBJ itself keeps the original subdivision convention.
- **Restored grid.** [Windcheck v0.3.2 selfcross](https://github.com/joe-carr-data/windcheck/blob/v0.3.2/engines/selfcross.cpp) runs on one WCAT grid at a time with arguments `2 40 1 D 0 0.001`, where D is 0 or 1. The source file used to build the engine had SHA-256 `c00976996670b277352db501b5cbe27b28ab7b984104dedfbe8f55b7055da5a5`. For each uniform diagonal compare the full set of nonlocal transverse pairs identified by row, column and triangle index. Also compare XYZ of the source participants. No maximum edge cutoff. Pairs of cells within one grid position in both axes are excluded here.

These checks do not certify sheet identity, physical correctness, absence of an original defect, clearance during motion, mixed diagonals, inter-file contacts, future edits, normals or reading quality. The restoration check excludes grazing and coplanar warnings. The one-pass update only checks grid vertices and the specified pair condition after the change. It gives no new continuous displacement bound inside cells. Keep the master.
