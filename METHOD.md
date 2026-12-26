# What the geometry check covers

The input domain is the union of **complete cells** on a rectangular grid. A vertex may be valid while belonging to no such cell. Each cell has the same diagonal from top right to bottom left in raster coordinates. XYZ is piecewise affine on the two triangles. All comparisons use the same point in this UV domain.

## Reduction

We group the fine cells into two-by-two blocks. Each full block has two triangular parents. At the edges of the sheet, around missing samples and on odd final strips, only the actual fine triangles are emitted. Adjacent parents agree on whether to split their common edge. A protected cell forces full refinement of its surroundings.

For a full parent the six possible addresses are its corners A, B, C and the midpoints of AB, BC, CA. With no splits, a parent uses one face. With one or two splits it uses two or three. With three it uses the original four. The triangulations are standard local subdivisions. The selection rule checks position error on the actual fine reference, including the interior of a parent.

For edge i let eᵢ be the mean XYZ of its endpoints minus the actual fine midpoint. The corresponding interior median crosses a fine edge halfway along both segments. The two maps there differ, up to sign, by

    (e₀ + e₁ + e₂) / 2 − eᵢ.

This follows by averaging the opposite corner and the chosen midpoint on one segment, and the other two midpoints on the other. When two medians are possible, prefer the lower error. Split an edge when either its continuous or its reconstructed float32 midpoint exceeds tolerance. For a failed interior, add a feasible median or fully subdivide. Propagate new edge splits and repeat. Each active pass adds splits to a finite set. No source vertex is moved in this step. This is a local rule with no claim of global optimality.

## Why a closed readback matters

Write Q for the set of cells whose four corners are present. The native source-scale rasterization observed in this test keeps the lower left vertex of each complete cell. In array notation, its mask in the aligned source frame obeys `mask[1:, :-1] = Q`, with the other entries false. Forming complete cells from this mask erodes the exposed boundary even with an exact dense OBJ.

Relay enumerates all explicit OBJ vertices plus integer midpoint addresses on the indexed edges. Each parent has no interior lattice point. These addresses give the union V of the four corners of each original complete cell. Every original complete cell has all four corners in V. Conversely V is a subset of the original valid vertices, so it cannot make a new complete cell. Thus recomputing the cells from V recovers Q. This explains the domain result independently of XYZ accuracy.

The final OBJ comment records the shape, scale, tolerance, counts and checksums. There is no embedded coordinate grid or mask. Original-scale decoding does not repair edited OBJ files. If you need a transformed or reparameterized mesh, retain the original coordinate map separately.

## Check the exported geometry

[verify_obj.py](verify_obj.py) uses no encoder templates. It parses the file independently. The checks include the following.

* Positive signed UV areas, valid grid addresses, source coordinates at explicit vertices, no repeated directed edges and no explicit vertex halfway along an unsplit edge.
* Every paired edge cancels with its reverse. The remaining directed segments, split to unit steps, must match the full boundary of Q, including holes. Together with positive orientation this gives winding number one inside and zero outside, with no overlapping interiors.
* In grid units the fine triangulation has edges on x, y or x+y equal to an integer. The verifier checks a span of at most two along each of these three coordinates. Every proper crossing therefore occurs at the halfway point of an emitted edge. It also checks the lattice area relation from Pick's theorem to rule out a reference vertex strictly inside an emitted triangle.
* On every polygon in the common subdivision of the emitted and reference triangles, the XYZ difference is affine and its Euclidean norm convex. Its maximum occurs at a polygon vertex. The explicit vertices and edge midpoints include all candidates. At a midpoint with two half-integer coordinates the reference is the mean of the top-right and bottom-left positions.
* Reconstructed float32 values are checked separately against the input raster. This is why a maximum at restored samples can slightly exceed a maximum calculated in continuous XYZ.

The optional checker uses double precision for the sweep and rechecks scores near a positive threshold with exact rational arithmetic on the binary values. Coordinates are interpreted at the declared grid addresses. It rejects a mismatch between serialized UV and the expected double-precision quotient of grid address and scale. The benchmark uses scale 0.25, so the tested UV addresses are exact. Arbitrary readers or scales can have different rounding.

### A numerical limit worth testing

On a synthetic full 3 by 3 grid, take X values 8192, 4095.5 and 2⁻⁴³ across each row. Let Y increase linearly down the rows and keep Z constant. The exact horizontal midpoint discrepancy is 0.5 + 2⁻⁴⁴. Floating-point addition can make it appear to be 0.5. The encoder alone accepted this example at tolerance 0.5. The independent file check rejected it. Run the verifier for strict acceptance. The reported real-data results pass that additional test.

## Scope and prior work

The [component-safe export work](https://github.com/LubuSeb/vesuvius-vc3d-component-safe-export/blob/6cc3379d299a3f19611b23a0e24fa864263fa73d/README.md#L27-L31) and [villa PR 2777](https://github.com/ScrollPrize/villa/pull/2777) address connections between components. The same-component hole limitation is already documented there. Relay instead preserves the complete-cell domain and checks displacement throughout that domain when transferring an unchanged OBJ. The comparison uses the [VC3D tools](https://github.com/ScrollPrize/villa/tree/54e1f07/volume-cartographer) as standalone programs. No project binaries or dependencies are vendored.

A small XYZ error does not ensure a small normal error. Two nearby surfaces can intersect after an arbitrarily small displacement. Existing intersections can persist, and matching a bad reference faithfully will retain its defects. No test here establishes correct winding, flattening quality, improved texture, readability, or generalization to another scroll.
