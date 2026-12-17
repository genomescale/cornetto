# Two-pass storage measurements

These measurements use the controlled cohort in the companion Libretto
`tests/test_tandem.py` fixture. It has four original specimens, a removed
specimen at offset 1, two tested ranks and two replicates in each pass.
Each bundle therefore needs eight observed fit records. Calibration uses
the identity catalog, grid `[0.001]`, cleanup disabled and seed `2⁶³ + 1`.
The discovery inputs use the fixture's supplied fits and references.
Rediscovery in calibration uses fresh draws.

| Bundle | Bytes before | Bytes after | Load before (ms) | Load after (ms) |
|---|---:|---:|---:|---:|
| Cornetto cohort | 117,594 | 26,306 | 4.60 | 1.89 |
| Cornetto cohort with detailed fits | 165,737 | 57,682 | 7.70 | 4.79 |
| Libretto cohort calibration | 291,518 | 46,647 | 7.57 | 2.27 |

Each byte count includes all regular files in a fresh bundle, including the
manifest, TSV tables and JSON sidecars. The format 2 diagnostics occupy
21,695 bytes for Cornetto and 43,451 bytes for Libretto. Detailed fits add
numerical arrays and result fields while the replicate decisions stay in
the same place. Calibrating a detailed discovery produced the same size
as calibrating its ordinary counterpart.

For load timings, call the producer's `load(path)` 20 times per batch and
report the median time per call across five batches. Each call verifies
the bundle and reopens all numerical arrays. The timings use warm local
storage on arm64 macOS with Python 3.12.2 and NumPy 2.5.5 on 17 December
2026. Other verification and reporting changes landed during measurement.
File sizes and timing ratios are observations of this small example.

The structural check is independent of timing. In both format 2 bundles,
enumerating the observed records by experiment, pass, rank and replicate
gives eight distinct keys, each present once. The tests also exercise
reloading a complete initial calibration with a separately verified
cleaned subset whose original matrix digest is unavailable. The subset
retains its limited verification scope.
