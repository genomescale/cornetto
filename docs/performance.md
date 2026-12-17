# Discovery cost and reproducibility

This experiment uses the [synthetic SBS96 benchmark](../benchmarks/benchmark.py). There are 128 specimens, each with 1,000 mutations, a fixed rank of four, eight replicates and 100 iterations per fit. The generator uses seed 73 and discovery uses seed 903. The [profiling script](../benchmarks/profile_discovery.py) also measures the optimizer directly at two other sizes. Run these commands from the paired workspace root in the existing environment.

```sh
.venv/bin/python cornetto/benchmarks/benchmark.py --repeats 5
.venv/bin/python cornetto/benchmarks/profile_discovery.py
NUMBA_NRT_STATS=1 .venv/bin/python cornetto/benchmarks/profile_discovery.py
```

## Measured change

The corrected discovery already computed each population's burdens, rounded trial counts and count identity once. Its compiled embedding solver allocated short temporary arrays for absolute values and a Boolean mask inside the row loop. Replacing those temporaries with scalar reductions in the original order and a scan for the first small coordinate kept the same step, acceptance and stopping rules. No shared worker scratch space or extra saved state was introduced.

The table uses nine warm measurements per shape. The optimizer runs 100 sweeps on fixed starting arrays, copied anew before the timer starts. Times are medians with Numba allocation counters off. Allocation counts come from a separate run with the counters on and include the kernel call boundary. They count allocation events, not bytes or simultaneous live objects.

| Specimens | Rank | Previous ms | Revised ms | Previous Numba allocations | Revised allocations |
|---:|---:|---:|---:|---:|---:|
| 32 | 2 | 3.81 | 2.99 | 43,780 | 2,646 |
| 128 | 4 | 20.53 | 16.14 | 180,188 | 2,646 |
| 250 | 12 | 161.77 | 156.90 | 365,111 | 2,646 |

An additional alternating comparison at 128 specimens put the previous kernel's interquartile range at 19.99–20.17 ms and the scalar variant's at 15.07–15.27 ms. The improvement at rank 12 was less consistent across runs. These measurements characterize these sizes and builds only.

### Remaining scratch allocations

At 128 specimens, 100 sweeps of the two row workspace setups cost about 0.068 ms. The probe runs the existing row solver on zero rows with the same opposite-side dimensions. A separate probe allocated one matrix at a time with the dimensions of the predictor, allocation ratios, product, expected assignments, two row targets, squared embeddings and profile update. Ten allocations per sweep took about 0.026 ms per 100 sweeps. The probe touches one element in each matrix and excludes matrix multiplication and filling costs. These measurements do not justify retaining workspaces across sweeps. The code still uses the incoming assignment matrix and ratios through the profile update.

## Full discovery

The first command starts a private empty JIT cache. The warm figures are medians of five discoveries. Peak resident memory includes imports and compilation. Results below are from macOS 26.7.3 arm64, Python 3.12.2, NumPy 2.5.5, SciPy 1.18.1 and Numba 0.68.1. System load varied during testing. A single pair of cold runs cannot establish a memory or compilation speedup.

| Measurement | Previous | Revised |
|---|---:|---:|
| First run, s | 8.03 | 7.53 |
| Compilation included in first run, s | 7.63 | 7.17 |
| One worker warm, s | 0.226 | 0.197 |
| Two workers warm, s | 0.150 | 0.133 |
| Four workers warm, s | 0.129 | 0.123 |
| Peak process RSS, MiB | 333.7 | 325.2 |

The profiling command adds timing wrappers and uses one worker. On the revised build, five warm runs gave median inclusive times of 201 ms overall, 128 ms for eight optimizer calls, 16.5 ms for eight replicate preparations and 48.8 ms for nine projections. One pass prepared the observed population once. Three fingerprint calls covered the counts, consensus profiles and exposures.

Inside those nine projections, 1,152 NNLS calls took 45.3 ms, including 7.6 ms for SciPy solves and 30.4 ms for the sign check. The remaining projection work includes the Python target loop, scaling, reconstruction and error evaluation. The exact fallback ran zero times on this dataset. The [support experiments](support.md) exercise ambiguous cases separately. These times overlap by design. They do not isolate the impact of any particular threading limit.

## Replicate memory during discovery

Every replicate still computes its original-scale projection and support
checks. In compact mode workers return the profiles, errors, iteration
and convergence evidence and warnings. They release latent arrays and
replicate exposures before the coordinator collects all fits for the rank.
With `detail=True`, the full fits remain available. Rank records and
diagnostics share read-only evidence arrays.

The following comparison used the build above, a warm Numba cache and one
worker. Counts were `np.random.default_rng(73).integers(1, 99, (96, n))`
with discovery seed 1, fixed rank 12, 20 replicates and a two-iteration
cap. To measure the change before adoption, a wrapper retained just the
compact fields at worker return. Each variant ran three times in separate
processes with alternating order. The table gives median peak process RSS,
including imports, measured with `resource.getrusage`.

| Specimens | Holding full fits, MiB | Compact return, MiB | Reduction |
|---:|---:|---:|---:|
| 250 | 170.1 | 168.7 | 0.8% |
| 2,000 | 218.3 | 205.5 | 5.9% |

At 250 specimens the arrays arriving at rank summarization fell from
2,000,760 to 224,320 bytes. The small change in total process memory at
that size is sensitive to run-to-run variation. At 2,000 specimens the
median saving grew to 12.8 MiB. The same compact return applies at both
sizes. Isolated prepared fits without a separate target also reuse their
matrix, burdens and fingerprint.

## Decision checks

For each of the three shapes, before and after the change, the optimizer returned identical bytes for numerical outputs, mutable inputs, row steps, convergence flags and stopping iterations at caps of 1, 10 and 100 with checks at every iteration. A separate comparison of full discovery at one, two and four workers gave identical fit arrays, selected support, retained groups and warnings. The benchmark repeats the worker comparison on every run. The [optimizer tests](../tests/test_optimizer.py) check the moving-embedding sweep, the last coordinate in a proposal and representable values immediately around the stopping boundary. The [discovery tests](../tests/test_discovery.py) count population preparation and fingerprint calls.
