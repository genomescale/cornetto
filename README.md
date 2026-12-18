# Cornetto

**Cornetto is an independent, from-scratch implementation** of the Cornet
model for discovering co-occurring mutational signatures and MuSiCal's
methods for consensus building, rank selection and outlier screening.

## Original methods and software

Please credit the original authors when using these methods. The first two
authors of each paper contributed equally.

- **MuSiCal** — Hu Jin, Doga C. Gulhan, Benedikt Geiger, Daniel Ben-Isvy,
  David Geng, Viktor Ljungström, and Peter J. Park.
  [Accurate and sensitive mutational signature analysis with MuSiCal](https://doi.org/10.1038/s41588-024-01659-0).
  *Nature Genetics* **56**, 541–552 (2024).
- **Cornet** — Hu Jin, Benedikt Geiger, Dominik Glodzik, Doga C. Gulhan,
  and Peter J. Park.
  [Correlation-aware discovery of co-occurring mutational signatures in cancer](https://doi.org/10.64898/2026.09.14.751548).
  *bioRxiv* preprint (2026).
- **Original software** — Hu Jin and Doga C. Gulhan developed
  [MuSiCal](https://github.com/parklab/MuSiCal).
  [Benedikt Geiger](https://pypi.org/project/sonata-tools/) implemented
  Cornet in [Sonata](https://github.com/parklab/Sonata), and Hu Jin
  integrated Cornet into MuSiCal.

## Method guides

- [How Cornetto works](how-cornetto-works.md) follows a tumor count matrix
  through model fitting, consensus, rank selection and exposure estimation.
  It includes a worked iteration and a way to compare two discoveries.
- [How Cornet and Cornetto differ](cornetto-method-comparison.md) compares
  the published algorithm and the Sonata and MuSiCal implementations with
  Cornetto, including numerical decisions and evidence from cohort analyses.

## What Cornetto does

Given a channel-by-specimen matrix, Cornetto fits replicate models with
correlated log exposures, builds one consensus per candidate rank and
reports the evidence for selecting a rank. Optional screening can remove
concentrated outliers and repeat discovery once.

The [clean-room specification](cornetto-clean-room-specification.md)
defines Cornetto's algorithms and numerical conventions.
[Conformance tests and benchmark results](docs/numerics.md) cover the numerical core.
[Discovery performance](docs/performance.md) describes workspace reuse,
worker scheduling, compilation and the profiling commands.

## Quick start

Check out [Intermezzo](https://github.com/genomescale/intermezzo) alongside
Cornetto as `../intermezzo`. It provides the matrix and record types, file
handling and nonnegative least squares solver shared with Libretto.
Run these commands from the Cornetto checkout in an activated Python
environment. Python 3.12 is the tested interpreter. The first fit includes
Numba compilation.

```sh
python -m pip install -e ../intermezzo -e '.[test]'
cornetto defaults
cornetto cohort --counts examples/counts.tsv --settings examples/short.json \
    --seed 17 --workers 2 --out discovery
```

This deliberately short example fixes rank 1. Fits may reach the iteration
cap and still contribute to the consensus. For a scientific analysis choose
a rank range and convergence settings appropriate to the data. Omitting
`--settings` uses the specification defaults, including 20 replicates per
rank, ranks 1 through min(20, specimen count), bootstrap and burden scaling.

```python
import cornetto as co

counts = co.read_matrix("examples/counts.tsv", numeric="counts")
run = co.load("discovery")
final = run.final
print(final.rank, final.W, final.H, final.retained)
print(final.selection, final.warnings)
checked = co.verify(counts, discovery=run, pass_name=final.pass_name)
print(checked.scope, checked.positions)
```

## Operations

| Python | CLI | Inputs and result |
| --- | --- | --- |
| `fit(Y, rank, X=None)` | `fit --prepared Y.tsv --rank 2 [--counts X.tsv]` | One prepared matrix, with optional original exposure target. No second preparation. |
| `discover(X)` | `discover --counts X.tsv` | One pass on every column. Set `min_rank=max_rank=K` to skip gap and adjacent-rank comparisons. |
| `screen(X, H)` | `screen --counts X.tsv --exposures H.tsv` | Proposals and evidence on original-scale exposures. No removal or random draws. |
| `discover_cohort(X)` | `cohort --counts X.tsv` | Initial pass, screen, optional cleaned pass and final estimate. |
| `defaults()` | `defaults` | Obtain all scientific settings without fitting. |

All analysis commands require `--out NEW_DIRECTORY`. The CLI checks for
an existing destination before fitting. Run a command with
`--help` for individual overrides. Use a JSON object with the Python keyword
names for `--settings`. CLI overrides take precedence. For example,
`--no-bootstrap --normalize --burden-multiplier none` means retain the original
columns, normalize each positive column and disable common scaling.

Python also accepts two-dimensional NumPy arrays or
`Matrix(values, rows=None, cols=None, positions=None, channel_system=None)`.
The first two label sequences identify channels and specimens for count data.
Positions refer to original specimen columns, counted from zero. Matrix data
must be finite and nonnegative, with positive mass. Fractional counts are
valid. Screening and resampling require a positive burden per specimen.
Bootstrapping fractional columns rounds each total to the nearest integer
with ties to even. Fitting proportions with resampling can therefore give
only one draw per specimen. For very large burdens and extremely rare
channels, check the [sampling limits](docs/numerics.md#extreme-burdens).

## Configuring discovery

`dict(co.defaults())` gives an editable settings dictionary. Pass its keys as
keyword arguments. Supply each named choice as a scalar string, with
`None` or a custom metric accepted where indicated. Zero-dimensional and
length-one arrays are invalid choices. `seed` is an unsigned 64-bit integer,
generated when omitted.
`workers` defaults to one. With multiple workers, fits can overlap across
two adjacent ranks and the coordinator can compute a summary while the
pool runs. `detail=True` retains internal arrays for all fits.

| Setting | Choices |
| --- | --- |
| `initialization` | `random`, `flat`, `spa`, `nndsvd`, `nndsvda` (mean fill), `nndsvdar` (random fill) |
| `embedding_dimension` | Positive fixed dimension, or `None` to follow the rank |
| `filter` | `mad`, `relative`, `distribution`, or `None` |
| `consensus` | `hierarchical`, `first` (align to first fit), `mst` (pairwise alignment tree) |
| `selection` | `consistency`, `improvement`, `improvement_stable`, `plateau`, `plateau_stable` |
| `gap_distance` | `cosine`, `euclidean`, or a Python `GapMetric(name, version, parameters, function)` |

A custom metric receives a channel-by-pooled-profile matrix and its named
parameters. It must return a finite, symmetric, nonnegative distance matrix
with exact zero diagonal. Keyword names must be strings. Values may be
finite Python numbers, booleans, strings, `None`, real numeric NumPy arrays
through binary64, lists, tuples and nested mappings with string or integer
keys. Unsupported keys such as tuples fail before fitting.

**Leave the declared parameters unchanged.** Cornetto copies them once
per experiment, uses the same copy in both passes and makes its arrays
read-only. The caller retains the originals and their write permissions.
Each pass checks for lasting changes to the parameter values before
returning. A callback that restores a changed value before this check or
depends on mutable external state can still give misleading results.
Diagnostics store the name, version
and a typed snapshot. For example, a scalar integer 2 becomes `("int", 2)`
and an array records `("array", dtype, shape, flattened_values)`.
Calibration never calls a historical rank-only metric.

For controlled experiments, omit `draws` to generate all draws or pass a
mapping. Empty mappings are valid. Explicit `None`, `False`, zero and
lists in place of mappings are errors. Use Python to supply the integer
and tuple keys needed for discovery.

- `fit` accepts a mapping with any of `P`, `U` and `V`.
- `discover` accepts `draws={"fits": {(rank, replicate): draw_dict}, "references": {rank: uniform_arrays}}`.
  Each fit can also supply a `bootstrap` count matrix when resampling is enabled.
  Use integer ranks in the search grid and integer replicate indices starting
  at zero. Booleans are invalid indices.
- Supply references only for ranks above one in a multi-rank consistency
  search. Cornetto consumes exactly 50 uniform arrays in channel by
  pooled-column order when that rank is evaluated.
- `discover_cohort` accepts separate `initial` and `cleaned` entries, each
  following the discovery rules. Cleaned draws require a cleaned pass and
  must fit its surviving population.

The diagnostics identify supplied draws. Retain their inputs for replay.

The standalone `assignment(cost)` helper accepts finite signed real costs
with at least as many columns as rows. Masked entries and integers that
lose precision in binary64 are rejected. Ties between equal total costs
use the lexicographically first column sequence.

## Outputs and verification

Results are read-only records with named fields. Each selected solution
includes `W` (channels × components), `H` (components × specimens), errors,
supports and silhouettes. `ranks` contains the other consensuses and replicate
evidence. `selection` explains the decision. Cohorts expose `initial`,
`cleaned` (possibly `None`), `final`, `proposed` and `removed`. Flags always
identify components from the initial pass.

During an automatic rank search, a rank with only one retained fit gets
a warning. Its silhouettes equal one by convention. Warnings distinguish
iteration caps on the selected consensus from caps on discarded ranks.
For isolated fits and detailed replicate fits, `initial_objective` is the
baseline. `last_checked_objective` belongs to
`iterations - iterations % check_interval`, which can be earlier than the
returned parameters. Before the first scheduled check it is the initial
value at iteration zero. Read the interval from the pass settings or the
isolated fit's `diagnostics.settings`.

See [the file format](docs/files.md) for labeled TSVs, metadata and saved
results. Use `save(result, path)` and `load(path)` for lossless storage.
`verify(X, discovery=result, pass_name="cleaned")` checks the original
population and selects survivors. Alternatively pass `W`, optional `H` and
`diagnostics=load_diagnostics(path)`. Two passes require a pass choice.
An explicitly identified survivor subset can verify that population alone.
For a complete cohort, `verify_cohort(X, discovery=run)` checks both passes
once and returns verified `initial` and optional `cleaned` observations.
Verification reconciles retention, selection and screening evidence before
calibration. A run's `experiment_id` binds the passes and survives reload.
Independent executions receive different identifiers even with identical
scientific inputs and seeds.

## Verification suite

```sh
python -m pytest -q
python -m pytest -q ../intermezzo/tests
python benchmarks/benchmark.py
```

| Specification | Additional implementation checks |
| --- | --- |
| §§1, 8, 9 | [Discovery and screening](tests/test_discovery.py) covers labels, integer totals, fixed draws, convergence, Gini boundaries, rejected removals and failed second passes. |
| §§10–11 | [Files and evidence](tests/test_files.py) covers CLI settings, typed TSVs and contradictory diagnostics. Discovery tests also cover interrupted publication, altered arrays, seed replay and workers. |
| §§2–7 and numerical appendix | [Numerical checklist](docs/numerics.md) maps optimizer, grouping and rank rules to their tests. |

Reproducibility is checked within a numerical build. Arbitrary seeds need
not produce identical solutions across different libraries, processors or
tied singular-vector bases.
