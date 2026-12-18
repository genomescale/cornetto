# Checking NNLS support in Cornetto and Libretto

Some operations use the signs of individual NNLS coefficients. For example,
counting an exact zero as a positive exposure can change a Gini screen or a
bootstrap assignment frequency. Both packages use
[Intermezzo's scalar support check](https://github.com/genomescale/intermezzo/blob/main/src/intermezzo/numerics.py#L219-L272).
It never thresholds an exposure.
Score-only trial projections in Libretto can skip this check.

## When the ordinary solution is sufficient

Let `A` contain the columns assigned positive coefficients by the solver,
`z = A h` and `g = Aᵀ(x − z)`. Correcting the active least-squares solution
requires solving `(AᵀA) Δh = g`. If `λ` is the smallest eigenvalue of
`AᵀA` and `e` bounds the norm of the active gradient, then

- `‖Δh‖₂ ≤ e / λ`. Every active coefficient must exceed this bound.
- `‖A Δh‖₂ ≤ e / √λ`. For each inactive column `c` overlapping the target,
  the negative gradient margin `−cᵀ(x − z)` must exceed the possible change
  `‖c‖₂ e / √λ` plus its rounding allowance. A disjoint nonnegative column
  cannot improve the projection.

The check uses the observed residual, including for poor fits. For nonnegative
inputs the dot products with `x` and `z` bound cancellation in the computed
gradient. The roundoff allowance is 16 times binary64 machine epsilon times
the larger matrix dimension times the sum of these products. Active gradients
exceeding the allowance trigger refinement. For the remaining cases, bound
the active gradient norm by its largest absolute entry plus allowance,
multiplied by the square root of the active size. Use the largest column
sum as an upper bound on the column norms.

These inequalities give a **required lower bound** on `λ`. Increase it by the
same relative allowance times the Gram trace for rounding in Gram formation
and the definiteness test. Diagonal dominance can establish the bound cheaply.
Otherwise test whether the Gram matrix minus the required bound times the
identity admits a Cholesky factorization. This is a numerical screen for
ordinary binary64 arithmetic. An uncertain result invokes the exact solver.

## Checking several Cornetto specimens together

For two or more profiles, Cornetto solves once per specimen in input order
and shares the reconstruction and gradient products across specimens.
Each active Gram matrix is a principal submatrix of the full profile Gram
matrix. Its smallest eigenvalue is therefore at least the smallest eigenvalue
of the full matrix. Cornetto estimates a common lower bound by subtracting
twice the scalar rounding margin from this full-matrix eigenvalue.

The batch check requires active gradients within half their rounding
allowances. Twice the largest allowance times the square root of the rank
then bounds the active gradient norm. The same two inequalities above
apply, reserving twice the rounding allowance for each inactive gradient.
Specimens with small margins, or an unreliable or unavailable eigenvalue
bound, go through the original scalar check and exact repair if required.
The scalar check forms its own matrix-vector product to preserve the
rounding used in individual solves.

One-component fits and batches with any target that needs power-of-two
rescaling use the scalar path throughout. The
[projection tests](../tests/test_batch_projection.py) compare support to
exact rational solutions and check both paths at one-step perturbations,
nearly dependent profiles and nonunique optima.

## Ambiguous solutions

Refinement uses the supplied binary64 entries as dyadic rationals. It checks
active coefficients and complementary slackness across the offered columns.
The search starts with the SciPy support in offered order, drops trailing
dependent columns, and retains the first independent feasible optimum that
passes these checks. Known alternative supports are reported in the fit's
warnings. They can yield the same reconstruction but a different first
deletion, panel or screen. A cycle or unrepresentable positive coefficient
raises an error.

## Measurements on 17 December 2026

These observations predate Cornetto's batch check. They use Python 3.12.2,
NumPy 2.5.5, SciPy 1.18.1 and Numba
0.68.1 on arm64 macOS. From the paired workspace root, use the existing
environment and the default settings.

```sh
.venv/bin/python cornetto/benchmarks/benchmark.py
.venv/bin/python libretto/benchmarks/benchmark.py
```

| Workload | Before, seconds | After, seconds |
|---|---:|---:|
| Cornetto cold discovery, 128 specimens, rank 4, 8 replicates | 7.22 | 7.81 |
| Of which Numba compilation | 6.85 | 7.42 |
| Cornetto warm, 1 worker | 0.208 | 0.235 |
| Cornetto warm, 2 workers | 0.125 | 0.151 |
| Cornetto warm, 4 workers | 0.104 | 0.129 |
| Libretto fit, 101 profiles | 0.582 | 0.586 |
| Libretto match, 101 profiles | 0.281 | 0.282 |
| Libretto refit, matched panel of 8, 6 specimens × 100 draws | 0.361 | 0.405 |
| Same with retained draws | 0.373 | 0.377 |

The Cornetto warm results are medians of three runs. Libretto times each
operation once in a fresh process in its standard benchmark. Peak resident
memory was 316 and 335 MiB for Cornetto, 148 and 149 MiB for Libretto refit
and 197 and 202 MiB with retained draws. Other changes to projection reuse
and discovery landed during these measurements. Concurrent work also affects
timing. The comparisons describe whole workloads.

These timings isolate the implementation stage before the later changes
to repeated-sample handling. Reusing fits of identical spectra changes the
number of solver calls in low-burden resampling. See
[Cornetto performance](performance.md) and the companion Libretto guide
in `docs/performance.md` for subsequent measurements.

For the following medians, instrument the calls to `nnls` and `_refine` in
each process and run each case once before three timed trials. Use the
same benchmark inputs. For the direct 100-solve case, continue Libretto's
generator after generating its six specimens. Draw 100 Dirichlet weight
vectors with eight concentrations of 0.35, then 4,000 mutations per mixture
of the first eight columns. Fit each against all 101 columns.

| Case | Before / after, ms | Checked solves | Score-only solves after | Shifted Cholesky after | Exact solves before / after |
|---|---:|---:|---:|---:|---:|
| 100 direct 96 × 101 projections | 41 / 47 | 100 | 0 | 100 | 0 / 0 |
| Full fit | 566 / 576 | 12 | 11,110 | 7 | 0 / 0 |
| Match | 263 / 273 | 8 | 7,070 | 4 | 0 / 0 |
| Matched panel, observed only | 6.3 / 7.6 | 12 | 104 | 4 | 0 / 0 |
| Same plus 600 draws | 381 / 386 | 1,212 | 10,256 | 344 | 0 / 0 |
| Same with retained draws | 372 / 396 | 1,212 | 10,256 | 344 | 0 / 0 |
| Ordinary discovery, one worker | 216 / 230 | 1,152 | 0 | 899 | 0 / 0 |
| Nearly parallel pair, observed plus 100 draws | 14.9 / 24.1 | 202 | 101 | 96 | 0 / 96 |

The last row uses `(.5, .5)` and `(.5 + d, .5 − d)` with `d = 2⁻¹⁵`,
94 zero rows, connected labels SBS2 and SBS13, counts (1, 1) and seed 1.
The 47 draws at (1, 1) plus the observed fit each require two refinements.
The second signature was positive in **30 of 100** draws, down from 77.
For the unpadded (1, 1) target at each of `d = 2⁻¹⁵, 2⁻²⁹, 2⁻⁴⁰`, all
100 repeated projections refined, compared with zero originally. The same
held for the three-channel nonzero-residual test in
[Intermezzo's numerical suite](https://github.com/genomescale/intermezzo/blob/main/tests/test_numerics.py).
Each batch of 100 small solves took about 5.3–5.6 ms after the change
and 1 ms before.
