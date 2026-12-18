"""One source of discovery semantics for automatic and fixed-rank experiments."""
from __future__ import annotations

import secrets
from collections import deque
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import numpy as np
from numpy.typing import ArrayLike
from threadpoolctl import threadpool_limits

from intermezzo.data import Matrix, Record, burdens, fingerprint, matrix, validate_seed
from intermezzo.numerics import SOLVER

from . import provenance
from .optimizer import run_fit, sampling_columns
from .screening import _removals, _screen, survivor_offsets
from .selection import select_rank, summarize_rank
from .settings import (CONVENTIONS, bootstrap_trials, defaults, draw_declarations, positive_int,
                       rank_grid, recorded_settings, validate_settings)

_NO_DRAWS = Record()
_REPLICATE_FIELDS = ("replicate", "internal_error", "total_error", "sample_errors",
                     "iterations", "converged", "warnings")


def _stream(seed, *key):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=key)))


def _controls(seed, workers, detail):
    if not isinstance(detail, bool):
        raise ValueError("detail must be boolean")
    workers = positive_int(workers, "workers")
    origin = "generated" if seed is None else "explicit"
    seed = secrets.randbits(64) if seed is None else validate_seed(seed)
    return Record(CONVENTIONS, seed=seed, seed_origin=origin, workers=workers,
                  producer=provenance(), solver=SOLVER)


def _align_prepared(y, x):
    if x.shape != y.shape:
        raise ValueError("prepared and exposure matrices must have the same shape")
    for axis, named in (("rows", "row_named"), ("cols", "col_named")):
        if getattr(y, named) and getattr(x, named) and getattr(y, axis) != getattr(x, axis):
            raise ValueError(f"mismatched {axis}")
    if x.positions is not None and y.positions is not None and x.positions != y.positions:
        raise ValueError("mismatched positions")
    rows = x.rows if x.row_named else (y.rows if y.row_named else None)
    cols = x.cols if x.col_named else (y.cols if y.col_named else None)
    if x.channel_system and y.channel_system and x.channel_system != y.channel_system:
        raise ValueError("mismatched channel systems")
    return tuple(Matrix(m.values, rows, cols, positions=x.positions or y.positions,
                        channel_system=x.channel_system or y.channel_system) for m in (y, x))


def fit(Y: Matrix | ArrayLike, rank: int, *, X: Matrix | ArrayLike | None = None,
        seed: int | None = None, draws: Mapping = _NO_DRAWS, **options) -> Record:
    """Fit a prepared matrix directly. X, when supplied, is the NNLS target."""
    y = matrix(Y)
    if X is None:
        x = y
    else:
        y, x = _align_prepared(y, matrix(X))
        burdens(x)
    rank = positive_int(rank, "rank")
    if max(burdens(y)) <= 0:
        raise ValueError("prepared data must have positive mass")
    allowed = {"initialization", "embedding_dimension", "max_iter", "min_iter", "check_interval", "tolerance"}
    if set(options) - allowed:
        raise ValueError(f"unknown isolated fit settings {sorted(set(options)-allowed)}")
    _draw_map(draws, "prepared fit draws", {"P", "U", "V"})
    settings = validate_settings(dict(defaults(), min_rank=rank, max_rank=rank,
                                      bootstrap=False, burden_multiplier=None, **options),
                                 max(x.shape[1], rank), x.shape[0])
    if settings.initialization.startswith("nndsvd") and rank > min(y.shape):
        raise ValueError("NNDSVD rank exceeds prepared matrix dimensions")
    controls = _controls(seed, 1, True)
    with threadpool_limits(limits=1, user_api="blas"):
        result = run_fit(x.values, rank, 0, settings, _stream(controls.seed, 0, rank, 0),
                         prepared=y.values, draws=draws)
    warnings = list(result["warnings"])
    if not result["converged"]:
        warnings.append("isolated fit reached the iteration cap without convergence")
    y_id = fingerprint(y)
    diagnostics = Record(controls, operation="fit", completed=True, rank=rank, channels=x.rows,
                         row_named=x.row_named, col_named=x.col_named, positions=x.positions,
                         channel_system=x.channel_system,
                         specimens=x.cols, components=range_tuple(rank),
                         X_id=y_id if X is None else fingerprint(x), Y_id=y_id, supplied=tuple(draws),
                         settings={k: settings[k] for k in sorted(allowed)}, warnings=warnings,
                         **{k: result[k] for k in ("iterations", "converged", "internal_error",
                                                   "total_error", "sample_errors", "embedding_dimension")})
    return Record(result, operation="fit", diagnostics=diagnostics, seed=controls.seed,
                  channels=x.rows, specimens=x.cols, components=range_tuple(rank), warnings=warnings)


def range_tuple(n):
    return tuple(range(n))


def _prepare(x, s, screening=False):
    if x.positions is not None and any(i >= j for i, j in zip(x.positions, x.positions[1:])):
        raise ValueError("discovery requires increasing original specimen positions")
    observed_burdens = burdens(x)
    if max(observed_burdens) <= 0 or ((screening or s.bootstrap) and min(observed_burdens) <= 0):
        raise ValueError("positive matrix mass and positive burdens for resampling or screening required")
    trials = bootstrap_trials(observed_burdens) if s.bootstrap else None
    warnings = []
    if s.bootstrap:
        if min(trials) == 0:
            warnings.append("some specimens round to zero bootstrap trials")
        if min(trials) == max(trials) == 1 and (np.count_nonzero(x.values, axis=0) > 1).any():
            warnings.append("one bootstrap trial per specimen, check for input proportions")
    if s.burden_multiplier is None and (s.normalize or max(observed_burdens) <= 1):
        warnings.append("small totals without rescaling increase the influence of the prior")
    return observed_burdens, trials, warnings


def _draw_map(value, name, allowed=None):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    if allowed is not None and set(value) - allowed:
        raise ValueError(f"invalid {name} keys, expected {sorted(allowed)}")
    return value


def _supplied(supplied, s, upper, pass_name):
    """Validate declarations before scheduling. Consume arrays at their original use."""
    _draw_map(supplied, f"{pass_name} draws", {"fits", "references"})
    fits = _draw_map(supplied.get("fits", {}), f"{pass_name} draws.fits")
    references = _draw_map(supplied.get("references", {}), f"{pass_name} draws.references")
    declared = []
    for key, values in fits.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(f"{pass_name} draws.fits needs (rank, replicate) keys")
        _draw_map(values, f"{pass_name} draws.fits[{key!r}]")
        declared.append((*key, tuple(values)))
    try:
        draw_declarations(declared, references, s, upper)
    except ValueError as exc:
        raise ValueError(f"{pass_name} draws: {exc}") from exc
    for k, draws in references.items():
        if (not isinstance(draws, Iterable) or isinstance(draws, (str, bytes, Mapping))
                or isinstance(draws, np.ndarray) and draws.ndim == 0):
            raise ValueError(f"{pass_name} draws.references[{k}] must supply reference arrays")
    return dict(fits=declared, references=tuple(references))


def _reference_curves(pool, workers, following, curve, populations, names):
    """Keep fitting ahead of gap work, consuming both in deterministic order."""
    queued = deque()
    for population, name in zip(populations, names, strict=True):
        # Queuing behind a whole rank can stall the summary. Make progress on
        # the coordinator until the pool is free, then reuse it for references.
        if following and not all(job.done() for job in following):
            yield curve(population, name)
            continue
        following = ()
        queued.append(pool.submit(curve, population, name))
        if len(queued) == 2 * workers:
            yield queued.popleft().result()
    while queued:
        yield queued.popleft().result()


def _ranks(x, grid, s, controls, observed_burdens, trials, pass_name, detail, supplied):
    columns = sampling_columns(x.values, observed_burdens) if s.bootstrap else None

    def replicate(k, r):
        draws = supplied.get("fits", {}).get((k, r))
        try:
            fit = run_fit(x.values, k, r, s, _stream(controls.seed, 0, k, r),
                          observed_burdens=observed_burdens, trials=trials, draws=draws, columns=columns)
            if detail:
                return fit
            return {key: fit[key] for key in ("W", *_REPLICATE_FIELDS)}
        except (ValueError, ArithmeticError, RuntimeError) as e:
            raise type(e)(f"{pass_name} rank {k} replicate {r}: {e}") from e

    workers = min(controls.workers, len(grid) * s.replicates)
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

    def submit(k):
        return [pool.submit(replicate, k, r) for r in range(s.replicates)]

    def reference_map(curve, populations, names):
        return _reference_curves(pool, workers, pending, curve, populations, names)

    try:
        pending = submit(grid[0]) if pool else []
        gap_rng = _stream(controls.seed, 1)
        ranks = []
        for k in grid:
            if pool:
                # Queue at most one rank ahead. Consume failures in rank and
                # replicate order even when a later fit finishes first.
                current, pending = pending, submit(k + 1) if k < grid[-1] else []
                fits = [job.result() for job in current]
                del current
            else:
                fits = [replicate(k, r) for r in range(s.replicates)]
            ranks.append(_rank(x, k, fits, s, gap_rng, pass_name, len(grid) > 1,
                               grid[-1], detail, supplied, reference_map if pool else map))
            del fits
        return ranks
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)


def _rank(x, k, fits, s, gap_rng, pass_name, search, upper, detail, supplied, reference_map):
    refs = supplied.get("references", {}).get(k)
    try:
        result = summarize_rank(x.values, k, fits, s, gap_rng, upper, search=search, references=refs,
                                reference_map=reference_map)
    except (ValueError, ArithmeticError, RuntimeError) as e:
        raise type(e)(f"{pass_name} rank {k}: {e}") from e
    retained = result["retained"]
    warnings = list(result["warnings"])
    for i, item in enumerate(fits):
        warnings.extend(f"replicate {i}: {w}" for w in item["warnings"])
    count = sum(bool(fits[i]["converged"]) for i in retained)
    if search and len(retained) == 1:
        warnings.append(f"retained 1 of {s.replicates} fits, silhouette is one by convention "
                        "and cannot demonstrate agreement across fits")
    if detail:
        fits = tuple(map(Record, fits))
    evidence = [{key: fit[key] for key in _REPLICATE_FIELDS} for fit in fits]
    result.update(components=range_tuple(k), embedding_dimension=s.embedding_dimension or k,
                  converged=sum(bool(f["converged"]) for f in fits), retained_converged=count,
                  replicates=evidence, warnings=[f"{pass_name} rank {k}: {w}" for w in warnings])
    if detail:
        result["fits"] = fits
    return result


def _pass(x, s, controls, pass_name, detail, supplied, history, *, screening=False):
    observed_burdens, trials, warnings = _prepare(x, s, screening)
    positions = x.positions or range_tuple(x.shape[1])
    grid = rank_grid(s, x.shape[1], x.shape[0])
    upper = grid[-1]
    declarations = _supplied(supplied, s, upper, pass_name)
    with threadpool_limits(limits=1, user_api="blas"):
        ranks = _ranks(x, grid, s, controls, observed_burdens, trials, pass_name, detail, supplied)
    decision = select_rank(ranks, s, x.shape[1])
    k = decision["selected_rank"]
    chosen = ranks[k-s.min_rank]
    for result in ranks:
        if ("fits" in result) != detail or detail and len(result["fits"]) != s.replicates:
            raise ArithmeticError(f"{pass_name} rank {result['rank']}: inconsistent replicate detail")
        capped = len(result["retained"]) - result["retained_converged"]
        if capped:
            scope = "selected consensus" if result is chosen else "unselected rank"
            result["warnings"].append(
                f"{pass_name} rank {result['rank']} ({scope}): {capped} retained "
                f"{'fit' if capped == 1 else 'fits'} reached the iteration cap without convergence")
        warnings.extend(result["warnings"])
    warnings.extend(decision.get("warnings", ()))
    w, h = chosen["W"], chosen["H"]
    wm = Matrix(w, x.rows if x.row_named else None)
    hm = Matrix(h, cols=x.cols if x.col_named else None, positions=x.positions)
    # Freeze each array once for the public ranks and their diagnostic evidence.
    rank_records = tuple(map(Record, ranks))
    evidence = [{key: val for key, val in rank.items() if key not in ("W", "H", "fits")}
                for rank in rank_records]
    diagnostics = Record(controls, operation="discover", completed=True, pass_name=pass_name,
                         rank=k, channels=x.rows, specimens=x.cols, components=range_tuple(k),
                         row_named=x.row_named, col_named=x.col_named, positions=positions,
                         channel_system=x.channel_system, burdens=observed_burdens, history=history,
                         X_id=history["initial_id"] if pass_name == "initial" else fingerprint(x),
                         W_id=fingerprint(wm), H_id=fingerprint(hm),
                         settings=recorded_settings(s, pass_name), ranks=evidence, selection=decision,
                         supplied=declarations, warnings=warnings)
    return Record(rank_records[k-s.min_rank], operation="discover", ranks=rank_records,
                  channels=x.rows, specimens=x.cols, seed=controls.seed, positions=positions,
                  pass_name=pass_name, selection=decision, warnings=warnings, diagnostics=diagnostics,
                  settings=diagnostics.settings)


def _history(x):
    return dict(experiment_id=uuid4().hex, original_specimens=x.cols,
                original_positions=x.positions or range_tuple(len(x.cols)), removed=(),
                has_cleaned=False, initial_id=fingerprint(x))


def discover(X: Matrix | ArrayLike, *, seed: int | None = None, workers: int = 1,
             detail: bool = False, draws: Mapping = _NO_DRAWS, **settings) -> Record:
    """Discover a consensus. Equal min_rank and max_rank give fixed rank."""
    x = matrix(X)
    requested = validate_settings(dict(defaults(), **settings), x.shape[1], x.shape[0])
    return _pass(x, requested, _controls(seed, workers, detail), "initial", detail, draws, _history(x))


def discover_cohort(X: Matrix | ArrayLike, *, seed: int | None = None, workers: int = 1,
                    detail: bool = False, draws: Mapping = _NO_DRAWS, **settings) -> Record:
    """Discover, screen once, and rediscover on the surviving population if possible."""
    x = matrix(X)
    requested = validate_settings(dict(defaults(), **settings), x.shape[1], x.shape[0])
    controls = _controls(seed, workers, detail)
    _draw_map(draws, "cohort draws", {"initial", "cleaned"})
    if "cleaned" in draws:
        # The actual cleaned grid may shrink once the screen has run.
        _supplied(draws["cleaned"], requested, min(x.shape[1], requested.max_rank), "cleaned")
    history = _history(x)
    initial = _pass(x, requested, controls, "initial", detail, draws.get("initial", {}), history,
                    screening=True)
    d = initial.diagnostics
    screening = _screen(initial.H, d.components, d.burdens, d.specimens, d.positions,
                        d.X_id, d.H_id, controls.producer)
    removed, outcome = _removals(screening.proposed, len(d.specimens))
    history.update(removed=removed, has_cleaned=bool(removed), initial_rank=initial.rank,
                   initial_components=initial.components)
    history = Record(history)
    initial = Record(initial, diagnostics=Record(d, history=history))
    cleaned = None
    if removed:
        keep = survivor_offsets(history)
        sub = Matrix(x.values[:, keep], x.rows if x.row_named else None,
                     tuple(x.cols[i] for i in keep) if x.col_named else None,
                     positions=tuple(history.original_positions[i] for i in keep),
                     channel_system=x.channel_system)
        try:
            cleaned = _pass(sub, requested, controls, "cleaned", detail,
                            draws.get("cleaned", {}), history)
        except (ValueError, ArithmeticError, RuntimeError) as e:
            raise type(e)(f"cleaned discovery failed: {e}") from e
    elif "cleaned" in draws:
        raise ValueError("cleaned draws supplied but no cleaned discovery was scheduled")
    warnings = initial.warnings + (cleaned.warnings if cleaned else ())
    diagnostics = Record(controls, operation="cohort", completed=True, history=history,
                         settings=initial.settings, initial=initial.diagnostics,
                         screen=Record(screening, outcome=outcome, removed=removed),
                         cleaned=cleaned.diagnostics if cleaned else None, warnings=warnings)
    return Record(operation="cohort", initial=initial, cleaned=cleaned, final=cleaned or initial,
                  proposed=screening.proposed, removed=removed, seed=controls.seed,
                  warnings=warnings, diagnostics=diagnostics)
