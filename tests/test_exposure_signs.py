"""Support boundaries that change the population in cohort discovery."""
import numpy as np
import pytest

import cornetto as co
from cornetto import numerics
from cornetto.optimizer import project


def test_concentrated_signature_has_no_support_after_removal():
    x = np.array([[384, 384, 384, 386], [640, 640, 640, 638]])
    w = x[:, [0, -1]] / 1024
    draw = dict(P=w, U=np.zeros((2, 2)), V=np.zeros((4, 2)),
                bootstrap=[[385] * 4, [639] * 4])
    run = co.discover_cohort(
        x, min_rank=2, max_rank=2, replicates=1, seed=1, max_iter=2,
        min_iter=1, check_interval=1, burden_multiplier=None,
        draws={"initial": {"fits": {(2, 0): draw}}},
    )
    np.testing.assert_array_equal(run.initial.W, w)
    np.testing.assert_array_equal(run.initial.H[1], [0, 0, 0, 1024])
    assert run.removed == () and run.cleaned is None


def test_refinement_moves_to_first_boundary_when_multiple_coefficients_go_negative():
    # Dropping all nonpositive trial coefficients cycles through supports
    # (0,), (0,3), (0,1,3), (1,), (1,2), (0,1,2), (0,).
    columns = np.array([[22, 21, 26, 13], [19, 25, 1, 26],
                        [16, 10, 29, 3], [199, 200, 200, 214]])
    target = np.array([21, 26, 12, 197])
    h = numerics._refine(columns / 256, target, np.array([1., 0., 0., 0.]), [])
    # Check the independent two-column solution and its exact KKT conditions.
    numerator, denominator = np.array([56626944, 694803200, 0, 0]), 2973923
    gradient = columns.T @ (columns @ numerator - 256 * denominator * target)
    np.testing.assert_array_equal(gradient[:2], [0, 0])
    assert (gradient[2:] > 0).all()
    np.testing.assert_array_equal(h, numerator / denominator)


def test_refinement_drops_tied_boundary_hits_only():
    previous = {0: 2, 1: 4, 2: 4}
    boundary = numerics._first_boundary((0, 1, 2, 3), previous, [-1, -2, -1, 1])
    assert set(boundary) == {2, 3}
    assert boundary[2] == boundary[3] > 0


@pytest.mark.parametrize("d", [2**-15, 2**-29, 2**-40])
def test_parallel_columns_need_sign_refinement_at_all_target_scales(d):
    w = np.array([[.5, .5 + d], [.5, .5 - d]])
    scales = np.exp2([-500., 0., 500.])
    result = project(np.tile(scales, (2, 1)), w)
    np.testing.assert_array_equal(result["H"], [2 * scales, np.zeros(3)])


def test_dependent_support_and_excluded_column_are_checked():
    a = np.array([[1., 1., 0.], [0., 0., 1.]])
    x = np.array([2., 1.])
    alternatives = []
    h = numerics._refine(a, x, np.ones(3), alternatives)
    np.testing.assert_array_equal(h, [2, 0, 1])
    assert alternatives == [(1, 2)]
    np.testing.assert_array_equal(a @ h, x)


def test_support_refinement_does_not_rerun_score_only_projections(monkeypatch):
    calls = []
    refine = numerics._refine

    def observed(*args):
        calls.append(args[0].shape)
        return refine(*args)

    monkeypatch.setattr(numerics, "_refine", observed)
    d = 2**-26
    a = np.array([[.25, .25+d], [.25, .25-d], [.5, .5]])
    x = np.array([3., 3., 3.])
    numerics.nnls(np.eye(3), x)
    numerics.nnls(a, x, check_support=False)
    assert calls == []
    np.testing.assert_array_equal(numerics.nnls(a, x), [8, 0])
    assert calls == [(3, 2)]
