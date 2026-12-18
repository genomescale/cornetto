"""Regression checks for process metadata and vectorized integer totals."""

import numpy as np

from cornetto.data import Matrix, burdens, provenance


def test_small_and_large_integer_burdens():
    data = np.array([[2**53, 9], [1, 20]], dtype=np.int64)
    assert burdens(Matrix(data)) == (2**53 + 1, 29)
    exact = Matrix([[2**52, 9], [2**52, 20]])
    result = burdens(exact, integer=True)
    assert result == (2**53, 29) and all(isinstance(x, int) for x in result)
    fractional = Matrix([[.5], [2.**-55], [2.**-55], [2.**-55]])
    assert round(burdens(fractional)[0]) == 1


def test_callers_can_edit_their_own_metadata():
    p = provenance()
    p["libraries"]["numpy"] = "changed"
    assert provenance()["libraries"]["numpy"] == np.__version__
