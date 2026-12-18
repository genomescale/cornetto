"""De novo discovery of mutational signatures."""
from importlib.metadata import version

from intermezzo import Matrix, Record, fingerprint, provenance as _provenance, read_matrix
from intermezzo.storage import ResultStore

__version__ = version(__name__)


def provenance() -> dict:
    return _provenance(__name__, __version__, "numba", "llvmlite", "threadpoolctl")


from .settings import GapMetric, defaults, validate_settings
from .discovery import discover, discover_cohort, fit
from .selection import assignment
from .screening import screen
from .verification import verify, verify_cohort

from . import _bundle, tables

_results = ResultStore(__name__, _bundle, tables.summaries)
save = _results.save
load = _results.load
load_diagnostics = _results.load_diagnostics

__all__ = ["Matrix", "Record", "GapMetric", "defaults", "validate_settings", "fit", "discover",
           "discover_cohort", "assignment", "screen", "verify", "verify_cohort", "fingerprint", "provenance",
           "load", "load_diagnostics", "read_matrix", "save"]
