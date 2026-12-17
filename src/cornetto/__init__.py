"""De novo discovery of mutational signatures."""
from .data import Matrix, Record, __version__, fingerprint, provenance
from .settings import GapMetric, defaults, validate_settings
from .discovery import discover, discover_cohort, fit
from .selection import assignment
from .screening import screen
from .verification import verify, verify_cohort

__all__ = ["Matrix", "Record", "GapMetric", "defaults", "validate_settings", "fit", "discover",
           "discover_cohort", "assignment", "screen", "verify", "verify_cohort", "fingerprint", "provenance"]

from .storage import load, load_diagnostics, read_matrix, save

__all__ += ["load", "load_diagnostics", "read_matrix", "save"]
