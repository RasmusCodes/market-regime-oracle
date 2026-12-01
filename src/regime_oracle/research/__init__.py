"""Pre-registered research experiments (see docs/PREREGISTRATION.md and reports/REPORT.md)."""
from .specs import SPEC_LIBRARY, SPLITS, STRESS_VOL_ANN, ModelSpec, get_spec

__all__ = ["ModelSpec", "SPEC_LIBRARY", "SPLITS", "STRESS_VOL_ANN", "get_spec"]
