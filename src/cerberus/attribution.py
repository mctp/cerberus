"""Compatibility alias: this module's contents moved into :mod:`cerberus.interpret`, by component.

- Readout: :class:`~cerberus.interpret.readout.AttributionTarget` and
  :data:`~cerberus.interpret.readout.TARGET_REDUCTIONS` are in
  :mod:`cerberus.interpret.readout`.
- Attribution: exact and Taylor ISM (:func:`compute_ism_attributions`,
  :func:`compute_taylor_ism_attributions`, :func:`resolve_ism_span`), per-position
  mean centering (:func:`mean_center_attributions`), :data:`N_NUCLEOTIDES` and
  ``IsmSpan`` are in :mod:`cerberus.interpret.estimators`.

Every name here is the same object as at its new location, so
``from cerberus.attribution import ...`` keeps working.
"""

from cerberus.interpret.estimators import (
    N_NUCLEOTIDES,
    IsmSpan,
    compute_ism_attributions,
    compute_taylor_ism_attributions,
    mean_center_attributions,
    resolve_ism_span,
)
from cerberus.interpret.readout import TARGET_REDUCTIONS, AttributionTarget

__all__ = [
    "N_NUCLEOTIDES",
    "IsmSpan",
    "TARGET_REDUCTIONS",
    "AttributionTarget",
    "compute_ism_attributions",
    "compute_taylor_ism_attributions",
    "mean_center_attributions",
    "resolve_ism_span",
]
