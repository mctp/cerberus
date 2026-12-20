"""Condition-specific interpretation: estimators called from Captum and tangermeme, the protocol defined here.

- **Estimators are called, not rewritten.** For PyTorch models, gradients and
  Integrated Gradients come from Captum (:func:`saliency`,
  :func:`input_x_gradient`, :func:`expected_integrated_gradients`), and
  DeepLIFT-SHAP, in-silico mutagenesis and dinucleotide shuffles from
  tangermeme (:func:`deep_lift_shap`, :func:`ism`,
  :func:`dinucleotide_references`). Both are optional dependencies
  (``pip install -e .[extras]``); :func:`estimator_versions` records which
  versions produced a result.
- **The protocol is defined here**: what is attributed
  (:class:`LogCountsReadout`, :func:`readout_weights`,
  :class:`WeightedReadout`, :class:`ContrastReadout`, and the named
  reductions of :class:`AttributionTarget`), the reference set shared by every model
  (:func:`shuffled_references`), the checks a map must pass (completeness
  residual, :func:`step_convergence`, :func:`reference_convergence`,
  :func:`contribution_offset`; :func:`check_locus` runs them at one locus), the
  edit-panel metrics
  (:func:`interpret_locus`) and genomic-block bootstrap intervals
  (:func:`block_bootstrap_mean`, :func:`paired_difference`,
  :func:`retrieval_ratio`).
- **Models outside PyTorch** (JAX, a prediction API) plug in through
  :class:`ForwardBackend` and :class:`GradientBackend`. Expected IG then
  integrates the backend's own gradients (``engine="backend"``), which agrees
  with Captum on PyTorch models for the same nodes and references; a
  forward-only backend gets the occlusion metrics.
- **Exact and Taylor ISM in plain PyTorch** (:func:`compute_ism_attributions`,
  :func:`compute_taylor_ism_attributions`) and :func:`mean_center_attributions`
  sit with the estimators. They and :class:`AttributionTarget` moved here
  from ``cerberus.attribution``, which still re-exports them.
"""

from cerberus.interpret.backend import (
    ForwardBackend,
    GradientBackend,
    ReadoutBackend,
    has_gradient,
    jacobian,
)
from cerberus.interpret.checks import (
    check_locus,
    contribution_offset,
    map_agreement,
    reference_convergence,
    step_convergence,
)
from cerberus.interpret.edit_panel import (
    EditBank,
    LocusResponses,
    evaluate_locus,
    input_gradient_scores,
    interpret_locus,
    make_edit_bank,
    random_window,
    score_locus,
    selectivity_metrics,
    snv_taylor_metrics,
    window_attribution_scores,
    window_choice_metrics,
    window_log_drops,
    window_taylor_additivity,
)
from cerberus.interpret.estimators import (
    N_NUCLEOTIDES,
    ExpectedIG,
    IGEngine,
    IsmSpan,
    Quadrature,
    compute_ism_attributions,
    compute_taylor_ism_attributions,
    deep_lift_shap,
    estimator_versions,
    expected_integrated_gradients,
    input_x_gradient,
    ism,
    mean_center_attributions,
    resolve_ism_span,
    saliency,
)
from cerberus.interpret.readout import (
    READOUT_MODES,
    TARGET_REDUCTIONS,
    AttributionTarget,
    ContrastReadout,
    LogCountsReadout,
    ReadoutMode,
    WeightedReadout,
    readout_weights,
)
from cerberus.interpret.references import dinucleotide_references, shuffled_references
from cerberus.interpret.stats import (
    DEFAULT_BOOTSTRAP_SEED,
    block_bootstrap_mean,
    block_bootstrap_ratio,
    correlation,
    paired_difference,
    percentile,
    retrieval_ratio,
)

__all__ = [
    # What is attributed
    "ContrastReadout",
    "LogCountsReadout",
    "WeightedReadout",
    "readout_weights",
    "ReadoutMode",
    "READOUT_MODES",
    "AttributionTarget",
    "TARGET_REDUCTIONS",
    # Model access
    "ForwardBackend",
    "GradientBackend",
    "ReadoutBackend",
    "has_gradient",
    "jacobian",
    # References
    "shuffled_references",
    "dinucleotide_references",
    # Estimators
    "saliency",
    "input_x_gradient",
    "expected_integrated_gradients",
    "ExpectedIG",
    "IGEngine",
    "Quadrature",
    "deep_lift_shap",
    "ism",
    "compute_ism_attributions",
    "compute_taylor_ism_attributions",
    "resolve_ism_span",
    "IsmSpan",
    "N_NUCLEOTIDES",
    "mean_center_attributions",
    "estimator_versions",
    # Checks
    "map_agreement",
    "step_convergence",
    "reference_convergence",
    "contribution_offset",
    "check_locus",
    # Edit panel
    "EditBank",
    "LocusResponses",
    "make_edit_bank",
    "random_window",
    "score_locus",
    "input_gradient_scores",
    "window_attribution_scores",
    "window_log_drops",
    "selectivity_metrics",
    "window_choice_metrics",
    "snv_taylor_metrics",
    "window_taylor_additivity",
    "evaluate_locus",
    "interpret_locus",
    # Across loci
    "DEFAULT_BOOTSTRAP_SEED",
    "correlation",
    "percentile",
    "block_bootstrap_mean",
    "block_bootstrap_ratio",
    "paired_difference",
    "retrieval_ratio",
]
