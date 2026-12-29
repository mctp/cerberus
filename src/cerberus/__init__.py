from ._model_selection import ModelSelection
from .components import COMPONENTS, Component, Part
from .config import (
    CerberusConfig,
    DataConfig,
    FreezeSpec,
    GenomeConfig,
    ModelConfig,
    PretrainedConfig,
    SamplerConfig,
    TrainConfig,
)
from .contrast import ContrastBasis
from .datamodule import CerberusDataModule
from .dataset import CerberusDataset
from .download import (
    download_dataset,
    download_human_reference,
)
from .ema import ExponentialMovingAverage
from .experiment import (
    RunConfig,
    check_steps,
    dump_experiment,
    experiment_config,
    load_experiment,
    read_experiment_files,
    resolve_references,
    selected_stages,
    step_arguments,
)
from .freeze import FreezeReport, apply_freeze, maybe_promote_ddp_strategy
from .genome import (
    create_genome_config,
    create_human_genome_config,
    create_mouse_genome_config,
    fold_bed_path,
    partition_fingerprint,
    standard_chrom_sizes,
)
from .interpret import (
    EditBank,
    ExpectedIG,
    ForwardBackend,
    GradientBackend,
    LocusResponses,
    LogCountsReadout,
    ReadoutBackend,
    WeightedReadout,
    block_bootstrap_mean,
    block_bootstrap_ratio,
    contribution_offset,
    dinucleotide_references,
    estimator_versions,
    evaluate_locus,
    expected_integrated_gradients,
    interpret_locus,
    make_edit_bank,
    map_agreement,
    paired_difference,
    readout_weights,
    reference_convergence,
    retrieval_ratio,
    score_locus,
    shuffled_references,
    step_convergence,
    window_taylor_additivity,
)
from .interpret.estimators import (
    compute_ism_attributions,
    compute_taylor_ism_attributions,
    mean_center_attributions,
    resolve_ism_span,
)
from .interpret.readout import TARGET_REDUCTIONS, AttributionTarget
from .interval import (
    Interval,
    is_narrowpeak,
    iter_peak_rows,
    load_intervals_bed,
    peak_center,
    write_intervals_bed,
)
from .layers import one_vs_rest_contrast
from .logging import setup_logging
from .metrics import (
    FlattenedConcordanceCorrCoef,
    FlattenedPearsonCorrCoef,
    OneVsRestLogCountsMetrics,
    PerTaskPearsonCorrCoef,
)
from .model_ensemble import fold_log_dir, load_fold_config, trained_folds
from .module import CerberusModule, configured_objective, instantiate, instantiate_model
from .optim import (
    CompositeOptimizer,
    build_optimizer,
    split_muon_parameters,
    warmup_cosine_scheduler,
)
from .output import output_consumer, reduce_peak_regression_tensors
from .predict_variants import (
    VariantResult,
    score_variants,
    score_variants_from_ensemble,
)
from .pseudocount import (
    resolve_noise_floor_pseudocount,
    resolve_read_coverage_pseudocount,
)
from .quantity import Quantity, QuantityReadout
from .signal import register_extractor
from .train import (
    check_resume_config,
    compute_counts_loss_weight,
    fold_pairs,
    resolve_adaptive_loss_args,
    resolve_folds,
    resume_checkpoint,
    train_multi,
    train_single,
)
from .utils import (
    get_precision_kwargs,
    input_revisions,
    parse_use_folds,
    resolve_device,
)
from .variants import (
    Variant,
    compute_variant_effects,
    generate_variants,
    load_variants,
    load_vcf,
    variant_to_ref_alt,
)

__all__ = [
    # Core
    "Interval",
    "write_intervals_bed",
    "is_narrowpeak",
    "iter_peak_rows",
    "peak_center",
    "load_intervals_bed",
    "Variant",
    "load_variants",
    "load_vcf",
    "variant_to_ref_alt",
    "compute_variant_effects",
    "output_consumer",
    "reduce_peak_regression_tensors",
    "PerTaskPearsonCorrCoef",
    "FlattenedPearsonCorrCoef",
    "FlattenedConcordanceCorrCoef",
    "one_vs_rest_contrast",
    "OneVsRestLogCountsMetrics",
    # Contrast bases (cerberus.contrast)
    "ContrastBasis",
    # Quantities (cerberus.quantity)
    "Quantity",
    "QuantityReadout",
    # Experiment components (helpers in cerberus.components)
    "Component",
    "COMPONENTS",
    "Part",
    # Config
    "GenomeConfig",
    "DataConfig",
    "SamplerConfig",
    "TrainConfig",
    "ModelConfig",
    "ModelSelection",
    "PretrainedConfig",
    "FreezeSpec",
    "CerberusConfig",
    # Dataset
    "CerberusDataset",
    # DataModule
    "CerberusDataModule",
    # Module
    "CerberusModule",
    "configured_objective",
    "instantiate",
    "instantiate_model",
    # Genome Setup
    "create_genome_config",
    "create_human_genome_config",
    "create_mouse_genome_config",
    "fold_bed_path",
    "partition_fingerprint",
    "standard_chrom_sizes",
    # Download Utilities
    "download_dataset",
    "download_human_reference",
    # Logging
    "setup_logging",
    # Signal Extraction
    "register_extractor",
    # Attribution utilities
    "TARGET_REDUCTIONS",
    "AttributionTarget",
    "resolve_ism_span",
    "compute_ism_attributions",
    "compute_taylor_ism_attributions",
    "mean_center_attributions",
    # Interpretation (see cerberus.interpret; saliency, input_x_gradient,
    # deep_lift_shap and ism stay in that namespace)
    "LogCountsReadout",
    "WeightedReadout",
    "readout_weights",
    "ForwardBackend",
    "GradientBackend",
    "ReadoutBackend",
    "shuffled_references",
    "dinucleotide_references",
    "expected_integrated_gradients",
    "ExpectedIG",
    "estimator_versions",
    "map_agreement",
    "step_convergence",
    "reference_convergence",
    "contribution_offset",
    "EditBank",
    "LocusResponses",
    "make_edit_bank",
    "score_locus",
    "evaluate_locus",
    "interpret_locus",
    "window_taylor_additivity",
    "block_bootstrap_mean",
    "block_bootstrap_ratio",
    "paired_difference",
    "retrieval_ratio",
    # Variant scoring
    "VariantResult",
    "score_variants",
    "score_variants_from_ensemble",
    # Training utilities
    "compute_counts_loss_weight",
    "resolve_adaptive_loss_args",
    "train_single",
    "train_multi",
    "resume_checkpoint",
    "check_resume_config",
    "fold_pairs",
    "input_revisions",
    "resolve_folds",
    "load_experiment",
    "load_fold_config",
    "fold_log_dir",
    "trained_folds",
    "read_experiment_files",
    "dump_experiment",
    "resolve_references",
    "experiment_config",
    "selected_stages",
    "step_arguments",
    "check_steps",
    "RunConfig",
    # Optimization
    "CompositeOptimizer",
    "build_optimizer",
    "split_muon_parameters",
    "warmup_cosine_scheduler",
    "ExponentialMovingAverage",
    # Pseudocount calibration
    "resolve_read_coverage_pseudocount",
    "resolve_noise_floor_pseudocount",
    # Freezing
    "apply_freeze",
    "FreezeReport",
    "maybe_promote_ddp_strategy",
]
