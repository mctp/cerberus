"""Expand experiment model choices into a regular ModelConfig."""

from __future__ import annotations

from collections.abc import Mapping
from inspect import signature
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    model_validator,
)

from .config import DataConfig, FreezeSpec, ModelConfig, PretrainedConfig, SamplerConfig
from .output import (
    FactorizedProfileCountOutput,
    LogCountOutput,
    PeakRegressionOutput,
    ProfileCountOutput,
    ProfileLogRates,
    accepted_outputs,
    declared_output,
)
from .utils import import_class

_Backbone = Literal[
    "bpnet",
    "bpnet_1024",
    "pomeranian",
    "pomeranian_k5",
    "cherimoya",
    "biasnet",
    "dalmatian",
    "gopher",
    "asap",
    "alphagenome",
    "deeppbmc",
]
_BACKBONES = {
    "bpnet": "cerberus.models.bpnet.BPNet",
    "pomeranian": "cerberus.models.pomeranian.Pomeranian",
    "cherimoya": "cerberus.models.cherimoya_native.CherimoyaNative",
    "bpnet_1024": "cerberus.models.bpnet.BPNet1024",
    "pomeranian_k5": "cerberus.models.pomeranian.PomeranianK5",
    "biasnet": "cerberus.models.biasnet.BiasNet",
    "dalmatian": "cerberus.models.dalmatian.Dalmatian",
    "gopher": "cerberus.models.gopher.GlobalProfileCNN",
    "asap": "cerberus.models.asap.ConvNeXtDCNN",
    "alphagenome": "cerberus.models.AlphaGenomeFinetune",
    "deeppbmc": "cerberus.models.deeppbmc.DeepPBMC",
}
# Only these trunks support both FiLM and an external ChromBPNet bias branch.
_SITES = {
    "bpnet_1024": ["iconv_dropout", "res_layers"],
    "pomeranian_k5": ["stem.0", "stem.1", "layers"],
    "bpnet": ["iconv_dropout", "res_layers"],
    "pomeranian": ["stem.0", "stem.1", "layers"],
    "cherimoya": ["igelu", "blocks"],
}
# Use exact output types. LogCountOutput is a PeakRegressionOutput on another scale.
_DEFAULTS = {
    ProfileCountOutput: ("profile_count", "bpnet"),
    FactorizedProfileCountOutput: ("dalmatian", "pomeranian"),
    ProfileLogRates: ("poisson", "default"),
    PeakRegressionOutput: ("cosine_mse_log", "deeppbmc"),
    LogCountOutput: ("log_count_softmax_kl", "log_count"),
}
_METRICS = {
    "bpnet": "cerberus.models.bpnet.BPNetMetricCollection",
    "pomeranian": "cerberus.models.pomeranian.PomeranianMetricCollection",
    "default": "cerberus.metrics.DefaultMetricCollection",
    "log_count": "cerberus.metrics.LogCountRegressionMetricCollection",
    "deeppbmc": "cerberus.models.deeppbmc.DeepPBMCMetricCollection",
}
_PROFILE_OBJECTIVES = {
    "profile_count": ("cerberus.models.bpnet.MultitaskBPNetLoss", set()),
    "cosine": ("cerberus.models.bpnet.MultitaskBPNetCosineLoss", {"cosine_weight"}),
    "one_vs_rest": (
        "cerberus.models.bpnet.MultitaskBPNetOneVsRestLoss",
        {"differential_weight", "huber_delta"},
    ),
    "softmax_kl": (
        "cerberus.models.bpnet.MultitaskBPNetSoftmaxKLLoss",
        {"classification_weight", "temperature"},
    ),
    "composed": ("cerberus.loss.ComposedLoss", {"terms"}),
}


_MULTINOMIAL = {
    "mse_multinomial": "cerberus.loss.MSEMultinomialLoss",
    "poisson_multinomial": "cerberus.loss.PoissonMultinomialLoss",
    "negative_binomial": "cerberus.loss.NegativeBinomialMultinomialLoss",
}


def _check_branch_args(key: str, cls: str, args: dict[str, Any]) -> None:
    """The data and task structure supply the window and channels of each branch."""
    if not isinstance(args, dict):
        raise ValueError(f"{key} must be a mapping")
    shared = {
        "input_len",
        "output_len",
        "output_bin_size",
        "input_channels",
        "output_channels",
        "predict_total_count",
    }
    model = import_class(cls)
    # ASAP accepts its tunable parameters through **kwargs.
    allowed = (
        model.DEFAULTS.keys()
        if cls == _BACKBONES["asap"]
        else signature(model).parameters.keys() - shared
    )
    if invalid := sorted(args.keys() - allowed):
        raise ValueError(f"Unsupported {key} for {cls}: {invalid}")


def _shrinkage(name: str, args: dict[str, Any]) -> int:
    """Use each convolutional model's own window calculation and variant defaults."""
    model = import_class(_BACKBONES[name])
    keys = signature(model.compute_shrinkage).parameters
    options = {key: args[key] for key in keys if args.get(key) is not None}
    if name == "bpnet_1024":
        options.setdefault("profile_kernel_size", 49)
    if name in ("pomeranian", "pomeranian_k5"):
        layers = args.get("n_dilated_layers", 8)
        if name == "pomeranian_k5":
            options.setdefault("dil_kernel_size", 5)
            options.setdefault("profile_kernel_size", 49)
            options.setdefault("dilations", [1, 2, 4, 8, 16, 32, 64, 128])
        if "dilations" in args and args["dilations"] is None:
            options["dilations"] = [2**i for i in range(1, layers + 1)]
        if len(options.get("dilations", range(8))) != layers:
            raise ValueError(f"{name} requires n_dilated_layers to match dilations")
    return model.compute_shrinkage(**options)


class _LossArgs(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", strict=True, allow_inf_nan=False
    )

    alpha: Annotated[float, Field(ge=0)] | Literal["adaptive"] = "adaptive"
    beta: float = Field(default=1.0, ge=0)
    noise_floor: dict[str, Any] | None = None
    cosine_weight: float = Field(default=1.0, ge=0)
    differential_weight: float = Field(default=1.0, ge=0)
    huber_delta: float = Field(default=1.0, gt=0)
    classification_weight: float = Field(default=10.0, ge=0)
    temperature: float = Field(default=1.0, gt=0)
    terms: list[dict[str, Any]] = Field(default_factory=list)
    total_count: float = Field(default=10.0, gt=0)
    bias_weight: float = Field(default=1.0, ge=0)
    base_loss: Literal["mse_multinomial", "poisson_multinomial"] = "mse_multinomial"
    max_weight: float = Field(default=100.0, gt=0)
    multiplier: float = Field(default=1000.0, gt=0)


class ModelSelection(BaseModel):
    """Model choices for the experiment's single model_config block.

    Pass the protocol's target mapping to ``expand`` to get a ``ModelConfig``.
    Training, saved hyperparameters and inference use its class paths and arguments.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    backbone: _Backbone
    task_structure: Literal["single", "multitask", "film", "stranded"] = "multitask"
    bias: Literal["none", "frozen", "trainable"] = "none"
    objective: Literal[
        "auto",
        "profile_count",
        "cosine",
        "one_vs_rest",
        "softmax_kl",
        "composed",
        "mse_multinomial",
        "poisson_multinomial",
        "negative_binomial",
        "profile_jsd",
        "poisson",
        "dalmatian",
        "log_count_softmax_kl",
        "cosine_mse_log",
    ] = "auto"
    metrics: Literal[
        "auto", "bpnet", "pomeranian", "default", "log_count", "deeppbmc"
    ] = "auto"
    pretrained: list[PretrainedConfig] = Field(default_factory=list)
    freeze: list[FreezeSpec] = Field(default_factory=list)
    backbone_args: dict[_Backbone, dict[str, Any]] = Field(default_factory=dict)
    film_sites: dict[_Backbone, list[str]] = Field(default_factory=dict)
    film_embedding_dim: PositiveInt = 16
    bias_args: dict[str, Any] = Field(default_factory=dict)
    bias_weights: str | None = Field(default=None, min_length=1)
    bias_count_mode: Literal["profile_and_counts", "profile_only"] = (
        "profile_and_counts"
    )
    bias_logcount_offset: FiniteFloat | Literal["none", "adaptive"] | None = None
    bias_calibration_max_batches: PositiveInt | None = None
    loss_args: _LossArgs = Field(default_factory=_LossArgs)
    count_pseudocount: FiniteFloat = Field(default=1.0, ge=0)

    def _choices(self) -> tuple[type, str, str]:
        output = declared_output(import_class(_BACKBONES[self.backbone]))
        assert output is not None
        objective, metrics = _DEFAULTS[output]
        if self.backbone == "biasnet":
            objective, metrics = "mse_multinomial", "pomeranian"
        if self.task_structure == "stranded":
            objective = "mse_multinomial"
        if self.objective == "profile_jsd":
            metrics = "default"
        return (
            output,
            objective if self.objective == "auto" else self.objective,
            metrics if self.metrics == "auto" else self.metrics,
        )

    @model_validator(mode="after")
    def _check_choices(self) -> ModelSelection:
        if self.backbone not in _SITES:
            if self.task_structure == "film":
                raise ValueError(
                    f"backbone={self.backbone} does not support task_structure=film"
                )
            if self.bias != "none":
                raise ValueError(
                    f"backbone={self.backbone} requires bias=none (no external bias branch)"
                )
        output, objective, metrics = self._choices()
        if self.task_structure == "stranded":
            if self.backbone not in ("bpnet", "bpnet_1024") or self.bias != "none":
                raise ValueError("task_structure=stranded requires standalone BPNet")
            compatible = objective in _MULTINOMIAL
        elif output is ProfileCountOutput:
            compatible = objective in _PROFILE_OBJECTIVES or objective in _MULTINOMIAL
            if objective == "profile_jsd":
                compatible = (
                    self.backbone in ("bpnet", "bpnet_1024")
                    and self.task_structure == "single"
                    and self.bias == "none"
                )
            if (
                self.task_structure == "single"
                and objective in _PROFILE_OBJECTIVES
                and objective != "profile_count"
            ):
                raise ValueError(f"objective={objective} requires multiple targets")
        else:
            compatible = objective == _DEFAULTS[output][0]
        if not compatible:
            raise ValueError(
                f"objective={objective} is incompatible with backbone={self.backbone}, task_structure={self.task_structure} ({output.__name__})"
            )
        if objective == "profile_jsd" and metrics != "default":
            raise ValueError(
                "objective=profile_jsd needs metrics=auto or default to score only profile shape"
            )
        if output not in (accepted_outputs(import_class(_METRICS[metrics])) or ()):
            raise ValueError(
                f"metrics={metrics} is incompatible with backbone={self.backbone} ({output.__name__})"
            )
        if self.bias == "frozen" and self.bias_weights is None:
            raise ValueError("bias=frozen requires model_config.bias_weights")
        if self.objective == "composed" and not self.loss_args.terms:
            raise ValueError(
                "objective=composed requires non-empty model_config.loss_args.terms"
            )

        _check_branch_args(
            f"backbone_args.{self.backbone}",
            _BACKBONES[self.backbone],
            self.backbone_args.get(self.backbone, {}),
        )
        if self.backbone == "dalmatian":
            args = self.backbone_args.get("dalmatian", {})
            for key, branch in (
                ("bias_args", "biasnet"),
                ("signal_args", "pomeranian"),
            ):
                if key in args:
                    _check_branch_args(
                        f"backbone_args.dalmatian.{key}", _BACKBONES[branch], args[key]
                    )
        if self.bias != "none":
            _check_branch_args("bias_args", _BACKBONES["bpnet"], self.bias_args)
        return self

    def _conditioning_sites(self, args: dict[str, Any]) -> list[str]:
        if self.backbone in self.film_sites:
            return self.film_sites[self.backbone]
        kernels = args.get("conv_kernel_size")
        if self.backbone not in ("pomeranian", "pomeranian_k5") or kernels is None:
            return _SITES[self.backbone]
        # Pomeranian builds a single module for an integer, a Sequential for a list.
        if isinstance(kernels, int):
            return ["stem", "layers"]
        return [*(f"stem.{i}" for i in range(len(kernels))), "layers"]

    def _accessibility(self) -> tuple[str, dict[str, Any]]:
        cls = _BACKBONES[self.backbone]
        args = dict(self.backbone_args.get(self.backbone, {}))
        if self.backbone == "bpnet":
            # ChromBPNet and standalone BPNet have different constructor defaults.
            # Keep the backbone fixed when adding a wrapper or switching to FiLM.
            args.setdefault("filters", 512)
            args.setdefault("residual_architecture", "residual_post-activation_conv")
        elif self.backbone == "bpnet_1024":
            # ChromBPNet applies its BPNet defaults to subclasses too.
            args.setdefault("filters", 77)
            args.setdefault("profile_kernel_size", 49)
            args.setdefault("residual_architecture", "residual_pre-activation_conv")
        if self.task_structure == "film":
            return "cerberus.models.film.MultitaskFiLM", {
                "trunk_cls": cls,
                "trunk_args": args,
                "sites": self._conditioning_sites(args),
                "embedding_dim": self.film_embedding_dim,
            }
        # Wrappers set the head themselves. Bare BPNet and Pomeranian otherwise
        # default to predicting one count summed over every task.
        if (
            self.task_structure == "multitask"
            and self.bias == "none"
            and self.backbone
            in ("bpnet", "bpnet_1024", "pomeranian", "pomeranian_k5", "biasnet")
        ):
            args["predict_total_count"] = False
        return cls, args

    def _loss(
        self, objective: str, num_tasks: int, log_transform: bool
    ) -> tuple[str, dict[str, Any]]:
        options = self.loss_args
        if objective in _PROFILE_OBJECTIVES:
            cls, fields = _PROFILE_OBJECTIVES[objective]
            args = options.model_dump(
                include={"alpha", "beta", "noise_floor"} | fields, exclude_none=True
            )
            if self.task_structure == "single":
                cls = "cerberus.models.bpnet.BPNetLoss"
            elif objective == "one_vs_rest":
                args["num_tasks"] = num_tasks
            return cls, args
        if objective in _MULTINOMIAL:
            stranded = self.task_structure == "stranded"
            args = {
                "count_weight": options.alpha,
                "profile_weight": options.beta,
                "count_per_channel": not stranded,
                "flatten_channels": stranded,
            }
            if objective == "negative_binomial":
                args["total_count"] = options.total_count
            return _MULTINOMIAL[objective], args
        if objective == "profile_jsd":
            return "cerberus.loss.ProfileJSDLoss", {
                "flatten_channels": False,
                "average_channels": True,
            }
        if objective == "poisson":
            return "cerberus.loss.ProfilePoissonNLLLoss", {
                "log_input": True,
                "log1p_targets": log_transform,
            }
        if objective == "dalmatian":
            return "cerberus.loss.DalmatianLoss", {
                "base_loss_cls": _MULTINOMIAL[options.base_loss],
                "base_loss_args": {"count_per_channel": True},
                "bias_weight": options.bias_weight,
            }
        if objective == "log_count_softmax_kl":
            return "cerberus.loss.LogCountSoftmaxKLLoss", {
                "classification_weight": options.classification_weight,
                "temperature": options.temperature,
            }
        assert objective == "cosine_mse_log"
        return "cerberus.loss.CosineMSELogLoss", {
            "multiplier": options.multiplier,
            "max_weight": options.max_weight,
        }

    def for_data(
        self, data: DataConfig, sampler: SamplerConfig | None = None
    ) -> ModelConfig:
        """Resolve selectors and check the protocol without creating models or loading weights."""
        if data.inputs or not data.use_sequence:
            raise ValueError(
                "model_config.backbone requires DNA sequence input only (use_sequence: true, inputs: {})"
            )
        config = self.expand(data.targets, log_transform=data.log_transform)
        if self.task_structure == "stranded" and data.reverse_complement:
            pairs = data.reverse_complement_target_channel_pairs
            if len(pairs) != 1 or set(pairs[0]) != set(data.targets):
                raise ValueError(
                    "task_structure=stranded requires reverse_complement_target_channel_pairs matching both targets when reverse_complement=true"
                )
        if (
            sampler is not None
            and self.bias != "none"
            and self.bias_count_mode != "profile_only"
            and self.bias_logcount_offset == "adaptive"
            and sampler.sampler_type
            not in ("peak", "peak_fixed_background", "negative_peak")
        ):
            raise ValueError(
                "adaptive bias calibration requires peak, peak_fixed_background or negative_peak sampling"
            )
        name = self.backbone
        args = self.backbone_args.get(name, {})
        length, output, bin_size = data.input_len, data.output_len, data.output_bin_size
        if output > length or output % bin_size:
            raise ValueError(
                "output_len must be <= input_len and divisible by output_bin_size"
            )
        if name == "asap":
            if length != output or bin_size % 2:
                raise ValueError(
                    "asap requires output_len=input_len and even output_bin_size >= 2"
                )
        elif name == "gopher":
            if length < 128:
                raise ValueError(
                    "gopher requires input_len >= 128 for its pooling layers"
                )
        elif name == "alphagenome":
            from .models.alphagenome import INPUT_MULTIPLE, PRECISIONS

            if length % INPUT_MULTIPLE or data.encoding.upper() != "ACGT":
                raise ValueError(
                    f"alphagenome requires input_len a multiple of {INPUT_MULTIPLE} and encoding=ACGT"
                )
            if args.get("precision", "bf16") not in PRECISIONS or args.get(
                "organism_index", 0
            ) not in (0, 1):
                raise ValueError(
                    "alphagenome requires precision=bf16 or fp32 and organism_index=0 or 1"
                )
        elif name == "deeppbmc":
            shrinkage = (2 ** (args.get("n_dilated_layers", 8) + 1) - 2) * (
                args.get("dilated_filter_size", 3) - 1
            )
            if length <= shrinkage or args.get("first_conv_filters", 512) != args.get(
                "filters", 512
            ):
                raise ValueError(
                    f"deeppbmc requires input_len > {shrinkage} and first_conv_filters=filters"
                )
        elif name == "cherimoya":
            if (
                bin_size != 1
                or (length - output) % 2
                or data.encoding.upper() != "ACGT"
            ):
                raise ValueError(
                    "cherimoya requires output_bin_size=1, symmetric trimming and encoding=ACGT"
                )
        elif name == "dalmatian":
            # Dalmatian detaches its bias prediction from the combined loss.
            # Only background examples train its BiasNet.
            if sampler is not None and not any(
                rule.pattern == "bias_model" for rule in self.freeze
            ):
                if (
                    sampler.sampler_type in ("interval", "sliding_window")
                    or (
                        sampler.sampler_type == "peak"
                        and sampler.sampler_args.get("background_ratio", 0) <= 0
                    )
                    or self.loss_args.bias_weight == 0
                ):
                    raise ValueError(
                        "dalmatian needs background examples and positive bias_weight to train its bias_model (use peak with background_ratio > 0 or freeze the pretrained branch)"
                    )
            signal = _shrinkage("pomeranian", args.get("signal_args", {}))
            bias = _shrinkage("biasnet", args.get("bias_args", {}))
            if bin_size != 1 or length - output != signal or length - output < bias:
                raise ValueError(
                    f"dalmatian requires output_bin_size=1, input_len=output_len+{signal} and room for its bias branch ({bias} bp)"
                )
        else:
            shrinkage = _shrinkage(name, args)
            if name == "biasnet":
                if bin_size != 1 or length - output != shrinkage:
                    raise ValueError(
                        f"biasnet requires output_bin_size=1 and input_len=output_len+{shrinkage}"
                    )
            elif length - output < shrinkage:
                raise ValueError(
                    f"{name} requires input_len >= output_len + {shrinkage}"
                )
        if self.bias != "none":
            bias = _shrinkage("bpnet", {"n_dilated_layers": 4, **self.bias_args})
            if length - output < bias:
                raise ValueError(
                    f"bias branch requires input_len >= output_len + {bias}"
                )
        return config

    def expand(
        self, targets: Mapping[str, Any], *, log_transform: bool = False
    ) -> ModelConfig:
        """Resolve the selected components for sorted targets and their training scale."""
        tasks = sorted(targets)
        single = self.task_structure == "single"
        if single and len(tasks) != 1:
            raise ValueError("task_structure=single requires exactly one target")
        if self.task_structure == "stranded" and len(tasks) != 2:
            raise ValueError("task_structure=stranded requires exactly two targets")
        if not single and len(tasks) < 2:
            raise ValueError(
                f"task_structure={self.task_structure} requires at least two targets"
            )
        _, objective, metrics = self._choices()
        if log_transform and objective != "poisson":
            raise ValueError(
                f"objective={objective} requires data_config.log_transform=false"
            )
        cls, args = self._accessibility()
        pretrained = list(self.pretrained)
        freeze = list(self.freeze)
        if self.bias != "none":
            args = {
                "accessibility_cls": cls,
                "accessibility_args": args,
                "bias_args": self.bias_args,
                "bias_count_mode": self.bias_count_mode,
            }
            cls = (
                "cerberus.models.chrombpnet.ChromBPNet"
                if single
                else "cerberus.models.chrombpnet.MultitaskChromBPNet"
            )
            if self.bias_logcount_offset is not None:
                args["bias_logcount_offset"] = self.bias_logcount_offset
            if self.bias_calibration_max_batches is not None:
                args["bias_calibration_max_batches"] = self.bias_calibration_max_batches
            if self.bias_weights is not None:
                pretrained.append(
                    PretrainedConfig(
                        weights_path=self.bias_weights, source=None, target="bias_model"
                    )
                )
            if self.bias == "frozen":
                freeze.append(FreezeSpec(pattern="bias_model"))
            elif self.bias_count_mode == "profile_only":
                # This head has no path to the loss. DDP expects a gradient for
                # every trainable parameter, including those in a bias branch.
                freeze.append(FreezeSpec(pattern="bias_model.count_dense"))

        loss_cls, loss_args = self._loss(objective, len(tasks), log_transform)
        metrics_args: dict[str, Any] = {}
        if metrics == "log_count" and not single:
            metrics_args["num_tasks"] = len(tasks)
        elif metrics == "deeppbmc":
            metrics_args["multiplier"] = self.loss_args.multiplier
        elif log_transform:
            metrics_args["log1p_targets"] = True
        if objective in ("poisson", "poisson_multinomial", "negative_binomial") or (
            objective == "dalmatian"
            and self.loss_args.base_loss == "poisson_multinomial"
        ):
            metrics_args["add_prediction_pseudocount"] = True
        if self.task_structure == "stranded":
            metrics_args["flatten_channels"] = True
        if objective == "profile_jsd":
            metrics_args["profile_only"] = True
            freeze.append(FreezeSpec(pattern="count_dense"))
        return ModelConfig(
            name=f"{self.backbone}-{self.task_structure}-{self.bias}-{objective}",
            model_cls=cls,
            model_args={**args, "output_channels": tasks},
            pretrained=pretrained,
            freeze=freeze,
            loss_cls=loss_cls,
            loss_args=loss_args,
            metrics_cls=_METRICS[metrics],
            metrics_args=metrics_args,
            count_pseudocount=self.count_pseudocount,
        )
