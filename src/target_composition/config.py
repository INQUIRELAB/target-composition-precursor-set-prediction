"""Explicit `time_verified_canonical` configuration for the K=300 target-composition generator.

The configuration is read only from configs/time_verified_canonical.yaml relative to this
package root. Paths are repository-relative so the package can be cloned or copied anywhere.

Every training section is parsed into a frozen dataclass whose fields must all be present
with the right type; unknown keys and unsupported choices are rejected. Nothing that
affects training is taken from a library default.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

# Package root: src/target_composition/config.py -> parents[2]
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "time_verified_canonical.yaml"
CONFIG_NAME = "time_verified_canonical"
INPUT_ROOT = ROOT / "artifacts" / "time_verified_canonical"
OUTPUT_PARENT = ROOT / "outputs"
FORBIDDEN_ROOTS: tuple[Path, ...] = ()
TRAINING_SPLITS = ("train", "validation")
SPECIAL_TOKEN_ORDER = ("PAD", "SOS", "EOS")
TOP_LEVEL_KEYS = frozenset(
    {
        "name", "frozen_manifests", "vocabulary", "expected", "training_splits", "test_artifacts",
        "sequence", "protocol", "model", "initialization", "loss", "optimizer", "batching",
        "gradient_clipping", "scheduler", "stopping", "checkpoint", "determinism", "rng",
        "environment", "seeds", "smoke", "output_root",
    }
)


class ConfigError(ValueError):
    """The configuration is missing, malformed or points outside the canonical trees."""


def _choice(field: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ConfigError(f"{field}: {value!r} is not supported; expected one of {list(allowed)}")


def _require(field: str, ok: bool, message: str) -> None:
    if not ok:
        raise ConfigError(f"{field}: {message}")


@dataclass(frozen=True)
class PinnedFile:
    path: Path
    sha256: str


@dataclass(frozen=True)
class SplitFiles:
    name: str
    cohort: Path
    features: Path
    reaction_ids: Path
    rows: int


@dataclass(frozen=True)
class ModelConfig:
    d_model: int
    nhead: int
    num_encoder_layers: int
    num_decoder_layers: int
    dim_feedforward: int
    dropout: float
    activation: str
    norm_first: bool
    layer_norm_eps: float

    def __post_init__(self):
        for name in ("d_model", "nhead", "num_encoder_layers", "num_decoder_layers", "dim_feedforward"):
            _require(f"model.{name}", getattr(self, name) > 0, "must be positive")
        _require("model.d_model", self.d_model % self.nhead == 0, "must be divisible by nhead")
        _require("model.d_model", self.d_model % 2 == 0, "must be even for sinusoidal positions")
        _require("model.dropout", 0.0 <= self.dropout < 1.0, "must be in [0, 1)")
        _choice("model.activation", self.activation, ("relu", "gelu"))
        _require("model.layer_norm_eps", self.layer_norm_eps > 0, "must be positive")


@dataclass(frozen=True)
class InitConfig:
    matrix_weights: str
    matrix_gain: float
    biases: str
    embedding: str
    embedding_std: float
    pad_embedding_row: str
    layer_norm_weight: str
    layer_norm_bias: str

    def __post_init__(self):
        _choice("initialization.matrix_weights", self.matrix_weights, ("xavier_uniform",))
        _require("initialization.matrix_gain", self.matrix_gain > 0, "must be positive")
        _choice("initialization.biases", self.biases, ("zeros",))
        _choice("initialization.embedding", self.embedding, ("normal",))
        _require("initialization.embedding_std", self.embedding_std > 0, "must be positive")
        _choice("initialization.pad_embedding_row", self.pad_embedding_row, ("zeros",))
        _choice("initialization.layer_norm_weight", self.layer_norm_weight, ("ones",))
        _choice("initialization.layer_norm_bias", self.layer_norm_bias, ("zeros",))


@dataclass(frozen=True)
class LossConfig:
    focal_gamma: float
    class_weighting: str
    normalization: str

    def __post_init__(self):
        _require("loss.focal_gamma", self.focal_gamma >= 0, "must be non-negative")
        _choice("loss.class_weighting", self.class_weighting, ("none",))
        _choice("loss.normalization", self.normalization, ("mean_over_non_pad_target_tokens",))


@dataclass(frozen=True)
class OptimizerConfig:
    name: str
    lr: float
    betas: tuple[float, float]
    eps: float
    weight_decay: float
    weight_decay_scope: str
    amsgrad: bool
    implementation: str

    def __post_init__(self):
        _choice("optimizer.name", self.name, ("AdamW",))
        _require("optimizer.lr", self.lr > 0, "must be positive")
        _require("optimizer.betas", all(0.0 <= b < 1.0 for b in self.betas), "each beta must be in [0, 1)")
        _require("optimizer.eps", self.eps > 0, "must be positive")
        _require("optimizer.weight_decay", self.weight_decay >= 0, "must be non-negative")
        _choice("optimizer.weight_decay_scope", self.weight_decay_scope, ("all_parameters",))
        _choice("optimizer.implementation", self.implementation, ("foreach", "for_loop"))


@dataclass(frozen=True)
class BatchingConfig:
    train_batch_size: int
    validation_batch_size: int
    gradient_accumulation_steps: int
    shuffle_train: bool
    drop_last: bool
    num_workers: int

    def __post_init__(self):
        _require("batching.train_batch_size", self.train_batch_size > 0, "must be positive")
        _require("batching.validation_batch_size", self.validation_batch_size > 0, "must be positive")
        _require(
            "batching.gradient_accumulation_steps",
            self.gradient_accumulation_steps == 1,
            "only 1 (one optimizer step per batch) is implemented",
        )
        _require("batching.shuffle_train", self.shuffle_train, "the training cohort must be shuffled")
        _require("batching.num_workers", self.num_workers == 0, "must be 0 so batch order is in-process")


@dataclass(frozen=True)
class GradClipConfig:
    max_norm: float
    norm_type: float
    error_if_nonfinite: bool
    implementation: str

    def __post_init__(self):
        _require("gradient_clipping.max_norm", self.max_norm > 0, "must be positive")
        _require("gradient_clipping.norm_type", self.norm_type > 0, "must be positive")
        _require("gradient_clipping.error_if_nonfinite", self.error_if_nonfinite, "must be true")
        _choice("gradient_clipping.implementation", self.implementation, ("foreach", "for_loop"))


@dataclass(frozen=True)
class SchedulerConfig:
    name: str
    monitor: str
    mode: str
    factor: float
    patience: int
    threshold: float
    threshold_mode: str
    cooldown: int
    min_lr: float
    eps: float
    step_frequency: str
    warmup: str

    def __post_init__(self):
        _choice("scheduler.name", self.name, ("ReduceLROnPlateau",))
        _choice("scheduler.monitor", self.monitor, ("validation_loss",))
        _choice("scheduler.mode", self.mode, ("min",))
        _require("scheduler.factor", 0.0 < self.factor < 1.0, "must be in (0, 1)")
        _require("scheduler.patience", self.patience >= 0, "must be non-negative")
        _require("scheduler.threshold", self.threshold >= 0, "must be non-negative")
        _choice("scheduler.threshold_mode", self.threshold_mode, ("abs", "rel"))
        _require("scheduler.cooldown", self.cooldown >= 0, "must be non-negative")
        _require("scheduler.min_lr", self.min_lr >= 0, "must be non-negative")
        _require("scheduler.eps", self.eps >= 0, "must be non-negative")
        _choice("scheduler.step_frequency", self.step_frequency, ("epoch",))
        _choice("scheduler.warmup", self.warmup, ("none",))


@dataclass(frozen=True)
class StoppingConfig:
    max_epochs: int
    metric: str
    mode: str
    patience: int
    min_delta: float
    min_delta_mode: str

    def __post_init__(self):
        _require("stopping.max_epochs", self.max_epochs > 0, "must be positive")
        _choice("stopping.metric", self.metric, ("validation_loss",))
        _choice("stopping.mode", self.mode, ("min",))
        _require("stopping.patience", self.patience > 0, "must be positive")
        _require("stopping.min_delta", self.min_delta >= 0, "must be non-negative")
        _choice("stopping.min_delta_mode", self.min_delta_mode, ("abs",))


@dataclass(frozen=True)
class CheckpointConfig:
    selection_metric: str
    selection_rule: str
    resume_state_frequency: str

    def __post_init__(self):
        _choice("checkpoint.selection_metric", self.selection_metric, ("validation_loss",))
        _choice(
            "checkpoint.selection_rule",
            self.selection_rule,
            ("earliest_epoch_improving_running_best_by_min_delta",),
        )
        _choice("checkpoint.resume_state_frequency", self.resume_state_frequency, ("epoch",))


@dataclass(frozen=True)
class DeterminismConfig:
    cublas_workspace_config: str
    use_deterministic_algorithms: bool
    cudnn_benchmark: bool
    cudnn_deterministic: bool
    allow_tf32: bool
    float32_matmul_precision: str
    mixed_precision: str

    def __post_init__(self):
        _choice("determinism.cublas_workspace_config", self.cublas_workspace_config, (":4096:8", ":16:8"))
        _require("determinism.use_deterministic_algorithms", self.use_deterministic_algorithms, "must be true")
        _require("determinism.cudnn_benchmark", not self.cudnn_benchmark, "must be false")
        _require("determinism.cudnn_deterministic", self.cudnn_deterministic, "must be true")
        _require("determinism.allow_tf32", not self.allow_tf32, "must be false")
        _choice("determinism.float32_matmul_precision", self.float32_matmul_precision, ("highest",))
        _choice("determinism.mixed_precision", self.mixed_precision, ("none",))


RNG_STREAMS = ("initialization", "dropout", "train_shuffle")


@dataclass(frozen=True)
class RngConfig:
    seed_derivation: str
    streams: dict[str, int]

    def __post_init__(self):
        _choice("rng.seed_derivation", self.seed_derivation, ("numpy_seed_sequence",))
        _require("rng.streams", set(self.streams) == set(RNG_STREAMS), f"must define exactly {list(RNG_STREAMS)}")
        ids = list(self.streams.values())
        _require(
            "rng.streams",
            all(isinstance(i, int) and not isinstance(i, bool) and i > 0 for i in ids) and len(set(ids)) == len(ids),
            "stream ids must be distinct positive integers",
        )


@dataclass(frozen=True)
class EnvironmentConfig:
    python_prefix: str
    python: str
    torch: str
    cuda: str
    cudnn: int
    numpy: str
    pandas: str
    pyarrow: str
    device_name: str


@dataclass(frozen=True)
class SmokeConfig:
    seed: int
    train_rows: int
    validation_rows: int
    batch_size: int
    epochs: int


@dataclass(frozen=True)
class CanonicalConfig:
    source: Path
    name: str
    protocol_version: int
    manifests: dict[str, PinnedFile]
    vocabulary: PinnedFile
    vocab_k: int
    expected: dict[str, int]
    splits: dict[str, SplitFiles]
    test_artifacts: tuple[Path, ...]
    special_token_order: tuple[str, ...]
    max_total_length: int
    model: ModelConfig
    init: InitConfig
    loss: LossConfig
    optimizer: OptimizerConfig
    batching: BatchingConfig
    grad_clip: GradClipConfig
    scheduler: SchedulerConfig
    stopping: StoppingConfig
    checkpoint: CheckpointConfig
    determinism: DeterminismConfig
    rng: RngConfig
    environment: EnvironmentConfig
    seeds: tuple[int, ...]
    smoke: SmokeConfig
    output_root: Path

    @property
    def feature_dim(self) -> int:
        return self.expected["feature_dim"]

    @property
    def focal_gamma(self) -> float:
        return self.loss.focal_gamma

    @property
    def protocol_root(self) -> Path:
        return self.output_root / f"protocol_v{self.protocol_version}"

    def split(self, name: str) -> SplitFiles:
        if name not in TRAINING_SPLITS:
            raise ConfigError(
                f"split {name!r} is not a training split; only {TRAINING_SPLITS} may be loaded "
                "by the generator trainer"
            )
        return self.splits[name]


def _is_within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _resolve(raw: Any, field: str, parent: Path) -> Path:
    if not isinstance(raw, str) or not raw:
        raise ConfigError(f"{field}: expected a non-empty relative path, got {raw!r}")
    rel = Path(raw)
    if rel.is_absolute():
        raise ConfigError(f"{field}: paths must be relative to the repository root, got {raw}")
    path = (ROOT / rel).resolve()
    for forbidden in FORBIDDEN_ROOTS:
        if _is_within(path, forbidden.resolve()):
            raise ConfigError(f"{field}: {raw} points into the non-canonical tree {forbidden}")
    if not _is_within(path, parent.resolve()):
        raise ConfigError(f"{field}: {raw} is outside {parent.relative_to(ROOT)}")
    return path


def _pinned(raw: dict, field: str) -> PinnedFile:
    sha = raw.get("sha256")
    if not (isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)):
        raise ConfigError(f"{field}.sha256: expected a lowercase 64-character hex digest")
    return PinnedFile(_resolve(raw.get("path"), f"{field}.path", INPUT_ROOT), sha)


def _section(data: dict, key: str) -> dict:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"missing mapping section {key!r}")
    return value


def _coerce(value: Any, hint: Any, field: str) -> Any:
    """Check a YAML value against a dataclass field type; ints are accepted for floats."""
    origin = typing.get_origin(hint)
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{field}: expected a boolean, got {value!r}")
        return value
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{field}: expected an integer, got {value!r}")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ConfigError(f"{field}: expected a finite number, got {value!r}")
        return float(value)
    if hint is str:
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{field}: expected a non-empty string, got {value!r}")
        return value
    if origin is tuple:
        args = typing.get_args(hint)
        if not isinstance(value, list) or len(value) != len(args):
            raise ConfigError(f"{field}: expected a list of {len(args)} values, got {value!r}")
        return tuple(_coerce(v, a, f"{field}[{i}]") for i, (v, a) in enumerate(zip(value, args)))
    if origin is dict:
        key_type, value_type = typing.get_args(hint)
        if not isinstance(value, dict) or not value:
            raise ConfigError(f"{field}: expected a non-empty mapping, got {value!r}")
        return {
            _coerce(k, key_type, f"{field} key"): _coerce(v, value_type, f"{field}.{k}") for k, v in value.items()
        }
    raise TypeError(f"unsupported field type {hint!r} for {field}")


def _typed(cls, raw: dict, field: str):
    """Build a frozen section dataclass; every key must be present, typed and known."""
    if not isinstance(raw, dict):
        raise ConfigError(f"{field}: expected a mapping")
    names = [f.name for f in fields(cls)]
    missing = [n for n in names if n not in raw]
    extra = sorted(set(raw) - set(names))
    if missing or extra:
        raise ConfigError(f"{field}: missing keys {missing}, unexpected keys {extra}")
    hints = typing.get_type_hints(cls)
    return cls(**{n: _coerce(raw[n], hints[n], f"{field}.{n}") for n in names})


def load_config(path: Path = DEFAULT_CONFIG) -> CanonicalConfig:
    path = Path(path).resolve()
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ConfigError(f"{path} does not contain a mapping")
    if data.get("name") != CONFIG_NAME:
        raise ConfigError(f"configuration name must be {CONFIG_NAME!r}, got {data.get('name')!r}")
    unknown = sorted(set(data) - TOP_LEVEL_KEYS)
    missing = sorted(TOP_LEVEL_KEYS - set(data))
    if unknown or missing:
        raise ConfigError(f"top-level keys: missing {missing}, unexpected {unknown}")

    protocol = _section(data, "protocol")
    version = protocol.get("version")
    if set(protocol) != {"version"} or isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ConfigError("protocol must contain exactly a positive integer 'version'")

    manifests = {
        key: _pinned(raw, f"frozen_manifests.{key}")
        for key, raw in _section(data, "frozen_manifests").items()
    }
    required_manifests = {"split", "generator_cohort", "evaluation_policy", "features"}
    if set(manifests) != required_manifests:
        raise ConfigError(f"frozen_manifests must be exactly {sorted(required_manifests)}")

    vocab_raw = _section(data, "vocabulary")
    vocab_k = vocab_raw.get("k")
    if vocab_k != 300:
        raise ConfigError(f"vocabulary.k must be 300 for the canonical K=300 generator, got {vocab_k}")

    splits_raw = _section(data, "training_splits")
    if set(splits_raw) != set(TRAINING_SPLITS):
        raise ConfigError(f"training_splits must be exactly {TRAINING_SPLITS}, got {sorted(splits_raw)}")
    splits = {}
    for name in TRAINING_SPLITS:
        raw = splits_raw[name]
        rows = raw.get("rows")
        if not isinstance(rows, int) or rows <= 0:
            raise ConfigError(f"training_splits.{name}.rows must be a positive integer")
        splits[name] = SplitFiles(
            name=name,
            cohort=_resolve(raw.get("cohort"), f"training_splits.{name}.cohort", INPUT_ROOT),
            features=_resolve(raw.get("features"), f"training_splits.{name}.features", INPUT_ROOT),
            reaction_ids=_resolve(
                raw.get("reaction_ids"), f"training_splits.{name}.reaction_ids", INPUT_ROOT
            ),
            rows=rows,
        )

    test_raw = data.get("test_artifacts")
    if not isinstance(test_raw, list) or not test_raw:
        raise ConfigError("test_artifacts must be a non-empty list")
    test_artifacts = tuple(
        _resolve(p, f"test_artifacts[{i}]", INPUT_ROOT) for i, p in enumerate(test_raw)
    )
    training_files = {p for s in splits.values() for p in (s.cohort, s.features, s.reaction_ids)}
    if training_files & set(test_artifacts):
        raise ConfigError("a training split file is also listed as a test artifact")

    seq = _section(data, "sequence")
    order = tuple(seq.get("special_token_order") or ())
    if order != SPECIAL_TOKEN_ORDER:
        raise ConfigError(f"sequence.special_token_order must be {list(SPECIAL_TOKEN_ORDER)}")
    max_len = seq.get("max_total_length")
    if max_len != 15:
        raise ConfigError(f"sequence.max_total_length must be 15, got {max_len}")

    expected = _section(data, "expected")
    for key in (
        "evaluation_policy_version",
        "primary_test_rows",
        "test_fully_iv_k300_rows",
        "test_oov_k300_rows",
        "validation_fully_iv_k300_rows",
        "feature_dim",
    ):
        if not isinstance(expected.get(key), int):
            raise ConfigError(f"expected.{key} must be an integer")

    seeds = data.get("seeds")
    if not (isinstance(seeds, list) and seeds and all(isinstance(s, int) and not isinstance(s, bool) for s in seeds)):
        raise ConfigError("seeds must be a non-empty list of integers")
    if len(set(seeds)) != len(seeds):
        raise ConfigError("seeds must be distinct")
    if any(not 0 <= s < 2**32 for s in seeds):
        raise ConfigError("seeds must lie in [0, 2**32)")

    model = _typed(ModelConfig, _section(data, "model"), "model")
    init = _typed(InitConfig, _section(data, "initialization"), "initialization")
    stopping = _typed(StoppingConfig, _section(data, "stopping"), "stopping")
    scheduler = _typed(SchedulerConfig, _section(data, "scheduler"), "scheduler")
    if (scheduler.threshold, scheduler.threshold_mode) != (stopping.min_delta, stopping.min_delta_mode):
        raise ConfigError(
            "scheduler.threshold/threshold_mode must equal stopping.min_delta/min_delta_mode so the "
            "learning-rate plateau, early stopping and checkpoint selection share one improvement rule"
        )

    return CanonicalConfig(
        source=path,
        name=CONFIG_NAME,
        protocol_version=version,
        manifests=manifests,
        vocabulary=_pinned(vocab_raw, "vocabulary"),
        vocab_k=vocab_k,
        expected={k: int(v) for k, v in expected.items()},
        splits=splits,
        test_artifacts=test_artifacts,
        special_token_order=order,
        max_total_length=max_len,
        model=model,
        init=init,
        loss=_typed(LossConfig, _section(data, "loss"), "loss"),
        optimizer=_typed(OptimizerConfig, _section(data, "optimizer"), "optimizer"),
        batching=_typed(BatchingConfig, _section(data, "batching"), "batching"),
        grad_clip=_typed(GradClipConfig, _section(data, "gradient_clipping"), "gradient_clipping"),
        scheduler=scheduler,
        stopping=stopping,
        checkpoint=_typed(CheckpointConfig, _section(data, "checkpoint"), "checkpoint"),
        determinism=_typed(DeterminismConfig, _section(data, "determinism"), "determinism"),
        rng=_typed(RngConfig, _section(data, "rng"), "rng"),
        environment=_typed(EnvironmentConfig, _section(data, "environment"), "environment"),
        seeds=tuple(seeds),
        smoke=_typed(SmokeConfig, _section(data, "smoke"), "smoke"),
        output_root=_resolve(data.get("output_root"), "output_root", OUTPUT_PARENT),
    )


def rel(path: Path) -> str:
    """Repository-relative POSIX path for manifests and reports."""
    return Path(path).resolve().relative_to(ROOT).as_posix()
