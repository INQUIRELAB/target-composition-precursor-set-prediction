"""Training loop for the canonical target-composition generator.

Training uses only the generator-train cohort; model selection (early stopping,
learning-rate plateau, checkpoint choice) uses only the generator-validation loss.
Every hyperparameter comes from the validated configuration; no optimizer, scheduler,
clipping or initialization argument is left to a library default.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import CanonicalConfig, DeterminismConfig, GradClipConfig, OptimizerConfig, RngConfig, SchedulerConfig
from .data import SplitData, TargetCompositionDataset
from .model import TargetCompositionGenerator, initialize_parameters, masked_token_loss
from .sequences import TokenSpec, teacher_forcing_pair


class NonFiniteError(FloatingPointError):
    """A loss, gradient or parameter became NaN or Inf."""


def token_spec(config: CanonicalConfig) -> TokenSpec:
    return TokenSpec(num_labels=config.vocab_k, max_total_length=config.max_total_length)


def require_cuda(gpu: int) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA GPU is required for the target-composition generator; none is visible")
    if not 0 <= gpu < torch.cuda.device_count():
        raise RuntimeError(f"--gpu {gpu} is not one of the {torch.cuda.device_count()} visible CUDA devices")
    torch.cuda.set_device(gpu)
    return torch.device(f"cuda:{gpu}")


def derive_seed(seed: int, stream: int) -> int:
    """63-bit seed for one RNG stream of a run, from numpy SeedSequence(entropy=seed, spawn_key=(stream,))."""
    words = np.random.SeedSequence(entropy=seed, spawn_key=(stream,)).generate_state(2, dtype=np.uint32)
    return ((int(words[0]) << 32) | int(words[1])) & ((1 << 63) - 1)


def stream_seeds(seed: int, rng: RngConfig) -> dict[str, int]:
    return {name: derive_seed(seed, stream) for name, stream in sorted(rng.streams.items())}


def configure_determinism(cfg: DeterminismConfig) -> None:
    """Force deterministic kernels and full-precision float32 (raises if a kernel has none)."""
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != cfg.cublas_workspace_config:
        raise RuntimeError(
            f"set CUBLAS_WORKSPACE_CONFIG={cfg.cublas_workspace_config} before CUDA initialises; "
            "deterministic cuBLAS kernels require it"
        )
    if torch.get_default_dtype() != torch.float32:
        raise RuntimeError(f"default dtype is {torch.get_default_dtype()}; parameters must be created in float32")
    torch.use_deterministic_algorithms(cfg.use_deterministic_algorithms, warn_only=False)
    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    torch.backends.cudnn.deterministic = cfg.cudnn_deterministic
    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.allow_tf32
    torch.set_float32_matmul_precision(cfg.float32_matmul_precision)


def seed_global_rngs(seed: int, rng: RngConfig) -> None:
    """Seed Python, NumPy and the torch CPU/CUDA default generators (CUDA drives dropout)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(derive_seed(seed, rng.streams["dropout"]))


def build_model(
    config: CanonicalConfig, spec: TokenSpec, device: torch.device, seed: int
) -> TargetCompositionGenerator:
    """Construct on CPU, initialize every parameter from the run's initialization stream, then move."""
    model = TargetCompositionGenerator(config.feature_dim, spec, config.model)
    generator = torch.Generator(device="cpu").manual_seed(derive_seed(seed, config.rng.streams["initialization"]))
    initialize_parameters(model, config.init, generator)
    return model.to(device)


def make_loader(
    split: SplitData, batch_size: int, *, shuffle: bool, drop_last: bool, generator_seed: int | None = None
) -> DataLoader:
    if shuffle == (generator_seed is None):
        raise ValueError("a shuffled loader needs a generator seed and an ordered loader must not have one")
    generator = torch.Generator(device="cpu").manual_seed(generator_seed) if shuffle else None
    return DataLoader(
        TargetCompositionDataset(split),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        drop_last=drop_last,
    )


def make_train_loader(config: CanonicalConfig, split: SplitData, seed: int, batch_size: int | None = None) -> DataLoader:
    return make_loader(
        split,
        config.batching.train_batch_size if batch_size is None else batch_size,
        shuffle=config.batching.shuffle_train,
        drop_last=config.batching.drop_last,
        generator_seed=derive_seed(seed, config.rng.streams["train_shuffle"]),
    )


def make_validation_loader(config: CanonicalConfig, split: SplitData, batch_size: int | None = None) -> DataLoader:
    return make_loader(
        split,
        config.batching.validation_batch_size if batch_size is None else batch_size,
        shuffle=False,
        drop_last=False,
    )


def make_optimizer(model: torch.nn.Module, cfg: OptimizerConfig) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=cfg.betas,
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
        amsgrad=cfg.amsgrad,
        foreach=cfg.implementation == "foreach",
        fused=False,
        maximize=False,
        capturable=False,
        differentiable=False,
    )


def make_scheduler(optimizer: torch.optim.Optimizer, cfg: SchedulerConfig):
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=cfg.mode,
        factor=cfg.factor,
        patience=cfg.patience,
        threshold=cfg.threshold,
        threshold_mode=cfg.threshold_mode,
        cooldown=cfg.cooldown,
        min_lr=cfg.min_lr,
        eps=cfg.eps,
    )


def batch_loss(model, batch, spec: TokenSpec, gamma: float, device: torch.device):
    features, sequences, _ = batch
    features = features.to(device, non_blocking=True)
    decoder_input, target = teacher_forcing_pair(sequences.to(device, non_blocking=True), spec)
    logits = model(features, decoder_input)
    loss = masked_token_loss(logits, target, spec.pad_id, gamma)
    return loss, int((target != spec.pad_id).sum())


def train_step(model, optimizer, batch, spec: TokenSpec, gamma: float, clip: GradClipConfig, device) -> dict:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, n_tokens = batch_loss(model, batch, spec, gamma, device)
    if not torch.isfinite(loss):
        raise NonFiniteError(f"non-finite training loss {loss.item()}")
    loss.backward()
    missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    if missing:
        raise RuntimeError(f"parameters received no gradient: {missing[:5]}")
    try:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            clip.max_norm,
            norm_type=clip.norm_type,
            error_if_nonfinite=clip.error_if_nonfinite,
            foreach=clip.implementation == "foreach",
        )
    except RuntimeError as exc:
        if "non-finite" in str(exc):
            raise NonFiniteError(f"non-finite gradient norm: {exc}") from exc
        raise
    optimizer.step()
    return {"loss": float(loss.detach()), "tokens": n_tokens, "grad_norm": float(grad_norm)}


@torch.no_grad()
def evaluate(model, loader: DataLoader, spec: TokenSpec, gamma: float, device) -> dict:
    """Token-weighted mean loss over the whole loader (independent of batch boundaries)."""
    model.eval()
    total, tokens = 0.0, 0
    for batch in loader:
        loss, n_tokens = batch_loss(model, batch, spec, gamma, device)
        if not torch.isfinite(loss):
            raise NonFiniteError(f"non-finite validation loss {loss.item()}")
        total += float(loss) * n_tokens
        tokens += n_tokens
    return {"loss": total / tokens, "tokens": tokens}


def train_epoch(model, optimizer, loader, spec, gamma, clip: GradClipConfig, device) -> dict:
    total, tokens, max_norm, steps = 0.0, 0, 0.0, 0
    for batch in loader:
        step = train_step(model, optimizer, batch, spec, gamma, clip, device)
        total += step["loss"] * step["tokens"]
        tokens += step["tokens"]
        max_norm = max(max_norm, step["grad_norm"])
        steps += 1
    return {"loss": total / tokens, "tokens": tokens, "steps": steps, "max_grad_norm": max_norm}


@torch.no_grad()
def assert_finite_parameters(model: torch.nn.Module) -> None:
    bad = [name for name, p in model.named_parameters() if not bool(torch.isfinite(p).all())]
    if bad:
        raise NonFiniteError(f"non-finite parameters after optimizer step: {bad[:5]}")


def state_digest(model: torch.nn.Module) -> str:
    """sha256 over parameter bytes in state-dict order (bitwise determinism check)."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


STOP_EARLY = "early_stopping"
STOP_MAX_EPOCHS = "max_epochs"


@dataclass
class RunState:
    """Model-selection state after `epoch` completed epochs (0 = before training)."""

    epoch: int = 0
    best_val_loss: float | None = None
    best_epoch: int = 0
    bad_epochs: int = 0
    stop_reason: str | None = None
    history: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "RunState":
        return cls(**raw)

    def summary(self) -> dict:
        return {k: v for k, v in self.as_dict().items() if k != "history"}


def fit(
    model,
    optimizer: torch.optim.Optimizer,
    scheduler,
    train_loader: DataLoader,
    val_loader: DataLoader,
    spec: TokenSpec,
    config: CanonicalConfig,
    state: RunState,
    device: torch.device,
    log: Callable[[str], None],
    on_epoch_end: Callable[[RunState, bool], None],
    max_epochs: int | None = None,
) -> RunState:
    """Train until early stopping or `max_epochs`, resuming from `state`.

    Validation loss alone drives the learning-rate plateau, early stopping and the
    checkpoint choice, with one improvement rule: val < best - min_delta (absolute).
    `on_epoch_end` persists the state and, when `improved`, the new best weights.
    """
    stop = config.stopping
    max_epochs = stop.max_epochs if max_epochs is None else max_epochs
    gamma = config.loss.focal_gamma
    while state.stop_reason is None:
        epoch = state.epoch + 1
        lr_used = optimizer.param_groups[0]["lr"]
        tr = train_epoch(model, optimizer, train_loader, spec, gamma, config.grad_clip, device)
        va = evaluate(model, val_loader, spec, gamma, device)
        assert_finite_parameters(model)
        scheduler.step(va["loss"])
        best = math.inf if state.best_val_loss is None else state.best_val_loss
        improved = va["loss"] < best - stop.min_delta
        if improved:
            state.best_val_loss, state.best_epoch, state.bad_epochs = va["loss"], epoch, 0
        else:
            state.bad_epochs += 1
        if state.bad_epochs >= stop.patience:
            state.stop_reason = STOP_EARLY
        elif epoch >= max_epochs:
            state.stop_reason = STOP_MAX_EPOCHS
        state.epoch = epoch
        state.history.append(
            {
                "epoch": epoch,
                "train_loss": tr["loss"],
                "train_tokens": tr["tokens"],
                "train_steps": tr["steps"],
                "max_grad_norm": tr["max_grad_norm"],
                "val_loss": va["loss"],
                "val_tokens": va["tokens"],
                "lr": lr_used,
                "lr_after_scheduler": optimizer.param_groups[0]["lr"],
                "improved": improved,
                "bad_epochs": state.bad_epochs,
            }
        )
        log(
            f"epoch {epoch}: train={tr['loss']:.6f} val={va['loss']:.6f} "
            f"max_grad_norm={tr['max_grad_norm']:.4f} lr={lr_used:.2e}{' [best]' if improved else ''}"
        )
        on_epoch_end(state, improved)
    log(f"stopped ({state.stop_reason}) after epoch {state.epoch}; best val={state.best_val_loss} at epoch {state.best_epoch}")
    return state
