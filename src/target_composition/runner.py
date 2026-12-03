"""Start or resume one seed's training inside an already-verified run directory.

The caller is responsible for the protocol/environment/artifact gates and for running
this inside an `ArtifactAccessMonitor`; this module owns model construction, exact
state restoration and the per-epoch commit.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from .config import CanonicalConfig
from .data import SplitData
from .run_state import CommittedState, RunDirectory, capture_rng, check_restored_hyperparameters, restore_rng
from .training import (
    RunState,
    assert_finite_parameters,
    build_model,
    fit,
    make_optimizer,
    make_scheduler,
    make_train_loader,
    make_validation_loader,
    seed_global_rngs,
    token_spec,
)


def execute(
    config: CanonicalConfig,
    train: SplitData,
    validation: SplitData,
    run: RunDirectory,
    seed: int,
    device: torch.device,
    log: Callable[[str], None],
    *,
    committed: CommittedState | None,
    before_commit: Callable[[RunState], None] | None = None,
    after_commit: Callable[[RunState], None] | None = None,
    max_epochs: int | None = None,
) -> RunState:
    """Train from scratch (committed is None) or from the committed state, to completion.

    A fresh run commits an epoch-0 state before training, so resuming from any committed
    epoch, including 0, restores bit-identical model, optimizer, scheduler and RNG state.
    `before_commit` may veto a commit by raising (used for access checks);
    `after_commit` observes each committed state.
    """
    spec = token_spec(config)
    seed_global_rngs(seed, config.rng)
    model = build_model(config, spec, device, seed)
    optimizer = make_optimizer(model, config.optimizer)
    scheduler = make_scheduler(optimizer, config.scheduler)
    train_loader = make_train_loader(config, train, seed)
    val_loader = make_validation_loader(config, validation)

    def commit(state: RunState, improved: bool) -> None:
        if before_commit is not None:
            before_commit(state)
        run.commit(model=model, optimizer=optimizer, scheduler=scheduler, run_state=state,
                   improved=improved, rng=capture_rng(device, train_loader.generator))
        if after_commit is not None:
            after_commit(state)

    if committed is None:
        state = RunState()
        commit(state, improved=False)
    else:
        payload = committed.state
        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        check_restored_hyperparameters(optimizer, scheduler, config)
        assert_finite_parameters(model)
        restore_rng(payload["rng"], device, train_loader.generator)
        state = committed.run_state
        log(f"resumed from committed epoch {state.epoch}")
    return fit(model, optimizer, scheduler, train_loader, val_loader, spec, config, state, device, log,
               on_epoch_end=commit, max_epochs=max_epochs)
