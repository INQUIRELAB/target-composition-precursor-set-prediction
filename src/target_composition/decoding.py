"""Frozen decoding rules for the K=300 target-composition generator.

Every rule below is recorded verbatim in the resolved evaluation protocol. Changing any
rule changes that protocol's sha256. Decoding is deterministic under the training
determinism pins: model.eval(), float32, no dropout sampling, fixed batch order, and
explicit tie-breaks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from .model import TargetCompositionGenerator
from .sequences import TokenSpec

ModeName = Literal["greedy", "beam"]


@dataclass(frozen=True)
class DecodingRules:
    """Complete decoding contract for greedy and beam search (no chemistry reranking)."""

    max_total_length: int = 15
    beam_width: int = 10
    modes: tuple[str, ...] = ("greedy", "beam")
    length_penalty: str = "none"
    score: str = "sum_of_log_softmax_probabilities"
    allowed_tokens: str = (
        "at each step: unused precursor labels 0..K-1 that are strictly greater than the "
        "last emitted label (all labels 0..K-1 when none have been emitted yet), plus EOS "
        "once at least one label has been emitted; SOS and PAD are never allowed"
    )
    ascending_constraint: str = (
        "next label must be strictly greater than the previous label, matching the "
        "training encoding SOS + ascending labels + EOS"
    )
    duplicate_token_handling: str = (
        "hard-masked: a label already present in the hypothesis cannot be selected; the "
        "ascending constraint alone also forbids duplicates"
    )
    eos_handling: str = (
        "EOS may be selected only after at least one precursor label; selecting EOS "
        "completes the hypothesis and stops expansion; hypotheses that never emit EOS "
        "before max_total_length are incomplete"
    )
    incomplete_sequences: str = (
        "discarded: a hypothesis that reaches max_total_length without EOS is not a valid "
        "prediction (abstention); it receives score credit 0 under the canonical-set scorer"
    )
    empty_set: str = "forbidden: EOS is masked until at least one label has been emitted"
    beam_expansion: str = (
        "each active hypothesis proposes its top-`beam_width` allowed next tokens; all "
        "proposals are pooled; the top-`beam_width` by score are retained; completed "
        "hypotheses are held aside and do not expand further"
    )
    beam_ranking: str = (
        "higher sum-of-log-prob score first; ties broken by fewer tokens (including SOS "
        "and EOS), then by lexicographically smaller token-id sequence"
    )
    greedy_rule: str = (
        "equivalent to beam_width=1: at each step select the allowed token with the "
        "highest log-probability; ties broken by the smaller token id"
    )
    chemistry_reranking: str = "none; disabled for this protocol"
    output: str = (
        "prediction is the frozenset of composition keys for the emitted label indices, "
        "or None when decoding abstains (incomplete / no finished hypothesis)"
    )
    scorer: str = "scripts/canonical_set_scoring.py"

    def as_dict(self) -> dict:
        payload = asdict(self)
        # JSON has no tuples; freeze/compare using lists so round-trips match.
        payload["modes"] = list(payload["modes"])
        return payload


DEFAULT_DECODING_RULES = DecodingRules()


def _rank_key(score: float, tokens: tuple[int, ...]) -> tuple:
    """Sort key: higher score, then fewer tokens, then lexicographically smaller ids."""
    return (-score, len(tokens), tokens)


def _allowed_token_ids(spec: TokenSpec, tokens: list[int]) -> list[int]:
    """Return sorted allowed next-token ids under the frozen rules."""
    if not tokens or tokens[0] != spec.sos_id:
        raise ValueError("hypothesis must start with SOS")
    if spec.pad_id in tokens or tokens.count(spec.sos_id) != 1:
        raise ValueError("hypothesis contains PAD or repeated SOS")
    if spec.eos_id in tokens:
        raise ValueError("completed hypothesis cannot expand")
    if len(tokens) >= spec.max_total_length:
        return []
    labels = [t for t in tokens[1:] if 0 <= t < spec.num_labels]
    # Final sequence position: only EOS is legal, and only when a label exists.
    if len(tokens) + 1 >= spec.max_total_length:
        return [spec.eos_id] if labels else []
    start = (labels[-1] + 1) if labels else 0
    allowed = list(range(start, spec.num_labels))
    if labels:
        allowed.append(spec.eos_id)
    return allowed


def _masked_log_probs(logits: torch.Tensor, allowed: list[int]) -> torch.Tensor:
    """Return log-softmax over vocab with disallowed positions set to -inf."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    if not allowed:
        return torch.full_like(log_probs, float("-inf"))
    mask = torch.full_like(log_probs, float("-inf"))
    idx = torch.tensor(allowed, device=logits.device, dtype=torch.long)
    mask[idx] = log_probs[idx]
    return mask


def _finalize_labels(tokens: list[int], spec: TokenSpec) -> tuple[int, ...] | None:
    if not tokens or tokens[0] != spec.sos_id or spec.eos_id not in tokens:
        return None
    eos_at = tokens.index(spec.eos_id)
    body = tokens[1:eos_at]
    if not body or any(not 0 <= t < spec.num_labels for t in body):
        return None
    if body != sorted(set(body)):
        return None
    return tuple(body)


@torch.no_grad()
def greedy_decode(
    model: TargetCompositionGenerator,
    features: torch.Tensor,
    rules: DecodingRules = DEFAULT_DECODING_RULES,
) -> list[tuple[int, ...] | None]:
    """Greedy decode one batch; each entry is an ascending label tuple or None."""
    if rules.max_total_length != model.spec.max_total_length:
        raise ValueError("decoding max_total_length does not match the model token spec")
    spec = model.spec
    model.eval()
    memory = model.encode(features)
    batch = features.size(0)
    sequences = [[spec.sos_id] for _ in range(batch)]
    finished: list[tuple[int, ...] | None] = [None] * batch
    active = list(range(batch))

    while active:
        decoder_input = torch.tensor([sequences[i] for i in active], dtype=torch.long, device=features.device)
        logits = model.decode(decoder_input, memory[active])[:, -1, :]
        still = []
        for row, idx in enumerate(active):
            allowed = _allowed_token_ids(spec, sequences[idx])
            if not allowed:
                finished[idx] = None
                continue
            masked = _masked_log_probs(logits[row], allowed)
            # Tie-break: smaller token id among equal scores.
            token = int(torch.argmax(masked).item())
            sequences[idx].append(token)
            if token == spec.eos_id:
                finished[idx] = _finalize_labels(sequences[idx], spec)
            elif len(sequences[idx]) >= rules.max_total_length:
                finished[idx] = None
            else:
                still.append(idx)
        active = still
    return finished


@torch.no_grad()
def beam_search_decode(
    model: TargetCompositionGenerator,
    features: torch.Tensor,
    rules: DecodingRules = DEFAULT_DECODING_RULES,
) -> list[list[tuple[tuple[int, ...], float]]]:
    """Beam search one batch.

    Returns, per row, up to `beam_width` completed (labels, score) pairs ranked by the
    frozen beam-ranking rule. Incomplete-only rows yield an empty list (abstention).
    """
    if rules.beam_width < 1:
        raise ValueError("beam_width must be positive")
    if rules.max_total_length != model.spec.max_total_length:
        raise ValueError("decoding max_total_length does not match the model token spec")
    if rules.length_penalty != "none":
        raise ValueError(f"unsupported length_penalty {rules.length_penalty!r}")
    spec = model.spec
    model.eval()
    memory = model.encode(features)
    out: list[list[tuple[tuple[int, ...], float]]] = []

    for b in range(features.size(0)):
        mem = memory[b : b + 1]
        # Active: (token_list, score)
        beams: list[tuple[list[int], float]] = [([spec.sos_id], 0.0)]
        completed: list[tuple[list[int], float]] = []

        while beams:
            # Drop beams that cannot expand.
            expandable = []
            for tokens, score in beams:
                allowed = _allowed_token_ids(spec, tokens)
                if allowed:
                    expandable.append((tokens, score, allowed))
                # else: dead incomplete branch; discard
            if not expandable:
                break

            decoder_input = torch.tensor([t for t, _, _ in expandable], dtype=torch.long, device=features.device)
            mem_batch = mem.expand(len(expandable), -1, -1)
            logits = model.decode(decoder_input, mem_batch)[:, -1, :]

            proposals: list[tuple[list[int], float]] = []
            for row, (tokens, score, allowed) in enumerate(expandable):
                masked = _masked_log_probs(logits[row], allowed)
                k = min(rules.beam_width, len(allowed))
                values, indices = torch.topk(masked, k=k, largest=True, sorted=True)
                # Stable tie-break within equal scores: smaller token id.
                pairs = sorted(
                    ((float(values[i].item()), int(indices[i].item())) for i in range(k)),
                    key=lambda p: (-p[0], p[1]),
                )
                for value, token in pairs:
                    if value == float("-inf"):
                        continue
                    new_tokens = tokens + [token]
                    new_score = score + value
                    if token == spec.eos_id:
                        completed.append((new_tokens, new_score))
                    elif len(new_tokens) < rules.max_total_length:
                        proposals.append((new_tokens, new_score))
                    # else incomplete at max length: discard
            proposals.sort(key=lambda item: _rank_key(item[1], tuple(item[0])))
            beams = proposals[: rules.beam_width]

        ranked: list[tuple[tuple[int, ...], float]] = []
        for tokens, score in completed:
            labels = _finalize_labels(tokens, spec)
            if labels is None:
                continue
            ranked.append((labels, score))
        ranked.sort(key=lambda item: _rank_key(item[1], item[0]))
        # Deduplicate identical label sets, keeping the best-ranked occurrence.
        unique: list[tuple[tuple[int, ...], float]] = []
        seen: set[tuple[int, ...]] = set()
        for labels, score in ranked:
            if labels in seen:
                continue
            seen.add(labels)
            unique.append((labels, score))
            if len(unique) >= rules.beam_width:
                break
        out.append(unique)
    return out


def top1_from_beams(beams: list[list[tuple[tuple[int, ...], float]]]) -> list[tuple[int, ...] | None]:
    return [entries[0][0] if entries else None for entries in beams]
