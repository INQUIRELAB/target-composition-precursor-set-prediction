"""Precursor-set token sequences: SOS + ascending label indices + EOS + PAD.

Frozen precursor labels occupy ids 0..K-1. The special tokens follow them in the
fixed order PAD, SOS, EOS, so for K=300: PAD=300, SOS=301, EOS=302.
Sequences are never truncated and labels are never stripped: a set that does not
fit, repeats a label or contains an id outside 0..K-1 is an error.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np


class SequenceError(ValueError):
    """A precursor set or token sequence violates the encoding contract."""


@dataclass(frozen=True)
class TokenSpec:
    num_labels: int
    max_total_length: int

    def __post_init__(self):
        if self.num_labels <= 0:
            raise SequenceError("num_labels must be positive")
        if self.max_total_length < 3:
            raise SequenceError("max_total_length must leave room for SOS, one label and EOS")

    @property
    def pad_id(self) -> int:
        return self.num_labels

    @property
    def sos_id(self) -> int:
        return self.num_labels + 1

    @property
    def eos_id(self) -> int:
        return self.num_labels + 2

    @property
    def vocab_size(self) -> int:
        return self.num_labels + 3

    @property
    def max_labels(self) -> int:
        return self.max_total_length - 2

    def as_dict(self) -> dict[str, int]:
        return {
            "num_labels": self.num_labels,
            "label_id_range": [0, self.num_labels - 1],
            "PAD": self.pad_id,
            "SOS": self.sos_id,
            "EOS": self.eos_id,
            "vocab_size": self.vocab_size,
            "max_total_length": self.max_total_length,
            "max_labels": self.max_labels,
        }


def _validate_labels(labels: Sequence[int], spec: TokenSpec) -> list[int]:
    out = []
    for value in labels:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise SequenceError(f"label {value!r} is not an integer")
        out.append(int(value))
    if not out:
        raise SequenceError("a precursor set must contain at least one label")
    bad = [v for v in out if not 0 <= v < spec.num_labels]
    if bad:
        raise SequenceError(f"labels {bad} are outside 0..{spec.num_labels - 1}")
    if len(set(out)) != len(out):
        raise SequenceError(f"precursor set repeats a label: {out}")
    if len(out) > spec.max_labels:
        raise SequenceError(
            f"{len(out)} labels exceed the {spec.max_labels}-label limit of a "
            f"{spec.max_total_length}-token sequence; truncation is not allowed"
        )
    return out


def encode(labels: Iterable[int], spec: TokenSpec) -> np.ndarray:
    """Encode a precursor set as a fixed-length int64 sequence of `spec.max_total_length`."""
    ordered = sorted(_validate_labels(list(labels), spec))
    seq = np.full(spec.max_total_length, spec.pad_id, dtype=np.int64)
    seq[0] = spec.sos_id
    seq[1 : 1 + len(ordered)] = ordered
    seq[1 + len(ordered)] = spec.eos_id
    return seq


def decode(seq: Sequence[int] | np.ndarray, spec: TokenSpec) -> tuple[int, ...]:
    """Strict inverse of `encode`: return the ascending label tuple or raise."""
    tokens = [int(t) for t in np.asarray(seq).reshape(-1)]
    if len(tokens) != spec.max_total_length:
        raise SequenceError(f"sequence length {len(tokens)} != {spec.max_total_length}")
    if tokens[0] != spec.sos_id:
        raise SequenceError("sequence does not start with SOS")
    if tokens.count(spec.eos_id) != 1:
        raise SequenceError("sequence must contain exactly one EOS")
    eos_at = tokens.index(spec.eos_id)
    body, tail = tokens[1:eos_at], tokens[eos_at + 1 :]
    if any(t != spec.pad_id for t in tail):
        raise SequenceError("only PAD may follow EOS")
    labels = _validate_labels(body, spec)
    if labels != sorted(labels):
        raise SequenceError("labels between SOS and EOS are not in ascending order")
    return tuple(labels)


def encode_batch(label_sets: Sequence[Iterable[int]], spec: TokenSpec) -> np.ndarray:
    if len(label_sets) == 0:
        raise SequenceError("cannot encode an empty batch")
    return np.stack([encode(labels, spec) for labels in label_sets])


def teacher_forcing_pair(sequences, spec: TokenSpec):
    """Split full sequences into decoder input (drop last) and target (drop SOS)."""
    if sequences.shape[-1] != spec.max_total_length:
        raise SequenceError(f"expected last dimension {spec.max_total_length}")
    return sequences[..., :-1], sequences[..., 1:]
