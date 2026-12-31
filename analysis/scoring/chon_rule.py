"""Deterministic CHON element-compatibility reranker for beam predictions.

Rule (fixed; no thresholds or tuned parameters):
  A precursor-set candidate is compatible with a target when
      E_target ⊆ E_precursors ⊆ E_target ∪ {C, H, O, N}.

Selection (reference-blind):
  Walk the beam in rank order and take the first compatible finished candidate.
  If none qualifies, retain beam top-1 (including abstention when the beam is empty).

Element sets are derived from canonical composition keys produced by
``formula_classifier`` (the same parser used to build every split). Selection never
inspects reference precursors or exact-match outcomes.
"""

from __future__ import annotations

import re
from functools import lru_cache
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


import formula_classifier as fc

SACRIFICIAL_ELEMENTS: frozenset[str] = frozenset({"C", "H", "O", "N"})
COMPATIBILITY_KS: tuple[int, ...] = tuple(range(1, 11))

_COMPOSITION_KEY_RE = re.compile(r"[A-Z][a-z]?:[1-9]\d*(?:\|[A-Z][a-z]?:[1-9]\d*)*")


class ChonRerankError(RuntimeError):
    """CHON rerank protocol refused or failed a required verification."""


def parse_composition_key(key: str) -> dict[str, int]:
    """Parse a canonical composition key with the frozen formula classifier's element set."""
    if not isinstance(key, str) or not _COMPOSITION_KEY_RE.fullmatch(key):
        raise ChonRerankError(f"not a composition key: {key!r}")
    counts: dict[str, int] = {}
    for pair in key.split("|"):
        symbol, raw_count = pair.split(":")
        if symbol not in fc.ELEMENTS or symbol in counts:
            raise ChonRerankError(f"composition key {key!r}: invalid or repeated element {symbol!r}")
        counts[symbol] = int(raw_count)
    ints = fc.primitive_integer_composition(Counter({el: Fraction(n) for el, n in counts.items()}))
    if fc.composition_key(ints) != key:
        raise ChonRerankError(f"composition key {key!r} is not a primitive canonical key")
    return ints


@lru_cache(maxsize=None)
def elements_from_composition_key(key: str) -> frozenset[str]:
    return frozenset(parse_composition_key(key))


@lru_cache(maxsize=None)
def elements_from_composition_keys(keys: list[str] | tuple[str, ...] | frozenset[str]) -> frozenset[str]:
    out: set[str] = set()
    for key in keys:
        out |= elements_from_composition_key(key)
    return frozenset(out)


def is_chon_compatible(target_elements: frozenset[str], precursor_keys: list[str] | frozenset[str]) -> bool:
    """True iff target elements are supplied and no non-CHON foreign elements appear."""
    if not target_elements:
        raise ChonRerankError("target element set is empty")
    precursor_elements = elements_from_composition_keys(precursor_keys)
    return target_elements <= precursor_elements and precursor_elements <= (target_elements | SACRIFICIAL_ELEMENTS)


@dataclass(frozen=True)
class RerankDecision:
    selected: frozenset[str] | None
    selected_rank: int | None  # 1-based beam rank of the selected candidate; None on abstention
    fallback: bool
    changed_from_top1: bool
    n_beams: int
    compatible_ranks: tuple[int, ...]  # 1-based ranks of compatible beams


def select_chon_compatible(
    beam_candidates: list[frozenset[str] | None],
    target_elements: frozenset[str],
) -> RerankDecision:
    """Select the highest-ranked CHON-compatible beam; else retain beam top-1.

    ``beam_candidates`` is the finished beam in rank order. Entries are canonical
    precursor-set frozensets. Selection does not receive the reference set.
    """
    finished = [c for c in beam_candidates if c is not None]
    compatible_ranks = tuple(
        rank for rank, cand in enumerate(finished, start=1) if is_chon_compatible(target_elements, cand)
    )
    top1 = finished[0] if finished else None
    if compatible_ranks:
        rank = compatible_ranks[0]
        selected = finished[rank - 1]
        return RerankDecision(
            selected=selected,
            selected_rank=rank,
            fallback=False,
            changed_from_top1=selected != top1,
            n_beams=len(finished),
            compatible_ranks=compatible_ranks,
        )
    return RerankDecision(
        selected=top1,
        selected_rank=1 if top1 is not None else None,
        fallback=True,
        changed_from_top1=False,
        n_beams=len(finished),
        compatible_ranks=(),
    )


def compatibility_at_k(compatible_ranks: tuple[int, ...], k: int) -> bool:
    return any(rank <= k for rank in compatible_ranks)
