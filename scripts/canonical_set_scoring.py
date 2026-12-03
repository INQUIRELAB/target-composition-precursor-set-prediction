"""Native-output-space exact-match scoring of precursor sets (K=300 evaluation policy, version 2).

Every method is scored against every reference in the primary cohort. A prediction receives credit
when its canonical precursor set equals the reference canonical precursor set and zero otherwise.
There is no vocabulary-based scoring rule: a reference containing a precursor outside the K=300
vocabulary is scored exactly like any other reference. A K=300-restricted model cannot emit such a
precursor, so it fails those references by construction (a model-capacity ceiling); an
open-vocabulary method that predicts the complete canonical set receives credit.

Canonical sets are frozensets of composition keys produced by formula_classifier (the canonicalizer
used to build every split). A predicted formula is canonical when the classifier accepts it as a
valid inorganic composition, or when it is verbatim the classifier's own reduced-formula rendering of
its parsed composition: the split files store precursors in that form, and some of those strings
(e.g. ``KHO``, ``H4NF``) trip the classifier's raw-text abbreviation heuristics. A prediction
containing any other formula cannot equal any reference and scores zero.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

import formula_classifier as fc

_REDUCED_FORMULA_RE = re.compile(r"(?:[A-Z][a-z]?\d*)+")
_REDUCED_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_COMPOSITION_KEY_RE = re.compile(r"[A-Z][a-z]?:[1-9]\d*(?:\|[A-Z][a-z]?:[1-9]\d*)*")


class ScoringError(ValueError):
    """Raised when predictions and references cannot be scored as one cohort."""


def canonical_set_from_keys(keys: Iterable[str]) -> frozenset[str]:
    keys = list(keys)
    if any(not isinstance(k, str) or not _COMPOSITION_KEY_RE.fullmatch(k) for k in keys):
        raise ScoringError(f"not composition keys: {keys!r}")
    return frozenset(keys)


def _key_of_reduced_formula(formula: str) -> str | None:
    """Composition key when `formula` is exactly the canonical reduced formula of its composition."""
    if not _REDUCED_FORMULA_RE.fullmatch(formula):
        return None
    comp: Counter[str] = Counter()
    for symbol, count in _REDUCED_TOKEN_RE.findall(formula):
        if symbol not in fc.ELEMENTS:
            return None
        comp[symbol] += Fraction(int(count) if count else 1)
    ints = fc.primitive_integer_composition(comp)
    return fc.composition_key(ints) if fc.reduced_formula(ints) == formula else None


def canonical_key_of_formula(formula: str) -> str | None:
    record = fc.classify_formula(formula)
    if record.formula_class == fc.CLASS_VALID:
        return record.composition_key
    if record.parse_status == fc.PARSE_OK and record.parser_interpretation == record.normalized:
        return _key_of_reduced_formula(record.normalized)
    return None


def canonical_set_from_formulas(formulas: Iterable[str]) -> frozenset[str] | None:
    """Canonicalize predicted formulas; None when any formula has no canonical composition key."""
    keys: list[str] = []
    for formula in formulas:
        key = canonical_key_of_formula(formula)
        if key is None:
            return None
        keys.append(key)
    return frozenset(keys)


def exact_set_match(prediction: frozenset[str] | None, reference: frozenset[str]) -> int:
    """1 when the canonical prediction equals the canonical reference set, else 0."""
    if not reference:
        raise ScoringError("reference precursor set is empty")
    return int(prediction is not None and prediction == reference)


@dataclass(frozen=True)
class ExactMatchSummary:
    n: int
    correct: int
    fully_iv_n: int
    fully_iv_correct: int
    oov_reference_n: int
    oov_reference_correct: int

    @property
    def exact_match(self) -> float:
        return self.correct / self.n

    @property
    def fully_iv_exact_match(self) -> float | None:
        return self.fully_iv_correct / self.fully_iv_n if self.fully_iv_n else None

    @property
    def oov_reference_exact_match(self) -> float | None:
        return self.oov_reference_correct / self.oov_reference_n if self.oov_reference_n else None


def score_cohort(predictions: Mapping[str, frozenset[str] | None],
                 references: Mapping[str, Sequence[str]],
                 vocabulary: frozenset[str]) -> ExactMatchSummary:
    """Score one prediction per reference; every reference stays in the denominator.

    `predictions` must hold exactly the reference ids; None marks an abstention (zero credit).
    `vocabulary` only stratifies the result into Fully-IV and OOV-reference strata; it never
    changes a score.
    """
    if not references:
        raise ScoringError("reference cohort is empty")
    missing = references.keys() - predictions.keys()
    unknown = predictions.keys() - references.keys()
    if missing or unknown:
        raise ScoringError(f"prediction ids differ from reference ids: {len(missing)} missing "
                           f"(e.g. {sorted(missing)[:3]}), {len(unknown)} unknown (e.g. {sorted(unknown)[:3]})")
    counts = {"fully_iv": [0, 0], "oov": [0, 0]}
    for reaction_id, reference_keys in references.items():
        reference = canonical_set_from_keys(reference_keys)
        stratum = counts["fully_iv" if reference <= vocabulary else "oov"]
        stratum[0] += 1
        stratum[1] += exact_set_match(predictions[reaction_id], reference)
    (iv_n, iv_c), (oov_n, oov_c) = counts["fully_iv"], counts["oov"]
    return ExactMatchSummary(n=iv_n + oov_n, correct=iv_c + oov_c, fully_iv_n=iv_n, fully_iv_correct=iv_c,
                             oov_reference_n=oov_n, oov_reference_correct=oov_c)
