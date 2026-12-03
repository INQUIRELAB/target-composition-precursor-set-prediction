"""Strict formula parsing, canonicalization and classification for synthesis-recipe strings.

The classifier never relies on a permissive parser's success alone. ``pymatgen.Composition``
silently maps ``D``/``T`` to hydrogen, turns unknown symbols (``M``, ``Ln``, ``X``) into dummy
species and reads acetate ``Ac`` as actinium, so strings such as ``PVP``, ``PVDF`` or ``CNT``
"parse" to meaningless compositions. Instead, every string is

1. normalized with a small, enumerated set of typographic rules (each recorded),
2. scanned for signals that it is not a concrete inorganic formula (acronyms, organic ligand
   abbreviations, variables, generic species, free text, ...),
3. parsed by a strict recursive-descent grammar over real element symbols with exact rational
   stoichiometry,

and the formula class is derived from the collected reasons with a fixed precedence. Only
``valid_inorganic`` strings receive a canonical composition key and reduced formula.
"""

from __future__ import annotations

import math
import re
import unicodedata
import warnings
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from functools import reduce
from math import gcd, lcm

from pymatgen.core.periodic_table import Element

CLASSIFIER_VERSION = "1.0.0"

CLASS_VALID = "valid_inorganic"
CLASS_UNPARSEABLE = "unparseable"
CLASS_PLACEHOLDER = "placeholder_dummy"
CLASS_ABBREVIATION = "suspected_abbreviation"
FORMULA_CLASSES = (CLASS_VALID, CLASS_UNPARSEABLE, CLASS_PLACEHOLDER, CLASS_ABBREVIATION)

PARSE_OK = "parsed"
PARSE_FAILED = "failed"

# ``D`` and ``T`` are isotope symbols, not elements; pymatgen aliases both to H.
ELEMENTS: frozenset[str] = frozenset(
    Element.from_Z(z).symbol for z in range(1, 119)
) - {"D", "T"}
# Z >= 99 (einsteinium onward) cannot occur in bulk solid-state synthesis; such tokens are
# almost always acronym fragments (e.g. "NDs" = nanodots, "CNTs" = carbon nanotubes).
IMPLAUSIBLE_ELEMENTS: frozenset[str] = frozenset(
    Element.from_Z(z).symbol for z in range(99, 119)
)

# Symbols conventionally used for an unspecified element or site.
GENERIC_SPECIES: frozenset[str] = frozenset(
    {"M", "Me", "Ln", "RE", "TM", "R", "A", "X", "T", "Q", "L", "Ae", "Pn"}
)
# Two-character non-element tokens recognised as a unit before single-letter fallback.
TWO_CHAR_TOKENS: frozenset[str] = frozenset(
    {"Ln", "Me", "Ae", "Pn", "Mm", "Jd", "Ap", "Et", "Bu", "Ph", "Gu", "Gr"}
)
UPPERCASE_PAIR_TOKENS: frozenset[str] = frozenset({"RE", "TM"})
# Organic ligand abbreviations written as capitalised tokens. "Ac" is the actinium symbol, but
# every occurrence in this corpus is acetate (Mn(Ac)2, Cu(OAc)2, LiAc·2H2O, ...).
ORGANIC_LIGAND_TOKENS: frozenset[str] = frozenset({"Ac", "Et", "Bu", "Ph"})
ORGANIC_LIGAND_LOWER: frozenset[str] = frozenset(
    {"ac", "oac", "acac", "en", "py", "bpy", "phen", "ox", "tfa", "hfac", "dmf", "thf",
     "edta", "glu"}
)
# Single-letter stoichiometric variables (latin lowercase not forming an element) and any
# Greek letter that survives polymorph-prefix stripping.
VARIABLE_LATIN = frozenset("abcdefghijklmnopqrstuvwxyz")

# All-uppercase words that are genuine formulas (verified against the corpus). Every other
# standalone all-uppercase word is treated as an acronym.
ALL_CAPS_FORMULAS: frozenset[str] = frozenset(
    {"KF", "KI", "KH", "KOH", "KSCN", "KOCN", "KCNO", "HF", "HI", "WC", "WB", "WN", "WP",
     "BN", "BP", "VC", "VN", "VB", "VP", "VO", "CO", "UC", "UN", "YN"}
)
# Polyatomic groups that appear as standalone uppercase words inside formulas, e.g. Fe(OH)3.
ALL_CAPS_IONS: frozenset[str] = frozenset(
    {"OH", "HO", "CN", "NC", "SCN", "NCS", "OCN", "NCO", "CNO", "NO", "ON", "CO", "OC",
     "COO", "OOC", "HCOO", "COOH", "OOH", "SH", "HS", "NH", "CH"}
)
GENERIC_ANION_WORD = re.compile(r"^(?:M|R|RE|TM|A|X)(?:O|S|F)$")
# Material-family / mixture names spelled with element symbols but carrying no stoichiometry
# (sialons, oxynitrides, polymer-derived ceramics, molten-salt eutectics, carbon nitride).
MATERIAL_FAMILY_NAMES: frozenset[str] = frozenset(
    {"SiAlON", "AlON", "MgAlON", "SiCN", "SiOC", "SiBCN", "FLiNaK", "FLiBe", "CN"}
)

# Matched case-insensitively, so no entry may coincide with an element symbol (e.g. "na").
PLACEHOLDER_STRINGS: frozenset[str] = frozenset(
    {"", "none", "null", "nan", "n/a", "unknown", "dummy", "placeholder", "precursor",
     "precursors", "target", "other", "others", "misc", "-", "--", "?", "()", "[]", "..."}
)
# Letters of organic fragments (OCH, HOC, SC, NS, ...) that may form uppercase words inside
# genuine molecular formulas such as Ti(OCH(CH3)2)4 or SC(NH2)2.
ORGANIC_FRAGMENT_LETTERS = frozenset("CHNOS")
# Cement chemist notation: C=CaO, A=Al2O3, S=SiO2, F=Fe2O3, H=H2O, M=MgO (C3A, C12A7, C4AF).
_CEMENT_NOTATION_RE = re.compile(r"^(?=.*C)(?=.*A)[CASFHM\d]+$")
_OXIDATION_STATE_RE = re.compile(r"(?<=[A-Za-z])\((?:I{1,3}|IV|VI{1,3})\)(?!\d)")

DESCRIPTOR_PREFIXES = (
    "extra-pure-grade", "ultra-fine", "ultrafine", "nano", "rutile", "anatase", "amorphous",
    "homemade", "spinel", "bulk", "hexagonal", "rhombohedral", "cubic", "tetragonal",
    "monoclinic", "orthorhombic",
)
_DESCRIPTOR_RE = re.compile(
    r"^(?:" + "|".join(re.escape(p) for p in DESCRIPTOR_PREFIXES) + r")-?(?=[A-Z(\[])",
    re.IGNORECASE,
)
_GREEK_PREFIX_RE = re.compile(r"^[\u03b1-\u03c9]'?-(?=[A-Z(\[])")
_LATIN_PHASE_PREFIX_RE = re.compile(r"^[amhctro]-(?=[A-Z(\[])")
_PURITY_SUFFIX_RE = re.compile(r"\((?:\d(?:\.\d)?N|[^()]*%[^()]*|\+?\d{2,3}(?:\.\d+)?)\)$")
_HYDRATION_VARIABLE_RE = re.compile(r"(?:^|(?<=·))[a-z\u03b1-\u03c9](?=H2O)")
_STANDALONE_CAPS_RE = re.compile(r"(?<![A-Za-z])[A-Z]{2,}(?![A-Za-z0-9])")

_CYRILLIC_HOMOGLYPHS = str.maketrans(
    {"А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P",
     "С": "C", "Т": "T", "Х": "X", "а": "a", "е": "e", "о": "o", "р": "p", "с": "c",
     "х": "x"}
)
_DASHES = str.maketrans({"\u2212": "-", "\u2013": "-", "\u2014": "-", "\u2010": "-",
                         "\u2011": "-"})
_ADDUCT_DOTS = str.maketrans({"\u2022": "·", "\u2219": "·", "\u22c5": "·", "\u2027": "·",
                              "\u25aa": "·", "\u30fb": "·"})
_FRACTION_SLASH = str.maketrans({"\u2044": "/"})

# Reason vocabulary grouped by the class it implies; precedence is
# placeholder token > abbreviation > placeholder/variable > unparseable > valid.
REASONS_PLACEHOLDER_TOKEN = frozenset({"placeholder_token"})
REASONS_ABBREVIATION = frozenset(
    {"acronym_word", "single_letter_symbol_run", "cement_notation", "material_family_name",
     "organic_ligand_abbreviation", "nonelement_symbol", "implausible_element"}
)
REASONS_PLACEHOLDER = frozenset(
    {"variable_stoichiometry", "variable_hydration", "generic_species", "vacancy_symbol"}
)
REASONS_UNPARSEABLE = frozenset(
    {"free_text", "illegal_character", "percent_notation", "comma_notation",
     "prime_notation", "ambiguous_period", "syntax_error", "multi_component_unspecified_ratio",
     "bare_number_component", "zero_composition"}
)


class FormulaSyntaxError(ValueError):
    """Raised when a string does not conform to the strict formula grammar."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class FormulaRecord:
    original: str
    normalized: str
    normalization_steps: tuple[str, ...]
    parse_status: str
    parse_error: str | None
    formula_class: str
    class_reasons: tuple[str, ...]
    composition_key: str | None
    reduced_formula: str | None
    is_multi_component: bool
    parser_interpretation: str | None = field(default=None)


# --------------------------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------------------------

def normalize(raw: str) -> tuple[str, list[str]]:
    """Apply enumerated typographic normalizations; return the string and the steps applied."""
    steps: list[str] = []
    s = raw

    def apply(step: str, new: str) -> None:
        nonlocal s
        if new != s:
            steps.append(step)
            s = new

    apply("whitespace_trimmed", s.strip())
    apply("unicode_nfkc", unicodedata.normalize("NFKC", s).translate(_FRACTION_SLASH))
    apply("cyrillic_homoglyphs", s.translate(_CYRILLIC_HOMOGLYPHS))
    apply("dash_variants", s.translate(_DASHES))
    apply("adduct_dot_variants", s.translate(_ADDUCT_DOTS))
    apply("internal_whitespace_removed", re.sub(r"\s+", "", s))

    while True:
        before = s
        apply("descriptor_prefix_stripped", _DESCRIPTOR_RE.sub("", s, count=1))
        apply("polymorph_prefix_stripped", _GREEK_PREFIX_RE.sub("", s, count=1))
        apply("polymorph_prefix_stripped", _LATIN_PHASE_PREFIX_RE.sub("", s, count=1))
        if s == before:
            break

    apply("purity_annotation_stripped", _PURITY_SUFFIX_RE.sub("", s))
    apply("oxidation_state_annotation_stripped", _OXIDATION_STATE_RE.sub("", s))
    return s, list(dict.fromkeys(steps))


# --------------------------------------------------------------------------------------------
# Signal scan
# --------------------------------------------------------------------------------------------

def _is_deuterium(s: str, i: int) -> bool:
    nxt = s[i + 1] if i + 1 < len(s) else ""
    return nxt == "" or nxt.isdigit() or nxt in ")]·-+"


def _is_greek(ch: str) -> bool:
    return "\u0370" <= ch <= "\u03ff"


def scan_signals(s: str) -> tuple[set[str], set[str]]:
    """Return (reasons, normalization notes) that are visible from the token stream alone."""
    reasons: set[str] = set()
    notes: set[str] = set()

    if s.lower() in PLACEHOLDER_STRINGS:
        reasons.add("placeholder_token")
        return reasons, notes

    if _HYDRATION_VARIABLE_RE.search(s):
        reasons.add("variable_hydration")
    t = _HYDRATION_VARIABLE_RE.sub("", s)
    i, n = 0, len(t)
    while i < n:
        ch = t[i]
        if "A" <= ch <= "Z":
            pair = t[i:i + 2]
            if pair in UPPERCASE_PAIR_TOKENS:
                reasons.add("generic_species")
                i += 2
                continue
            if len(pair) == 2 and pair[1].islower() and pair in ELEMENTS:
                if pair in ORGANIC_LIGAND_TOKENS:
                    reasons.add("organic_ligand_abbreviation")
                elif pair in IMPLAUSIBLE_ELEMENTS:
                    reasons.add("implausible_element")
                i += 2
                continue
            if len(pair) == 2 and pair in TWO_CHAR_TOKENS:
                if pair in ORGANIC_LIGAND_TOKENS:
                    reasons.add("organic_ligand_abbreviation")
                elif pair in GENERIC_SPECIES:
                    reasons.add("generic_species")
                else:
                    reasons.add("nonelement_symbol")
                i += 2
                continue
            if ch == "D" and _is_deuterium(t, i):
                notes.add("deuterium_as_hydrogen")
                i += 1
                continue
            if ch in ELEMENTS:
                i += 1
                continue
            reasons.add("generic_species" if ch in GENERIC_SPECIES else "nonelement_symbol")
            i += 1
            continue
        if ch.isascii() and ch.islower():
            j = i
            while j < n and t[j].isascii() and t[j].islower():
                j += 1
            run = t[i:j]
            if run in ORGANIC_LIGAND_LOWER:
                reasons.add("organic_ligand_abbreviation")
            elif len(run) <= 2 and all(c in VARIABLE_LATIN for c in run):
                reasons.add("variable_stoichiometry")
            else:
                reasons.add("free_text")
            i = j
            continue
        if _is_greek(ch):
            reasons.add("variable_stoichiometry")
        elif ch == "±":
            reasons.add("variable_stoichiometry")
        elif ch in "□▯":
            reasons.add("vacancy_symbol")
        elif ch == "%":
            reasons.add("percent_notation")
        elif ch == ",":
            reasons.add("comma_notation")
        elif ch == "'":
            reasons.add("prime_notation")
        elif not (ch.isdigit() or ch in "().[]·-+/"):
            reasons.add("illegal_character")
        i += 1

    if _CEMENT_NOTATION_RE.match(s):
        reasons.add("cement_notation")
    if s in MATERIAL_FAMILY_NAMES:
        reasons.add("material_family_name")

    for match in _STANDALONE_CAPS_RE.finditer(s):
        word = match.group(0)
        if word in ALL_CAPS_FORMULAS or word in ALL_CAPS_IONS or word in UPPERCASE_PAIR_TOKENS:
            continue
        if word != s and set(word) <= ORGANIC_FRAGMENT_LETTERS:
            continue
        if GENERIC_ANION_WORD.match(word):
            reasons.add("generic_species")
            continue
        reasons.add("acronym_word")

    if (
        not any(ch.isdigit() for ch in s)
        and s not in ALL_CAPS_FORMULAS
        and _has_single_letter_symbol_run(s)
    ):
        reasons.add("single_letter_symbol_run")

    if re.search(r"\.(?!\d)|(?<!\d)\.", s):
        reasons.add("ambiguous_period")

    return reasons, notes


def _has_single_letter_symbol_run(s: str, min_len: int = 3) -> bool:
    """True when a digit-free string contains >= ``min_len`` consecutive single-letter element
    symbols that are not all organic-fragment letters (e.g. GdBCO, LiBOB, FeCrMoMnWBCSi).
    Such stoichiometry-free runs are characteristic of acronyms and element lists."""
    run: list[str] = []
    for i, ch in enumerate(s + " "):
        single = ch in ELEMENTS and len(ch) == 1 and not (i + 1 < len(s) and s[i + 1].islower())
        if single:
            run.append(ch)
            continue
        if len(run) >= min_len and not set(run) <= ORGANIC_FRAGMENT_LETTERS:
            return True
        run = []
    return False


# --------------------------------------------------------------------------------------------
# Strict parser (exact rational stoichiometry)
# --------------------------------------------------------------------------------------------

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?(?:/\d+)?")
_PAREN_COEF_RE = re.compile(r"\((\d+(?:\.\d+)?(?:/\d+)?)\)")


def _to_fraction(text: str) -> Fraction:
    if "/" in text:
        num, den = text.split("/")
        if int(den) == 0:
            raise FormulaSyntaxError("syntax_error", f"zero denominator in {text!r}")
        return Fraction(num) / Fraction(den)
    return Fraction(text)


@dataclass
class _ParseInfo:
    multi_component: bool = False
    adduct: bool = False
    fraction: bool = False
    leading_coefficient: bool = False
    deuterium: bool = False


class _StrictParser:
    def __init__(self, s: str) -> None:
        self.s = s
        self.i = 0
        self.info = _ParseInfo()

    def parse(self) -> Counter[str]:
        comp = self._expr(closing=None)
        if self.i != len(self.s):
            raise FormulaSyntaxError("syntax_error", f"unexpected {self.s[self.i]!r} at {self.i}")
        return comp

    def _peek(self) -> str:
        return self.s[self.i] if self.i < len(self.s) else ""

    def _number(self) -> Fraction | None:
        m = _NUMBER_RE.match(self.s, self.i)
        if not m:
            return None
        self.i = m.end()
        if "/" in m.group(0):
            self.info.fraction = True
        return _to_fraction(m.group(0))

    def _expr(self, closing: str | None) -> Counter[str]:
        components: list[tuple[Counter[str], bool]] = []
        separators: list[str] = []
        while True:
            components.append(self._component(closing))
            ch = self._peek()
            if ch in ("·", "-", "+"):
                separators.append(ch)
                self.i += 1
                continue
            break

        if "·" in separators:
            self.info.adduct = True
        if any(sep in "-+" for sep in separators):
            self.info.multi_component = True
            water = Counter({"H": Fraction(2), "O": Fraction(1)})
            explicit_ratio = (
                any(has_coef for _, has_coef in components)
                or "·" in separators
                or any(_is_multiple_of(comp, water) for comp, _ in components)
            )
            if not explicit_ratio:
                raise FormulaSyntaxError(
                    "multi_component_unspecified_ratio",
                    "components joined by '-'/'+' without any stated ratio",
                )

        total: Counter[str] = Counter()
        for comp, _ in components:
            total.update(comp)
        return total

    def _component(self, closing: str | None) -> tuple[Counter[str], bool]:
        coef: Fraction | None = None
        if self._peek().isdigit():
            coef = self._number()
        elif self._peek() == "(":
            m = _PAREN_COEF_RE.match(self.s, self.i)
            if m:
                self.i = m.end()
                coef = _to_fraction(m.group(1))
                if "/" in m.group(1):
                    self.info.fraction = True
        formula = self._formula(closing)
        if not formula:
            if coef is not None:
                raise FormulaSyntaxError("bare_number_component", "number without formula")
            raise FormulaSyntaxError("syntax_error", f"empty component at {self.i}")
        if coef is not None:
            if coef == 0:
                raise FormulaSyntaxError("zero_composition", "zero leading coefficient")
            self.info.leading_coefficient = True
            formula = Counter({el: amt * coef for el, amt in formula.items()})
        return formula, coef is not None

    def _formula(self, closing: str | None) -> Counter[str]:
        comp: Counter[str] = Counter()
        while True:
            ch = self._peek()
            if ch == "" or ch in "·-+" or ch == closing:
                return comp
            if ch in "([":
                close = ")" if ch == "(" else "]"
                self.i += 1
                inner = self._expr(closing=close)
                if self._peek() != close:
                    raise FormulaSyntaxError("syntax_error", f"unbalanced {ch!r}")
                self.i += 1
                group = inner
            elif "A" <= ch <= "Z":
                group = Counter({self._element(): Fraction(1)})
            else:
                raise FormulaSyntaxError("syntax_error", f"unexpected {ch!r} at {self.i}")
            amount = self._number()
            if amount is None:
                amount = Fraction(1)
            for el, amt in group.items():
                comp[el] += amt * amount

    def _element(self) -> str:
        pair = self.s[self.i:self.i + 2]
        if len(pair) == 2 and pair[1].islower() and pair in ELEMENTS:
            self.i += 2
            return pair
        ch = self.s[self.i]
        if ch == "D" and _is_deuterium(self.s, self.i):
            self.info.deuterium = True
            self.i += 1
            return "H"
        if ch in ELEMENTS:
            self.i += 1
            return ch
        raise FormulaSyntaxError("syntax_error", f"{ch!r} at {self.i} is not an element symbol")


def _is_multiple_of(comp: Counter[str], unit: Counter[str]) -> bool:
    if set(comp) != set(unit):
        return False
    ratios = {comp[el] / unit[el] for el in unit}
    return len(ratios) == 1


# --------------------------------------------------------------------------------------------
# Canonical forms
# --------------------------------------------------------------------------------------------

def primitive_integer_composition(comp: Counter[str]) -> dict[str, int]:
    """Scale an exact rational composition to the smallest all-integer element counts."""
    positive = {el: amt for el, amt in comp.items() if amt != 0}
    if not positive or any(amt < 0 for amt in positive.values()):
        raise FormulaSyntaxError("zero_composition", "empty or negative composition")
    scale = reduce(lcm, (amt.denominator for amt in positive.values()), 1)
    ints = {el: int(amt * scale) for el, amt in positive.items()}
    divisor = reduce(gcd, ints.values())
    return {el: v // divisor for el, v in ints.items()}


def composition_key(ints: dict[str, int]) -> str:
    """Element-order-independent key: alphabetically sorted ``El:count`` pairs."""
    return "|".join(f"{el}:{ints[el]}" for el in sorted(ints))


def _load_electronegativities() -> dict[str, float]:
    with warnings.catch_warnings():
        # pymatgen warns for elements without a Pauling value (e.g. noble gases) and returns NaN.
        warnings.simplefilter("ignore")
        return {Element.from_Z(z).symbol: float(Element.from_Z(z).X) for z in range(1, 119)}


ELECTRONEGATIVITY: dict[str, float] = _load_electronegativities()


def _electronegativity_sort_key(symbol: str) -> tuple[float, str]:
    x = ELECTRONEGATIVITY[symbol]
    return (x if not math.isnan(x) else math.inf, symbol)


def reduced_formula(ints: dict[str, int]) -> str:
    """Formula of the primitive integer composition in pymatgen's ordering convention
    (increasing Pauling electronegativity, ties and missing values broken alphabetically),
    without pymatgen's special-case renaming (e.g. ``KO`` -> ``KO2``)."""
    order = sorted(ints, key=_electronegativity_sort_key)
    return "".join(el if ints[el] == 1 else f"{el}{ints[el]}" for el in order)


# --------------------------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------------------------

def _class_from_reasons(reasons: set[str]) -> str:
    if reasons & REASONS_PLACEHOLDER_TOKEN:
        return CLASS_PLACEHOLDER
    if reasons & REASONS_ABBREVIATION:
        return CLASS_ABBREVIATION
    if reasons & REASONS_PLACEHOLDER:
        return CLASS_PLACEHOLDER
    if reasons & REASONS_UNPARSEABLE:
        return CLASS_UNPARSEABLE
    return CLASS_VALID


def classify_formula(raw: str) -> FormulaRecord:
    if not isinstance(raw, str):
        raise TypeError(f"formula must be str, got {type(raw).__name__}")
    normalized, steps = normalize(raw)
    reasons, notes = scan_signals(normalized)

    parse_error: str | None = None
    comp: Counter[str] | None = None
    info = _ParseInfo()
    if "placeholder_token" not in reasons:
        parser = _StrictParser(normalized)
        try:
            comp = parser.parse()
            info = parser.info
            primitive_integer_composition(comp)
        except FormulaSyntaxError as exc:
            parse_error = f"{exc.reason}: {exc}"
            # A parse failure caused by an already-identified signal (variable, acronym, ...)
            # is a consequence, not an independent reason.
            if not reasons:
                reasons.add(exc.reason)
            comp = None
            info = parser.info
    else:
        parse_error = "placeholder_token"

    parse_status = PARSE_OK if comp is not None else PARSE_FAILED
    if comp is not None:
        if info.fraction:
            steps.append("fraction_stoichiometry")
        if info.adduct:
            steps.append("adduct_notation_summed")
        if info.leading_coefficient:
            steps.append("leading_coefficient_applied")
        if info.deuterium or "deuterium_as_hydrogen" in notes:
            steps.append("deuterium_as_hydrogen")
        if info.multi_component:
            steps.append("multi_component_explicit_ratio")

    formula_class = _class_from_reasons(reasons)
    key = reduced = interpretation = None
    if comp is not None:
        ints = primitive_integer_composition(comp)
        interpretation = reduced_formula(ints)
        if formula_class == CLASS_VALID:
            key = composition_key(ints)
            reduced = interpretation

    return FormulaRecord(
        original=raw,
        normalized=normalized,
        normalization_steps=tuple(dict.fromkeys(steps)),
        parse_status=parse_status,
        parse_error=parse_error,
        formula_class=formula_class,
        class_reasons=tuple(sorted(reasons)),
        composition_key=key,
        reduced_formula=reduced,
        is_multi_component=bool(info.multi_component),
        parser_interpretation=interpretation,
    )
