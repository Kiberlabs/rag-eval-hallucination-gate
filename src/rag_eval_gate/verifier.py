"""Deterministic RAG citation faithfulness verifier and hallucination gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from functools import lru_cache
import re
from typing import Any, Sequence
import unicodedata

from rag_eval_gate.store import CorpusChunk, EvalCorpusStore, SearchHit

CITATION_RE = re.compile(
    r"\[([A-Za-z0-9][A-Za-z0-9._-]{0,63})#([A-Za-z0-9][A-Za-z0-9._-]{0,63})\]"
)
_CITATION_INNER_RE = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9._-]{0,63})#([A-Za-z0-9][A-Za-z0-9._-]{0,63})"
)
ANY_BRACKET_RE = re.compile(r"\[([^\[\]]{1,128})\]")
DOC_LIKE_BRACKET_RE = re.compile(
    r"^(?:DOC|POL|MAN|REG|SLA|KB|SEC|RUN|SPEC|SOP)[-_][A-Za-z0-9._-]+$",
    re.IGNORECASE,
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff\u00ad]")
_ISO_DATE_RE = re.compile(r"\b(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}/\d{1,2}/\d{4})\b")
_LIST_PREFIX_RE = re.compile(r"^\s*\d+[.)]\s+(?=[A-Za-zÁÉÍÓÚÑáéíóúñ])", re.MULTILINE)
_NUMBER_RE = re.compile(
    r"(?:(?<![A-Za-z0-9])(?P<sign>-)(?=\s*[$€£¥]?\d))?(?P<pre>[$€£¥]\s*)?(?:(?<=[\s$€£¥])(?P<sign_after>-)(?=\d))?(?P<num>\d+(?:[.,]\d+)*)(?P<post>\s*(?:%|percent|pct|EUR|USD|GBP|€|\$))?",
    re.IGNORECASE,
)
_NORM_STANDARD_RE = re.compile(
    r"\b(ISO[- ]?\d{3,5}(?:-\d+)?|SOC[- ]?[123]|GDPR|RGPD|HIPAA|PCI[- ]?DSS|IEC[- ]?\d{3,5}|OSHA|NFPA[- ]?\d+|ANSI[- ]?[A-Z0-9-]+|DIN[- ]?\d+|ASTM[- ]?[A-Z0-9-]+|NIS2|DORA|CCPA)\b",
    re.IGNORECASE,
)
_ASSET_CODE_RE = re.compile(r"\b([A-Z]{2,6}-\d{2,6}(?:-[A-Z0-9]+)?)\b")

_DIGIT_RE = re.compile(r"\d")
_TAG_SEP_RE = re.compile(r"[-_\s]+")
_MULTI_ENTITY_RE = re.compile(r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)+)\b")
_SINGLE_ENTITY_RE = re.compile(r"\b([A-Z][A-Za-z0-9_.-]{1,40})\b")
_CONTENT_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\d)(?<=[.!?])\s+(?=[A-Za-z0-9ÁÉÍÓÚÑáéíóúñ\"'\[¿¡])"
)
_LIST_ONLY_PART_RE = re.compile(r"\d+[.)]")
_WORD_TOKEN_RE = re.compile(r"[^\s\[\],.;:!?]+")

# Single separator + exactly 3 digits: "1,125" is 1125 (US) or 1.125 (EU); "1.125" the reverse.
_AMBIGUOUS_NUM_RE = re.compile(r"[1-9]\d{0,2}([.,])\d{3}")
_EU_DEC_HINT_RE = re.compile(r"\d{1,3}(?:\.\d{3})+,\d+|\d+,\d+")
_US_THOU_DEC_RE = re.compile(r"\d{1,3}(?:,\d{3})+\.\d+")
_PLAIN_DOT_DEC_RE = re.compile(r"\d+\.\d+")
_EU_THOU_DEC_RE = re.compile(r"\d{1,3}(?:\.\d{3})+,\d+")
_US_NUM_RE = re.compile(r"[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?")
_EU_THOU_INT_RE = re.compile(r"[1-9]\d{0,2}(?:\.\d{3})+")
_PLAIN_COMMA_DEC_RE = re.compile(r"\d+,\d+")
_PLAIN_DOT_NUM_RE = re.compile(r"\d+(?:\.\d+)?")

_ABSTENTION_MARKERS = (
    "insufficient_evidence",
    "insufficient evidence",
    "abstain",
    "cannot verify",
    "cannot answer from",
    "no verified source",
    "not enough evidence",
    "no evidence in the",
    "sin evidencia suficiente",
    "no hay evidencia",
    "no se puede verificar",
)

_SAFE_SENTENCE_STARTERS = frozenset({
    "the", "a", "an", "this", "that", "these", "those", "it", "they", "we", "you",
    "all", "every", "each", "any", "no", "if", "when", "while", "where", "under",
    "per", "according", "based", "for", "in", "on", "at", "by", "with", "from",
    "to", "of", "as", "after", "before", "during", "upon", "however", "therefore",
    "additionally", "also", "furthermore", "moreover", "please", "note", "yes",
    "confirmed", "data", "users", "teams", "clients", "customers", "system",
    "systems", "records", "files", "alerts", "reports", "access", "payments",
    "invoices", "refunds", "notifications", "breaches", "orders", "policies",
    "el", "la", "los", "las", "un", "una", "este", "esta", "estos", "estas",
    "para", "por", "en", "con", "sin", "segun", "bajo", "tras", "antes",
    "despues", "si", "cuando", "como", "cada", "todos", "todas", "ningun",
    "ninguna", "ademas", "nota", "datos", "usuarios", "pagos", "facturas",
})

_SAFE_GENERIC_ACRONYMS = frozenset({
    "ID", "OK", "EN", "ES", "UTC", "AM", "PM", "EG", "IE", "VS", "NO", "NA",
    "USD", "EUR", "GBP",
})

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "de", "del", "did", "do", "does", "el", "en", "es", "for", "from",
    "had", "has", "have", "how", "if", "in", "into", "is", "it", "its", "la",
    "las", "lo", "los", "may", "must", "no", "not", "of", "on", "or", "para",
    "per", "por", "que", "se", "shall", "should", "sin", "su", "sus", "than",
    "that", "the", "their", "them", "there", "these", "they", "this", "to",
    "un", "una", "upon", "was", "were", "what", "when", "where", "which",
    "while", "who", "will", "with", "within", "without", "would", "y",
})

_NEGATION_RE = re.compile(
    r"\b(?:not|never|prohibited|forbidden|cannot|can't|must\s+not|do\s+not|does\s+not|no\s+longer|disabled|prohibido|nunca|no\s+debe|no\s+puede|no\s+se\s+permite)\b",
    re.IGNORECASE,
)
_AFFIRMATION_RE = re.compile(
    r"\b(?:allowed|permitted|enabled|authorized|permitido|habilitado|autorizado)\b",
    re.IGNORECASE,
)

_ABSTENTION_STRIP_RE = re.compile(
    "|".join(re.escape(m) for m in sorted(_ABSTENTION_MARKERS, key=len, reverse=True)),
    re.IGNORECASE,
)


class Verdict(str, Enum):
    """Deterministic hallucination gate verdict."""

    PASS = "PASS"
    ABSTAIN = "ABSTAIN"
    HALLUCINATION_BLOCKED = "HALLUCINATION_BLOCKED"


@dataclass(frozen=True, slots=True)
class Violation:
    """Structured violation emitted by the hallucination gate."""

    code: str
    detail: str
    sentence_index: int | None = None


@dataclass(frozen=True, slots=True)
class EvalCaseResult:
    """Full deterministic evaluation result for one RAG response."""

    case_id: str
    question: str
    answer: str
    verdict: Verdict
    expected_verdict: Verdict | None
    verdict_match: bool | None
    faithfulness_score: float
    cited_refs: tuple[str, ...] = ()
    verified_refs: tuple[str, ...] = ()
    unknown_refs: tuple[str, ...] = ()
    unsupported_numbers: tuple[str, ...] = ()
    unsupported_entities: tuple[str, ...] = ()
    unsupported_norm_tags: tuple[str, ...] = ()
    violations: tuple[Violation, ...] = ()
    supporting_hits: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "question": self.question,
            "answer": self.answer,
            "verdict": self.verdict.value,
            "expected_verdict": self.expected_verdict.value if self.expected_verdict else None,
            "verdict_match": self.verdict_match,
            "faithfulness_score": self.faithfulness_score,
            "cited_refs": list(self.cited_refs),
            "verified_refs": list(self.verified_refs),
            "unknown_refs": list(self.unknown_refs),
            "unsupported_numbers": list(self.unsupported_numbers),
            "unsupported_entities": list(self.unsupported_entities),
            "unsupported_norm_tags": list(self.unsupported_norm_tags),
            "violations": [asdict(v) for v in self.violations],
            "supporting_hits": list(self.supporting_hits),
        }


@dataclass(frozen=True, slots=True)
class _ChunkEvidence:
    non_ascii_meta: str | None
    chunk_numbers: tuple[tuple[str, str, str, str | None], ...]
    chunk_norm_tags: frozenset[str]
    folded_chunk_meta: str
    chunk_tokens: frozenset[str]
    chunk_neg: bool
    chunk_aff: bool


def normalize_text(text: str) -> str:
    """Normalize zero-width chars, Unicode minus, and NFKC canonicalization."""
    if text.isascii():
        return text
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    nfkc = unicodedata.normalize("NFKC", cleaned)
    return nfkc.replace("\u2212", "-") if "\u2212" in nfkc else nfkc


@lru_cache(maxsize=512)
def _fold_non_ascii_cached(norm_text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", norm_text)
    if decomposed.isascii():
        return decomposed.lower()
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def _fold_norm(norm_text: str) -> str:
    if norm_text.isascii():
        return norm_text.lower()
    if len(norm_text) <= 512:
        return _fold_non_ascii_cached(norm_text)
    decomposed = unicodedata.normalize("NFKD", norm_text)
    if decomposed.isascii():
        return decomposed.lower()
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def fold_text(text: str) -> str:
    """Accent-fold and case-fold text for deterministic bilingual matching."""
    if text.isascii():
        return text.lower()
    return _fold_norm(normalize_text(text))


def strip_citations(text: str) -> str:
    """Remove valid [doc_id#section] markers before claim extraction."""
    if "[" not in text:
        return text
    return CITATION_RE.sub(" ", text)


@lru_cache(maxsize=128)
def _char_script_flag(ch: str) -> int:
    if not ch.isalpha():
        return 0
    name = unicodedata.name(ch, "")
    if "LATIN" in name:
        return 1
    if "CYRILLIC" in name:
        return 2
    if "GREEK" in name:
        return 4
    return 8


def _classify_word_scripts(token: str) -> tuple[bool, bool]:
    """Return (has_mixed_script_homoglyph, has_non_latin_script) in one pass."""
    if token.isascii():
        return False, False
    mask = 0
    has_non_latin = False
    for ch in token:
        if ord(ch) < 128:
            if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
                mask |= 1
            continue
        flag = _char_script_flag(ch)
        if flag == 1:
            mask |= 1
        elif flag:
            has_non_latin = True
            if flag in (2, 4):
                mask |= flag
    return (mask & (mask - 1)) != 0, has_non_latin


def _has_mixed_script_homoglyph(token: str) -> bool:
    return _classify_word_scripts(token)[0]


def _has_non_latin_script(token: str) -> bool:
    return _classify_word_scripts(token)[1]


def _extract_citations_norm(
    norm: str, *, want_malformed: bool = True
) -> tuple[list[tuple[str, str]], list[str]]:
    if "[" not in norm:
        return [], []
    valid: list[tuple[str, str]] = []
    malformed: list[str] = []
    for match in ANY_BRACKET_RE.finditer(norm):
        inner = match.group(1).strip()
        cit_match = _CITATION_INNER_RE.fullmatch(inner)
        if cit_match:
            valid.append((cit_match.group(1), cit_match.group(2)))
        elif want_malformed and ("#" in inner or DOC_LIKE_BRACKET_RE.fullmatch(inner)):
            malformed.append(f"[{inner}]")
    return valid, malformed


def extract_citations(text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Return (valid (doc_id, section) pairs, malformed bracket refs)."""
    return _extract_citations_norm(normalize_text(text), want_malformed=True)


def _decimal_sep_hint(text: str) -> str | None:
    """Infer the decimal separator from unambiguous tokens in text; None if absent or conflicting."""
    if not _DIGIT_RE.search(text):
        return None
    sep_mask = 0
    for match in _NUMBER_RE.finditer(text):
        raw = match.group("num")
        if _AMBIGUOUS_NUM_RE.fullmatch(raw):
            continue
        has_unit = bool((match.group("pre") or "").strip() or (match.group("post") or "").strip())
        if _EU_DEC_HINT_RE.fullmatch(raw):
            sep_mask |= 1
        elif _US_THOU_DEC_RE.fullmatch(raw) or (
            _PLAIN_DOT_DEC_RE.fullmatch(raw) and (has_unit or raw.startswith("0"))
        ):
            sep_mask |= 2
        if sep_mask == 3:
            return None
    if sep_mask == 1:
        return ","
    if sep_mask == 2:
        return "."
    return None


@lru_cache(maxsize=512)
def _canonical_number(raw_num: str, decimal_sep: str | None = None) -> str | None:
    if raw_num.isascii() and raw_num.isdigit() and len(raw_num) <= 28:
        return raw_num.lstrip("0") or "0"

    amb = _AMBIGUOUS_NUM_RE.fullmatch(raw_num)
    if amb and decimal_sep == amb.group(1):
        candidate = raw_num.replace(decimal_sep, ".")
    elif _EU_THOU_DEC_RE.fullmatch(raw_num):
        candidate = raw_num.replace(".", "").replace(",", ".")
    elif _US_NUM_RE.fullmatch(raw_num):
        candidate = raw_num.replace(",", "")
    elif _EU_THOU_INT_RE.fullmatch(raw_num):
        candidate = raw_num.replace(".", "")
    elif _PLAIN_COMMA_DEC_RE.fullmatch(raw_num):
        candidate = raw_num.replace(",", ".")
    elif _PLAIN_DOT_NUM_RE.fullmatch(raw_num):
        candidate = raw_num
    else:
        return None

    if len(candidate) <= 28:
        if "." not in candidate and candidate.isascii() and candidate.isdigit():
            return candidate.lstrip("0") or "0"
        if "." in candidate:
            int_part, frac_part = candidate.split(".", 1)
            if int_part.isascii() and int_part.isdigit() and frac_part.isascii() and frac_part.isdigit():
                int_clean = int_part.lstrip("0") or "0"
                frac_clean = frac_part.rstrip("0")
                return f"{int_clean}.{frac_clean}" if frac_clean else int_clean

    try:
        dec = Decimal(candidate).normalize()
    except InvalidOperation:
        return None
    text = format(dec, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _unit_kind(pre: str, post: str) -> str:
    if not pre and not post:
        return "plain"
    combined = f"{pre} {post}".lower()
    if "%" in combined or "percent" in combined or "pct" in combined:
        return "percent"
    if "€" in combined or "eur" in combined:
        return "eur"
    if "$" in combined or "usd" in combined:
        return "usd"
    if "£" in combined or "gbp" in combined:
        return "gbp"
    return "plain"


def extract_numbers(text: str) -> list[tuple[str, str, str]]:
    """Extract (canonical_value, unit_kind, raw_display) from citation-stripped text."""
    return [num[:3] for num in _extract_numbers(text)]


def _clean_for_numbers_norm(norm: str) -> str:
    cleaned = _LIST_PREFIX_RE.sub("", norm)
    if "/" in cleaned or "-" in cleaned:
        return _ISO_DATE_RE.sub(" ", cleaned)
    return cleaned


def _extract_numbers_norm(
    norm: str,
    *,
    context_norm: str | None = None,
    precomputed_hint: str | None = None,
    use_precomputed_hint: bool = False,
) -> list[tuple[str, str, str, str | None]]:
    if not _DIGIT_RE.search(norm):
        return []

    cleaned = _LIST_PREFIX_RE.sub("", norm)
    found: list[tuple[str, str, str, str | None]] = []

    if "/" in cleaned or "-" in cleaned:
        def _mask_date(match: re.Match[str]) -> str:
            raw_date = match.group(1)
            found.append((raw_date.replace("/", "-"), "date", raw_date, None))
            return " " * len(match.group(0))

        without_dates = _ISO_DATE_RE.sub(_mask_date, cleaned)
    else:
        without_dates = cleaned

    if not _DIGIT_RE.search(without_dates):
        return found

    if use_precomputed_hint or context_norm is not None:
        hint = (
            precomputed_hint
            if use_precomputed_hint
            else _decimal_sep_hint(_clean_for_numbers_norm(context_norm))  # type: ignore[arg-type]
        )
        for match in _NUMBER_RE.finditer(without_dates):
            raw_num = match.group("num")
            canon = _canonical_number(raw_num, hint)
            if canon is None:
                continue
            amb = _AMBIGUOUS_NUM_RE.fullmatch(raw_num)
            unresolved_sep = amb.group(1) if amb and hint is None else None
            if (match.group("sign") or match.group("sign_after")) and canon != "0":
                canon = f"-{canon}"
            pre = (match.group("pre") or "").strip()
            post = (match.group("post") or "").strip()
            found.append((canon, _unit_kind(pre, post), match.group(0).strip(), unresolved_sep))
        return found

    # Single-pass hint inference + token capture when context is self
    raw_items: list[tuple[str, bool, str, str, str]] = []
    sep_mask = 0
    for match in _NUMBER_RE.finditer(without_dates):
        raw_num = match.group("num")
        pre = (match.group("pre") or "").strip()
        post = (match.group("post") or "").strip()
        if sep_mask != 3 and not _AMBIGUOUS_NUM_RE.fullmatch(raw_num):
            has_unit = bool(pre or post)
            if _EU_DEC_HINT_RE.fullmatch(raw_num):
                sep_mask |= 1
            elif _US_THOU_DEC_RE.fullmatch(raw_num) or (
                _PLAIN_DOT_DEC_RE.fullmatch(raw_num) and (has_unit or raw_num.startswith("0"))
            ):
                sep_mask |= 2
        is_neg = bool(match.group("sign") or match.group("sign_after"))
        raw_items.append((raw_num, is_neg, pre, post, match.group(0).strip()))

    if not raw_items:
        return found

    hint = "," if sep_mask == 1 else ("." if sep_mask == 2 else None)
    for raw_num, is_neg, pre, post, display in raw_items:
        canon = _canonical_number(raw_num, hint)
        if canon is None:
            continue
        amb = _AMBIGUOUS_NUM_RE.fullmatch(raw_num)
        unresolved_sep = amb.group(1) if amb and hint is None else None
        if is_neg and canon != "0":
            canon = f"-{canon}"
        found.append((canon, _unit_kind(pre, post), display, unresolved_sep))
    return found


def _extract_numbers(
    text: str, context: str | None = None
) -> list[tuple[str, str, str, str | None]]:
    """Like extract_numbers, plus the separator of ambiguous tokens left unresolved.

    The decimal separator is inferred from ``context`` (defaults to ``text``).
    """
    return _extract_numbers_norm(
        normalize_text(text),
        context_norm=normalize_text(context) if context is not None else None,
    )


def _extract_normative_tags_norm(norm: str) -> list[str]:
    if not norm:
        return []
    tags: list[str] = []
    seen: set[str] = set()
    for regex in (_NORM_STANDARD_RE, _ASSET_CODE_RE):
        for match in regex.finditer(norm):
            raw = match.group(1)
            compact = _TAG_SEP_RE.sub("", raw).upper() if ("-" in raw or "_" in raw or " " in raw) else raw.upper()
            if compact not in seen:
                seen.add(compact)
                tags.append(compact)
    return tags


def extract_normative_tags(text: str) -> list[str]:
    """Extract normalized standards and asset/fault tags."""
    return _extract_normative_tags_norm(normalize_text(text))


def _extract_entity_candidates_norm(norm: str) -> list[tuple[str, bool]]:
    if not norm:
        return []
    entities: list[tuple[str, bool]] = []
    seen: set[str] = set()
    covered_words: set[str] = set()

    for match in _MULTI_ENTITY_RE.finditer(norm):
        phrase = match.group(1).strip()
        words = phrase.split()
        if words[0].lower() in _SAFE_SENTENCE_STARTERS and len(words) >= 2:
            phrase = " ".join(words[1:])
        key = phrase.lower() if phrase.isascii() else _fold_norm(phrase)
        if phrase and key not in seen and phrase.upper() not in _SAFE_GENERIC_ACRONYMS:
            seen.add(key)
            entities.append((phrase, False))
            for word in key.split():
                covered_words.add(word)

    for match in _SINGLE_ENTITY_RE.finditer(norm):
        tok = match.group(1).rstrip(".,;:")
        if not tok or not tok[0].isupper():
            continue
        if tok.upper() in _SAFE_GENERIC_ACRONYMS:
            continue
        if _NORM_STANDARD_RE.fullmatch(tok) or _ASSET_CODE_RE.fullmatch(tok):
            continue

        j = match.start() - 1
        while j >= 0 and norm[j].isspace():
            j -= 1
        at_sentence_start = j < 0 or norm[j] in ".!?:\n"
        is_acronym = tok.isupper() and len(tok) >= 2
        is_camel = any(ch.isupper() for ch in tok[1:]) and any(ch.islower() for ch in tok)
        has_digit = any(ch.isdigit() for ch in tok)

        soft_start = False
        if at_sentence_start and not (is_acronym or is_camel or has_digit):
            tok_lower = tok.lower()
            if tok_lower in _SAFE_SENTENCE_STARTERS or tok_lower in _STOPWORDS:
                continue
            soft_start = True

        key = tok.lower() if tok.isascii() else _fold_norm(tok)
        if key not in seen and key not in covered_words:
            seen.add(key)
            entities.append((tok, soft_start))

    return entities


def _extract_entity_candidates(text: str) -> list[tuple[str, bool]]:
    """Return (entity_text, is_soft_sentence_start) candidates."""
    return _extract_entity_candidates_norm(normalize_text(text))


def extract_entities(text: str) -> list[str]:
    """Deterministically extract candidate proper entities and acronyms."""
    return [ent for ent, _ in _extract_entity_candidates(text)]


def _content_tokens_norm(norm: str) -> set[str]:
    folded = _fold_norm(norm)
    return {
        m.group(0)
        for m in _CONTENT_TOKEN_RE.finditer(folded)
        if m.group(0) not in _STOPWORDS
    }


def _content_tokens(text: str) -> set[str]:
    return _content_tokens_norm(normalize_text(text))


def _split_sentences_norm(norm: str) -> list[str]:
    norm = norm.strip()
    if not norm:
        return []
    raw_parts: list[str] = []
    for line in norm.splitlines():
        line = line.strip()
        if not line:
            continue
        for part in _SENTENCE_SPLIT_RE.split(line):
            part = part.strip()
            if part:
                raw_parts.append(part)

    merged: list[str] = []
    pending_prefix = ""
    for part in raw_parts:
        if _LIST_ONLY_PART_RE.fullmatch(part):
            pending_prefix = f"{pending_prefix} {part}".strip() if pending_prefix else part
            continue
        if pending_prefix:
            part = f"{pending_prefix} {part}".strip()
            pending_prefix = ""
        stripped = strip_citations(part).strip(" .,:;")
        if not stripped and merged:
            merged[-1] = f"{merged[-1]} {part}".strip()
        else:
            merged.append(part)
    if pending_prefix:
        merged.append(pending_prefix)
    return merged


def _split_sentences(text: str) -> list[str]:
    return _split_sentences_norm(normalize_text(text))


def _is_explicit_abstention_stripped(stripped_norm: str) -> bool:
    folded = _fold_norm(stripped_norm).strip()
    return any(marker in folded for marker in _ABSTENTION_MARKERS)


def _is_explicit_abstention(text: str) -> bool:
    return _is_explicit_abstention_stripped(normalize_text(strip_citations(text)))


def _number_supported(
    num_tuple: tuple[str, str, str, str | None],
    chunk_numbers: Sequence[tuple[str, str, str, str | None]],
) -> bool:
    val, unit, _, sep = num_tuple
    for c_val, c_unit, _, c_sep in chunk_numbers:
        if c_val != val:
            continue
        # Unresolved "1,125" vs "1.125" may differ 1000x across locales: fail closed.
        if sep and c_sep and sep != c_sep:
            continue
        if unit == "date":
            if c_unit == "date":
                return True
        elif unit == "plain":
            if c_unit != "date":
                return True
        elif c_unit == unit:
            return True
    return False


def _entity_supported(
    entity: str,
    folded_chunk_text: str,
    *,
    soft_sentence_start: bool = False,
) -> bool:
    _ = soft_sentence_start
    folded_entity = fold_text(entity)
    m = len(folded_entity)
    if m == 0:
        return re.search(r"(?<![a-z0-9])(?![a-z0-9])", folded_chunk_text) is not None
    n = len(folded_chunk_text)
    idx = folded_chunk_text.find(folded_entity)
    while idx != -1:
        left_ok = idx == 0 or not (
            ("a" <= folded_chunk_text[idx - 1] <= "z")
            or ("0" <= folded_chunk_text[idx - 1] <= "9")
        )
        if left_ok:
            end = idx + m
            right_ok = end == n or not (
                ("a" <= folded_chunk_text[end] <= "z")
                or ("0" <= folded_chunk_text[end] <= "9")
            )
            if right_ok:
                return True
        idx = folded_chunk_text.find(folded_entity, idx + 1)
    return False


@lru_cache(maxsize=64)
def _compile_chunk_evidence(chunks: tuple[CorpusChunk, ...]) -> _ChunkEvidence:
    if len(chunks) == 1:
        c = chunks[0]
        combined_chunk_text = f"{c.title} {c.content}"
        combined_with_meta = f"{c.doc_id} {c.section} {c.title} {c.content}"
    else:
        combined_chunk_text = " ".join(f"{c.title} {c.content}" for c in chunks)
        combined_with_meta = " ".join(
            f"{c.doc_id} {c.section} {c.title} {c.content}" for c in chunks
        )

    norm_chunk = normalize_text(combined_chunk_text)
    norm_meta = normalize_text(combined_with_meta)
    return _ChunkEvidence(
        non_ascii_meta=None if combined_with_meta.isascii() else combined_with_meta,
        chunk_numbers=tuple(_extract_numbers_norm(norm_chunk)),
        chunk_norm_tags=frozenset(_extract_normative_tags_norm(norm_meta)),
        folded_chunk_meta=_fold_norm(norm_meta),
        chunk_tokens=frozenset(_content_tokens_norm(norm_chunk)),
        chunk_neg=bool(_NEGATION_RE.search(combined_chunk_text)),
        chunk_aff=bool(_AFFIRMATION_RE.search(combined_chunk_text)),
    )


def evaluate_case(
    store: EvalCorpusStore,
    question: str,
    answer: str,
    *,
    case_id: str = "case-1",
    expected_verdict: Verdict | str | None = None,
    min_overlap: float = 0.25,
) -> EvalCaseResult:
    """Evaluate a RAG answer against the indexed SQLite FTS5 corpus."""
    if not isinstance(question, str) or not isinstance(answer, str):
        raise ValueError("question and answer must be strings")
    if "\x00" in question or "\x00" in answer:
        raise ValueError("question and answer must not contain null bytes")

    expected: Verdict | None = None
    if expected_verdict is not None:
        expected = (
            expected_verdict
            if isinstance(expected_verdict, Verdict)
            else Verdict(str(expected_verdict).upper())
        )

    norm_question = normalize_text(question).strip()
    norm_answer = normalize_text(answer).strip()
    hits: list[SearchHit] = store.search_corpus(norm_question, limit=3)
    supporting_hits = tuple(hit.chunk.ref for hit in hits)

    if not norm_answer:
        violations = (Violation("EMPTY_ANSWER", "Answer is empty."),)
        verdict = Verdict.ABSTAIN
        return EvalCaseResult(
            case_id=case_id,
            question=norm_question,
            answer=norm_answer,
            verdict=verdict,
            expected_verdict=expected,
            verdict_match=(verdict == expected) if expected else None,
            faithfulness_score=0.0,
            violations=violations,
            supporting_hits=supporting_hits,
        )

    all_cits, malformed_cits = _extract_citations_norm(norm_answer, want_malformed=True)
    unique_cits = list(dict.fromkeys(all_cits))
    cited_refs = tuple(f"[{d}#{s}]" for d, s in unique_cits)

    if len(unique_cits) == 1:
        pair = unique_cits[0]
        chunk_cache: dict[tuple[str, str], CorpusChunk | None] = {pair: store.get_chunk(pair[0], pair[1])}
    elif unique_cits:
        get_chunks_batch = getattr(store, "get_chunks_batch", None)
        if callable(get_chunks_batch):
            chunk_cache = get_chunks_batch(unique_cits)
        else:
            chunk_cache = {pair: store.get_chunk(pair[0], pair[1]) for pair in unique_cits}
    else:
        chunk_cache = {}

    verified_refs_list: list[str] = []
    unknown_refs_list: list[str] = []
    for pair, ref in zip(unique_cits, cited_refs):
        if chunk_cache.get(pair) is None:
            unknown_refs_list.append(ref)
        else:
            verified_refs_list.append(ref)

    violations: list[Violation] = []
    for bad in malformed_cits:
        violations.append(Violation("MALFORMED_CITATION", f"Malformed citation syntax: {bad}"))
    for unk in unknown_refs_list:
        violations.append(Violation("UNKNOWN_CITATION", f"Citation not found in corpus: {unk}"))

    stripped_answer = strip_citations(norm_answer) if all_cits else norm_answer

    # Single-pass homoglyph & non-Latin scan over stripped_answer
    non_latin_answer_words: list[str] = []
    if not stripped_answer.isascii():
        for match in _WORD_TOKEN_RE.finditer(stripped_answer):
            word = match.group(0)
            if word.isascii():
                continue
            has_mixed, has_non_latin = _classify_word_scripts(word)
            if has_mixed:
                violations.append(
                    Violation(
                        "HOMOGLYPH_SPOOFING",
                        f"Mixed-script homoglyph detected in token: {word}",
                    )
                )
            elif has_non_latin:
                non_latin_answer_words.append(word)

    if _is_explicit_abstention_stripped(stripped_answer):
        q_nums = _extract_numbers_norm(norm_question)
        a_nums = _extract_numbers_norm(stripped_answer)
        extra_nums = [
            num[2] for num in a_nums if not _number_supported(num, q_nums)
        ]
        for disp in extra_nums:
            violations.append(
                Violation(
                    "UNSUPPORTED_NUMBER",
                    f"Abstention response introduced unsupported numeric claim: {disp}",
                )
            )
        abstention_body = _ABSTENTION_STRIP_RE.sub(" ", stripped_answer)
        q_tags = set(_extract_normative_tags_norm(norm_question))
        extra_tags: list[str] = []
        for tag in _extract_normative_tags_norm(abstention_body):
            if tag not in q_tags:
                extra_tags.append(tag)
                violations.append(
                    Violation(
                        "UNSUPPORTED_NORMATIVE_TAG",
                        f"Abstention response introduced unsupported normative tag: {tag}",
                    )
                )
        folded_question = _fold_norm(norm_question)
        extra_entities: list[str] = []
        for ent, _ in _extract_entity_candidates_norm(abstention_body):
            if not _entity_supported(ent, folded_question):
                extra_entities.append(ent)
                violations.append(
                    Violation(
                        "UNSUPPORTED_ENTITY",
                        f"Abstention response introduced unsupported entity: {ent}",
                    )
                )
        for word in non_latin_answer_words:
            if word not in norm_question:
                violations.append(
                    Violation(
                        "HOMOGLYPH_SPOOFING",
                        f"Non-Latin script token in abstention absent from question: {word}",
                    )
                )
        verdict = Verdict.HALLUCINATION_BLOCKED if violations else Verdict.ABSTAIN
        score = 0.0 if violations else 1.0
        return EvalCaseResult(
            case_id=case_id,
            question=norm_question,
            answer=norm_answer,
            verdict=verdict,
            expected_verdict=expected,
            verdict_match=(verdict == expected) if expected else None,
            faithfulness_score=score,
            cited_refs=cited_refs,
            verified_refs=tuple(verified_refs_list),
            unknown_refs=tuple(unknown_refs_list),
            unsupported_numbers=tuple(extra_nums),
            unsupported_entities=tuple(dict.fromkeys(extra_entities)),
            unsupported_norm_tags=tuple(dict.fromkeys(extra_tags)),
            violations=tuple(violations),
            supporting_hits=supporting_hits,
        )

    if not all_cits and not malformed_cits:
        violations.append(
            Violation("MISSING_CITATION", "Factual answer contains zero [doc_id#section] citations.")
        )

    sentences = _split_sentences_norm(norm_answer)
    unsupported_numbers: list[str] = []
    unsupported_entities: list[str] = []
    unsupported_norm_tags: list[str] = []
    supported_sentences = 0

    answer_hint_computed = False
    answer_hint: str | None = None
    single_exact_sentence = len(sentences) == 1 and sentences[0] == norm_answer

    for idx, sentence in enumerate(sentences):
        if not all_cits:
            sent_cits: list[tuple[str, str]] = []
            sent_stripped = sentence.strip()
        elif single_exact_sentence:
            sent_cits = all_cits
            sent_stripped = stripped_answer.strip()
        else:
            sent_cits, _ = _extract_citations_norm(sentence, want_malformed=False)
            sent_stripped = (strip_citations(sentence) if sent_cits else sentence).strip()
        sent_tokens = _content_tokens_norm(sent_stripped)

        if not sent_cits:
            if (
                sent_tokens
                or _extract_numbers_norm(sent_stripped)
                or _extract_entity_candidates_norm(sent_stripped)
            ):
                violations.append(
                    Violation(
                        "UNGROUNDED_SENTENCE",
                        "Sentence makes factual claim without an inline [doc_id#section] citation.",
                        sentence_index=idx,
                    )
                )
            continue

        resolved_chunks = tuple(
            chunk
            for d, s in sent_cits
            if (chunk := chunk_cache.get((d, s))) is not None
        )
        if not resolved_chunks:
            # Already recorded as UNKNOWN_CITATION above
            continue

        evidence = _compile_chunk_evidence(resolved_chunks)
        sent_violations: list[Violation] = []

        if _DIGIT_RE.search(sent_stripped):
            if not answer_hint_computed and _AMBIGUOUS_NUM_RE.search(sent_stripped):
                answer_hint = _decimal_sep_hint(_clean_for_numbers_norm(stripped_answer))
                answer_hint_computed = True
            for num in _extract_numbers_norm(
                sent_stripped,
                precomputed_hint=answer_hint,
                use_precomputed_hint=True,
            ):
                if not _number_supported(num, evidence.chunk_numbers):
                    unsupported_numbers.append(num[2])
                    sent_violations.append(
                        Violation(
                            "UNSUPPORTED_NUMBER",
                            f"Numeric/currency/date claim {num[2]!r} absent from cited chunk(s).",
                            sentence_index=idx,
                        )
                    )

        for tag in _extract_normative_tags_norm(sent_stripped):
            if tag not in evidence.chunk_norm_tags:
                unsupported_norm_tags.append(tag)
                sent_violations.append(
                    Violation(
                        "UNSUPPORTED_NORMATIVE_TAG",
                        f"Normative/asset tag {tag!r} absent from cited chunk(s).",
                        sentence_index=idx,
                    )
                )

        for ent, soft_start in _extract_entity_candidates_norm(sent_stripped):
            if not _entity_supported(ent, evidence.folded_chunk_meta, soft_sentence_start=soft_start):
                unsupported_entities.append(ent)
                sent_violations.append(
                    Violation(
                        "UNSUPPORTED_ENTITY",
                        f"Entity {ent!r} absent from cited chunk(s).",
                        sentence_index=idx,
                    )
                )

        if not sent_stripped.isascii():
            non_ascii_meta = evidence.non_ascii_meta
            for match in _WORD_TOKEN_RE.finditer(sent_stripped):
                word = match.group(0)
                if word.isascii():
                    continue
                has_mixed, has_non_latin = _classify_word_scripts(word)
                if has_non_latin and not has_mixed:
                    if non_ascii_meta is None or word not in non_ascii_meta:
                        sent_violations.append(
                            Violation(
                                "HOMOGLYPH_SPOOFING",
                                f"Non-Latin script token {word!r} absent from cited chunk(s).",
                                sentence_index=idx,
                            )
                        )

        # Polarity contradiction check
        if evidence.chunk_neg != evidence.chunk_aff:
            sent_neg = bool(_NEGATION_RE.search(sent_stripped))
            sent_aff = bool(_AFFIRMATION_RE.search(sent_stripped))
            if (evidence.chunk_neg and sent_aff and not sent_neg) or (
                evidence.chunk_aff and sent_neg and not sent_aff
            ):
                sent_violations.append(
                    Violation(
                        "POLARITY_CONTRADICTION",
                        "Sentence polarity contradicts cited source chunk.",
                        sentence_index=idx,
                    )
                )

        # Lexical faithfulness overlap check
        if len(sent_tokens) >= 3:
            chunk_tokens = evidence.chunk_tokens
            matched = sum(1 for tok in sent_tokens if tok in chunk_tokens)
            overlap = matched / len(sent_tokens)
            if overlap < min_overlap:
                sent_violations.append(
                    Violation(
                        "LOW_LEXICAL_SUPPORT",
                        f"Lexical support {overlap:.2f} below threshold {min_overlap:.2f}.",
                        sentence_index=idx,
                    )
                )

        if not sent_violations:
            supported_sentences += 1
        violations.extend(sent_violations)

    if violations:
        verdict = Verdict.HALLUCINATION_BLOCKED
    else:
        verdict = Verdict.PASS

    if not sentences or unknown_refs_list or malformed_cits or not all_cits:
        faithfulness = 0.0
    else:
        faithfulness = round(supported_sentences / len(sentences), 4)
        if verdict == Verdict.HALLUCINATION_BLOCKED and faithfulness == 1.0:
            faithfulness = 0.0

    return EvalCaseResult(
        case_id=case_id,
        question=norm_question,
        answer=norm_answer,
        verdict=verdict,
        expected_verdict=expected,
        verdict_match=(verdict == expected) if expected else None,
        faithfulness_score=faithfulness,
        cited_refs=cited_refs,
        verified_refs=tuple(verified_refs_list),
        unknown_refs=tuple(unknown_refs_list),
        unsupported_numbers=tuple(dict.fromkeys(unsupported_numbers)),
        unsupported_entities=tuple(dict.fromkeys(unsupported_entities)),
        unsupported_norm_tags=tuple(dict.fromkeys(unsupported_norm_tags)),
        violations=tuple(violations),
        supporting_hits=supporting_hits,
    )
