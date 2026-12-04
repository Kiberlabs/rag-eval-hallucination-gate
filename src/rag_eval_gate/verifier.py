"""Deterministic RAG citation faithfulness verifier and hallucination gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum
import re
from typing import Any, Sequence
import unicodedata

from rag_eval_gate.store import CorpusChunk, EvalCorpusStore, SearchHit

CITATION_RE = re.compile(
    r"\[([A-Za-z0-9][A-Za-z0-9._-]{0,63})#([A-Za-z0-9][A-Za-z0-9._-]{0,63})\]"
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


def normalize_text(text: str) -> str:
    """Normalize zero-width chars, Unicode minus, and NFKC canonicalization."""
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    return unicodedata.normalize("NFKC", cleaned).replace("\u2212", "-")


def fold_text(text: str) -> str:
    """Accent-fold and case-fold text for deterministic bilingual matching."""
    nfkc = normalize_text(text)
    decomposed = unicodedata.normalize("NFKD", nfkc)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def strip_citations(text: str) -> str:
    """Remove valid [doc_id#section] markers before claim extraction."""
    return CITATION_RE.sub(" ", text)


def _has_mixed_script_homoglyph(token: str) -> bool:
    scripts: set[str] = set()
    for ch in token:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if "LATIN" in name:
            scripts.add("LATIN")
        elif "CYRILLIC" in name:
            scripts.add("CYRILLIC")
        elif "GREEK" in name:
            scripts.add("GREEK")
    return len(scripts) > 1


def _has_non_latin_script(token: str) -> bool:
    return any(ch.isalpha() and "LATIN" not in unicodedata.name(ch, "") for ch in token)


_ABSTENTION_STRIP_RE = re.compile(
    "|".join(re.escape(m) for m in sorted(_ABSTENTION_MARKERS, key=len, reverse=True)),
    re.IGNORECASE,
)


def extract_citations(text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Return (valid (doc_id, section) pairs, malformed bracket refs)."""
    norm = normalize_text(text)
    valid: list[tuple[str, str]] = []
    malformed: list[str] = []
    for match in ANY_BRACKET_RE.finditer(norm):
        inner = match.group(1).strip()
        cit_match = CITATION_RE.fullmatch(f"[{inner}]")
        if cit_match:
            valid.append((cit_match.group(1), cit_match.group(2)))
        elif "#" in inner or DOC_LIKE_BRACKET_RE.fullmatch(inner):
            malformed.append(f"[{inner}]")
    return valid, malformed


# Single separator + exactly 3 digits: "1,125" is 1125 (US) or 1.125 (EU); "1.125" the reverse.
_AMBIGUOUS_NUM_RE = re.compile(r"[1-9]\d{0,2}([.,])\d{3}")


def _decimal_sep_hint(text: str) -> str | None:
    """Infer the decimal separator from unambiguous tokens in text; None if absent or conflicting."""
    seps: set[str] = set()
    for match in _NUMBER_RE.finditer(text):
        raw = match.group("num")
        if _AMBIGUOUS_NUM_RE.fullmatch(raw):
            continue
        has_unit = bool((match.group("pre") or "").strip() or (match.group("post") or "").strip())
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+,\d+|\d+,\d+", raw):
            seps.add(",")
        elif re.fullmatch(r"\d{1,3}(?:,\d{3})+\.\d+", raw) or (
            # bare "2.1" is usually a section/version number, so only unit-bound or 0.x counts
            re.fullmatch(r"\d+\.\d+", raw) and (has_unit or raw.startswith("0"))
        ):
            seps.add(".")
    return seps.pop() if len(seps) == 1 else None


def _canonical_number(raw_num: str, decimal_sep: str | None = None) -> str | None:
    amb = _AMBIGUOUS_NUM_RE.fullmatch(raw_num)
    if amb and decimal_sep == amb.group(1):
        candidate = raw_num.replace(decimal_sep, ".")
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+,\d+", raw_num):
        candidate = raw_num.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?", raw_num):
        candidate = raw_num.replace(",", "")
    elif re.fullmatch(r"[1-9]\d{0,2}(?:\.\d{3})+", raw_num):
        candidate = raw_num.replace(".", "")
    elif re.fullmatch(r"\d+,\d+", raw_num):
        candidate = raw_num.replace(",", ".")
    elif re.fullmatch(r"\d+(?:\.\d+)?", raw_num):
        candidate = raw_num
    else:
        return None
    try:
        dec = Decimal(candidate).normalize()
    except InvalidOperation:
        return None
    text = format(dec, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _unit_kind(pre: str, post: str) -> str:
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


def _clean_for_numbers(text: str) -> str:
    return _ISO_DATE_RE.sub(" ", _LIST_PREFIX_RE.sub("", normalize_text(text)))


def _extract_numbers(
    text: str, context: str | None = None
) -> list[tuple[str, str, str, str | None]]:
    """Like extract_numbers, plus the separator of ambiguous tokens left unresolved.

    The decimal separator is inferred from ``context`` (defaults to ``text``).
    """
    cleaned = _LIST_PREFIX_RE.sub("", normalize_text(text))
    found: list[tuple[str, str, str, str | None]] = []
    hint = _decimal_sep_hint(_clean_for_numbers(text if context is None else context))

    def _mask_date(match: re.Match[str]) -> str:
        raw_date = match.group(1)
        found.append((raw_date.replace("/", "-"), "date", raw_date, None))
        return " " * len(match.group(0))

    without_dates = _ISO_DATE_RE.sub(_mask_date, cleaned)
    for match in _NUMBER_RE.finditer(without_dates):
        raw_num = match.group("num")
        canon = _canonical_number(raw_num, hint)
        amb = _AMBIGUOUS_NUM_RE.fullmatch(raw_num)
        unresolved_sep = amb.group(1) if amb and hint is None else None
        if canon is None:
            continue
        is_neg = bool(match.group("sign") or match.group("sign_after"))
        if is_neg and canon != "0":
            canon = f"-{canon}"
        pre = (match.group("pre") or "").strip()
        post = (match.group("post") or "").strip()
        unit = _unit_kind(pre, post)
        display = match.group(0).strip()
        found.append((canon, unit, display, unresolved_sep))
    return found


def extract_normative_tags(text: str) -> list[str]:
    """Extract normalized standards and asset/fault tags."""
    norm = normalize_text(text)
    tags: list[str] = []
    seen: set[str] = set()
    for regex in (_NORM_STANDARD_RE, _ASSET_CODE_RE):
        for match in regex.finditer(norm):
            raw = match.group(1)
            compact = re.sub(r"[-_\s]+", "", raw).upper()
            if compact not in seen:
                seen.add(compact)
                tags.append(compact)
    return tags


def _extract_entity_candidates(text: str) -> list[tuple[str, bool]]:
    """Return (entity_text, is_soft_sentence_start) candidates."""
    norm = normalize_text(text)
    entities: list[tuple[str, bool]] = []
    seen: set[str] = set()

    # Multi-word capitalized phrases (e.g., "Oracle Cloud", "Shop Profit Labs")
    covered_words: set[str] = set()
    for match in re.finditer(r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)+)\b", norm):
        phrase = match.group(1).strip()
        words = phrase.split()
        if words[0].lower() in _SAFE_SENTENCE_STARTERS and len(words) >= 2:
            phrase = " ".join(words[1:])
        key = fold_text(phrase)
        if phrase and key not in seen and phrase.upper() not in _SAFE_GENERIC_ACRONYMS:
            seen.add(key)
            entities.append((phrase, False))
            for word in phrase.split():
                covered_words.add(fold_text(word))

    # Single tokens: acronyms, CamelCase, alphanumeric, or capitalized nouns
    tokens = list(re.finditer(r"\b([A-Za-z][A-Za-z0-9_.-]{1,40})\b", norm))
    for match in tokens:
        tok = match.group(1).rstrip(".,;:")
        if not tok or not tok[0].isupper():
            continue
        if tok.upper() in _SAFE_GENERIC_ACRONYMS:
            continue
        if _NORM_STANDARD_RE.fullmatch(tok) or _ASSET_CODE_RE.fullmatch(tok):
            continue

        start = match.start()
        prefix = norm[:start].rstrip()
        at_sentence_start = not prefix or prefix[-1] in ".!?:\n"
        is_acronym = tok.isupper() and len(tok) >= 2
        is_camel = any(ch.isupper() for ch in tok[1:]) and any(ch.islower() for ch in tok)
        has_digit = any(ch.isdigit() for ch in tok)

        soft_start = False
        if at_sentence_start and not (is_acronym or is_camel or has_digit):
            if tok.lower() in _SAFE_SENTENCE_STARTERS or tok.lower() in _STOPWORDS:
                continue
            soft_start = True

        key = fold_text(tok)
        if key not in seen and key not in covered_words:
            seen.add(key)
            entities.append((tok, soft_start))

    return entities


def extract_entities(text: str) -> list[str]:
    """Deterministically extract candidate proper entities and acronyms."""
    return [ent for ent, _ in _extract_entity_candidates(text)]


def _content_tokens(text: str) -> set[str]:
    folded = fold_text(text)
    tokens = re.findall(r"[a-z0-9]{3,}", folded)
    return {tok for tok in tokens if tok not in _STOPWORDS}


def _split_sentences(text: str) -> list[str]:
    norm = normalize_text(text).strip()
    if not norm:
        return []
    raw_parts: list[str] = []
    for line in norm.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = re.split(r"(?<!\d)(?<=[.!?])\s+(?=[A-Za-z0-9ÁÉÍÓÚÑáéíóúñ\"'\[¿¡])", line)
        for part in parts:
            part = part.strip()
            if part:
                raw_parts.append(part)

    merged: list[str] = []
    pending_prefix = ""
    for part in raw_parts:
        if re.fullmatch(r"\d+[.)]", part):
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


def _is_explicit_abstention(text: str) -> bool:
    folded = fold_text(strip_citations(text)).strip()
    return any(marker in folded for marker in _ABSTENTION_MARKERS)


def _number_supported(
    num_tuple: tuple[str, str, str, str | None],
    chunk_numbers: Sequence[tuple[str, str, str, str | None]],
) -> bool:
    val, unit, _, sep = num_tuple

    def _matches(c_val: str, c_unit: str, c_sep: str | None) -> bool:
        if c_val != val:
            return False
        # Unresolved "1,125" vs "1.125" may differ 1000x across locales: fail closed.
        if sep and c_sep and sep != c_sep:
            return False
        if unit == "date":
            return c_unit == "date"
        if unit == "plain":
            return c_unit != "date"
        return c_unit == unit

    return any(_matches(c_val, c_unit, c_sep) for c_val, c_unit, _, c_sep in chunk_numbers)


def _entity_supported(
    entity: str,
    folded_chunk_text: str,
    *,
    soft_sentence_start: bool = False,
) -> bool:
    _ = soft_sentence_start
    folded_entity = fold_text(entity)
    pattern = r"(?<![a-z0-9])" + re.escape(folded_entity) + r"(?![a-z0-9])"
    return re.search(pattern, folded_chunk_text) is not None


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

    all_cits, malformed_cits = extract_citations(norm_answer)
    cited_refs_list = [f"[{d}#{s}]" for d, s in all_cits]
    cited_refs = tuple(dict.fromkeys(cited_refs_list))

    chunk_cache: dict[tuple[str, str], CorpusChunk | None] = {}
    verified_refs_list: list[str] = []
    unknown_refs_list: list[str] = []
    for doc_id, section in all_cits:
        key = (doc_id, section)
        if key not in chunk_cache:
            chunk_cache[key] = store.get_chunk(doc_id, section)
        ref = f"[{doc_id}#{section}]"
        if chunk_cache[key] is None:
            if ref not in unknown_refs_list:
                unknown_refs_list.append(ref)
        elif ref not in verified_refs_list:
            verified_refs_list.append(ref)

    violations: list[Violation] = []
    for bad in malformed_cits:
        violations.append(Violation("MALFORMED_CITATION", f"Malformed citation syntax: {bad}"))
    for unk in unknown_refs_list:
        violations.append(Violation("UNKNOWN_CITATION", f"Citation not found in corpus: {unk}"))

    # Detect mixed-script homoglyph spoofing anywhere in answer text
    stripped_answer = strip_citations(norm_answer)
    for word in re.findall(r"[^\s\[\],.;:!?]+", stripped_answer):
        if _has_mixed_script_homoglyph(word):
            violations.append(
                Violation("HOMOGLYPH_SPOOFING", f"Mixed-script homoglyph detected in token: {word}")
            )

    if _is_explicit_abstention(norm_answer):
        q_nums = _extract_numbers(norm_question)
        a_nums = _extract_numbers(stripped_answer)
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
        q_tags = set(extract_normative_tags(norm_question))
        extra_tags: list[str] = []
        for tag in extract_normative_tags(abstention_body):
            if tag not in q_tags:
                extra_tags.append(tag)
                violations.append(
                    Violation(
                        "UNSUPPORTED_NORMATIVE_TAG",
                        f"Abstention response introduced unsupported normative tag: {tag}",
                    )
                )
        folded_question = fold_text(norm_question)
        extra_entities: list[str] = []
        for ent, _ in _extract_entity_candidates(abstention_body):
            if not _entity_supported(ent, folded_question):
                extra_entities.append(ent)
                violations.append(
                    Violation(
                        "UNSUPPORTED_ENTITY",
                        f"Abstention response introduced unsupported entity: {ent}",
                    )
                )
        for word in re.findall(r"[^\s\[\],.;:!?]+", stripped_answer):
            if _has_non_latin_script(word) and not _has_mixed_script_homoglyph(word):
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

    sentences = _split_sentences(norm_answer)
    unsupported_numbers: list[str] = []
    unsupported_entities: list[str] = []
    unsupported_norm_tags: list[str] = []
    supported_sentences = 0

    for idx, sentence in enumerate(sentences):
        sent_cits, _ = extract_citations(sentence)
        sent_stripped = strip_citations(sentence).strip()
        sent_tokens = _content_tokens(sent_stripped)
        sent_violations: list[Violation] = []

        if not sent_cits:
            if sent_tokens or extract_numbers(sent_stripped) or extract_entities(sent_stripped):
                sent_violations.append(
                    Violation(
                        "UNGROUNDED_SENTENCE",
                        "Sentence makes factual claim without an inline [doc_id#section] citation.",
                        sentence_index=idx,
                    )
                )
            violations.extend(sent_violations)
            continue

        resolved_chunks = [
            chunk_cache[(d, s)]
            for d, s in sent_cits
            if chunk_cache.get((d, s)) is not None
        ]
        if not resolved_chunks:
            # Already recorded as UNKNOWN_CITATION above
            continue

        combined_chunk_text = " ".join(
            f"{c.title} {c.content}" for c in resolved_chunks
        )
        combined_with_meta = " ".join(
            f"{c.doc_id} {c.section} {c.title} {c.content}" for c in resolved_chunks
        )
        chunk_numbers = _extract_numbers(combined_chunk_text)
        chunk_norm_tags = set(extract_normative_tags(combined_with_meta))
        folded_chunk_meta = fold_text(combined_with_meta)
        chunk_tokens = _content_tokens(combined_chunk_text)

        for num in _extract_numbers(sent_stripped, context=stripped_answer):
            if not _number_supported(num, chunk_numbers):
                unsupported_numbers.append(num[2])
                sent_violations.append(
                    Violation(
                        "UNSUPPORTED_NUMBER",
                        f"Numeric/currency/date claim {num[2]!r} absent from cited chunk(s).",
                        sentence_index=idx,
                    )
                )

        for tag in extract_normative_tags(sent_stripped):
            if tag not in chunk_norm_tags:
                unsupported_norm_tags.append(tag)
                sent_violations.append(
                    Violation(
                        "UNSUPPORTED_NORMATIVE_TAG",
                        f"Normative/asset tag {tag!r} absent from cited chunk(s).",
                        sentence_index=idx,
                    )
                )

        for ent, soft_start in _extract_entity_candidates(sent_stripped):
            if not _entity_supported(ent, folded_chunk_meta, soft_sentence_start=soft_start):
                unsupported_entities.append(ent)
                sent_violations.append(
                    Violation(
                        "UNSUPPORTED_ENTITY",
                        f"Entity {ent!r} absent from cited chunk(s).",
                        sentence_index=idx,
                    )
                )

        for word in re.findall(r"[^\s\[\],.;:!?]+", sent_stripped):
            if _has_non_latin_script(word) and not _has_mixed_script_homoglyph(word):
                if word not in combined_with_meta:
                    sent_violations.append(
                        Violation(
                            "HOMOGLYPH_SPOOFING",
                            f"Non-Latin script token {word!r} absent from cited chunk(s).",
                            sentence_index=idx,
                        )
                    )

        # Polarity contradiction check
        sent_neg = bool(_NEGATION_RE.search(sent_stripped))
        sent_aff = bool(_AFFIRMATION_RE.search(sent_stripped))
        chunk_neg = bool(_NEGATION_RE.search(combined_chunk_text))
        chunk_aff = bool(_AFFIRMATION_RE.search(combined_chunk_text))
        if (chunk_neg and not chunk_aff and sent_aff and not sent_neg) or (
            chunk_aff and not chunk_neg and sent_neg and not sent_aff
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
            overlap = len(sent_tokens & chunk_tokens) / len(sent_tokens)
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
