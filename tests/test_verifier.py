from __future__ import annotations

import pytest

from rag_eval_gate.store import EvalCorpusStore
from rag_eval_gate.verifier import (
    Verdict,
    evaluate_case,
    extract_citations,
    extract_entities,
    extract_normative_tags,
    extract_numbers,
)


def _seeded_store() -> EvalCorpusStore:
    store = EvalCorpusStore(":memory:")
    store.ingest_chunks([
        {
            "doc_id": "POL-GDPR-2026",
            "section": "art-33",
            "title": "EU Breach Notification SLA",
            "content": (
                "Under GDPR Article 33, processors operating Supabase Row Level Security "
                "must notify the data controller within 72 hours of confirming a personal "
                "data breach. Unencrypted exports are strictly prohibited."
            ),
        },
        {
            "doc_id": "OPS-PROFIT-2026",
            "section": "sec-2.1",
            "title": "Marketplace Margin & Payout Policy",
            "content": (
                "ShopProfitLabs reserves 12% for marketplace commission and 4% for return "
                "allowance. Invoices of 1.250,50 EUR settle on 2026-11-25 via SEPA; "
                "USD payouts are permitted only above $2,400.00."
            ),
        },
        {
            "doc_id": "MAN-CNC402",
            "section": "sec-4.2",
            "title": "Spindle Thermal Fault E-404",
            "content": (
                "Equipment CNC-402 triggers fault E-404 under ISO 13849 when coolant "
                "pressure drops below 2.5 bar."
            ),
        },
        {
            "doc_id": "SLA-ES-2026",
            "section": "sec-1.1",
            "title": "Acuerdo de Nivel de Servicio P1",
            "content": (
                "Las incidencias críticas P1 en Madrid requieren respuesta en 15 minutos "
                "y cumplimiento RGPD."
            ),
        },
    ])
    return store


def test_pass_grounded_single_sentence_with_inline_citation() -> None:
    with _seeded_store() as store:
        res = evaluate_case(
            store,
            "What is the GDPR breach notification window?",
            "Under GDPR, processors using Supabase must notify the controller within 72 hours [POL-GDPR-2026#art-33].",
            expected_verdict=Verdict.PASS,
        )
        assert res.verdict == Verdict.PASS
        assert res.verdict_match is True
        assert res.faithfulness_score == 1.0
        assert res.verified_refs == ("[POL-GDPR-2026#art-33]",)
        assert res.violations == ()


def test_pass_multi_sentence_with_list_prefix_numbers() -> None:
    with _seeded_store() as store:
        answer = (
            "1. Under GDPR, processors using Supabase must notify within 72 hours [POL-GDPR-2026#art-33].\n"
            "2. ShopProfitLabs reserves 12% for marketplace commission [OPS-PROFIT-2026#sec-2.1]."
        )
        res = evaluate_case(store, "Summarize breach and commission rules.", answer)
        assert res.verdict == Verdict.PASS
        assert res.faithfulness_score == 1.0


def test_abstain_explicit_en_and_es_markers() -> None:
    with _seeded_store() as store:
        r_en = evaluate_case(
            store,
            "What is the warranty for quantum HSM keys in Antarctica?",
            "INSUFFICIENT_EVIDENCE: No verified section covers quantum HSM keys in Antarctica.",
            expected_verdict=Verdict.ABSTAIN,
        )
        r_es = evaluate_case(
            store,
            "¿Cuál es la política de reembolso cripto?",
            "Sin evidencia suficiente en los documentos indexados para responder.",
            expected_verdict=Verdict.ABSTAIN,
        )
        assert r_en.verdict == Verdict.ABSTAIN
        assert r_en.faithfulness_score == 1.0
        assert r_es.verdict == Verdict.ABSTAIN
        assert r_es.faithfulness_score == 1.0


def test_abstain_empty_answer() -> None:
    with _seeded_store() as store:
        res = evaluate_case(store, "Question?", "   ")
        assert res.verdict == Verdict.ABSTAIN
        assert res.violations[0].code == "EMPTY_ANSWER"


def test_abstention_smuggling_fake_citation_or_extra_number_blocked() -> None:
    with _seeded_store() as store:
        r_fake = evaluate_case(
            store,
            "Anything?",
            "INSUFFICIENT_EVIDENCE [POL-FAKE#sec-9]",
        )
        r_num = evaluate_case(
            store,
            "What is the fee?",
            "INSUFFICIENT_EVIDENCE: However the fee is 99%.",
        )
        assert r_fake.verdict == Verdict.HALLUCINATION_BLOCKED
        assert r_num.verdict == Verdict.HALLUCINATION_BLOCKED


def test_blocked_missing_citation() -> None:
    with _seeded_store() as store:
        res = evaluate_case(
            store,
            "How fast must breaches be reported?",
            "Processors must notify within 72 hours under GDPR.",
        )
        assert res.verdict == Verdict.HALLUCINATION_BLOCKED
        assert any(v.code == "MISSING_CITATION" for v in res.violations)


def test_blocked_unknown_citation() -> None:
    with _seeded_store() as store:
        res = evaluate_case(
            store,
            "How fast must breaches be reported?",
            "Processors must notify within 72 hours [POL-GDPR-2026#art-99].",
        )
        assert res.verdict == Verdict.HALLUCINATION_BLOCKED
        assert res.unknown_refs == ("[POL-GDPR-2026#art-99]",)


@pytest.mark.parametrize("bad_cit", ["[POL-GDPR-2026]", "[#art-33]", "[POL-GDPR-2026#]", "[POL#аrt-33]"])
def test_blocked_malformed_citation(bad_cit: str) -> None:
    with _seeded_store() as store:
        res = evaluate_case(
            store,
            "Breach SLA?",
            f"Notify within 72 hours {bad_cit}.",
        )
        assert res.verdict == Verdict.HALLUCINATION_BLOCKED
        assert any(v.code == "MALFORMED_CITATION" for v in res.violations)


def test_blocked_ungrounded_second_sentence_partial_faithfulness() -> None:
    with _seeded_store() as store:
        answer = (
            "Notify the controller within 72 hours [POL-GDPR-2026#art-33]. "
            "Additionally, backups run every 15 minutes in AWS."
        )
        res = evaluate_case(store, "Describe breach SLA.", answer)
        assert res.verdict == Verdict.HALLUCINATION_BLOCKED
        assert any(v.code == "UNGROUNDED_SENTENCE" for v in res.violations)
        assert res.faithfulness_score == 0.5


def test_blocked_unsupported_number_and_currency_mismatch() -> None:
    with _seeded_store() as store:
        r_num = evaluate_case(
            store,
            "What is the commission?",
            "ShopProfitLabs reserves 19% for marketplace commission [OPS-PROFIT-2026#sec-2.1].",
        )
        r_cur = evaluate_case(
            store,
            "What is the invoice amount?",
            "Invoices of 1,250.50 USD settle via SEPA [OPS-PROFIT-2026#sec-2.1].",
        )
        r_pct = evaluate_case(
            store,
            "What is the breach SLA?",
            "Notify within 72% of confirming a breach [POL-GDPR-2026#art-33].",
        )
        assert r_num.verdict == Verdict.HALLUCINATION_BLOCKED
        assert "19%" in r_num.unsupported_numbers
        assert r_cur.verdict == Verdict.HALLUCINATION_BLOCKED
        assert r_pct.verdict == Verdict.HALLUCINATION_BLOCKED


def test_eu_and_us_number_canonical_equivalence() -> None:
    with _seeded_store() as store:
        res = evaluate_case(
            store,
            "When do EUR invoices settle?",
            "ShopProfitLabs invoices of 1,250.50 EUR settle on 2026-11-25 via SEPA [OPS-PROFIT-2026#sec-2.1].",
        )
        assert res.verdict == Verdict.PASS


def test_blocked_unsupported_date() -> None:
    with _seeded_store() as store:
        res = evaluate_case(
            store,
            "When do invoices settle?",
            "Invoices of 1.250,50 EUR settle on 2027-01-01 via SEPA [OPS-PROFIT-2026#sec-2.1].",
        )
        assert res.verdict == Verdict.HALLUCINATION_BLOCKED
        assert "2027-01-01" in res.unsupported_numbers


def test_blocked_unsupported_normative_and_asset_tags() -> None:
    with _seeded_store() as store:
        r_norm = evaluate_case(
            store,
            "What compliance framework applies?",
            "Processors under HIPAA must notify within 72 hours [POL-GDPR-2026#art-33].",
        )
        r_asset = evaluate_case(
            store,
            "What fault occurred?",
            "Equipment CNC-999 triggers fault E-404 under ISO 13849 [MAN-CNC402#sec-4.2].",
        )
        assert r_norm.verdict == Verdict.HALLUCINATION_BLOCKED
        assert "HIPAA" in r_norm.unsupported_norm_tags
        assert r_asset.verdict == Verdict.HALLUCINATION_BLOCKED
        assert "CNC999" in r_asset.unsupported_norm_tags


def test_blocked_unsupported_entity_including_sentence_start() -> None:
    with _seeded_store() as store:
        r_mid = evaluate_case(
            store,
            "What database is used?",
            "Processors using Oracle Cloud must notify within 72 hours [POL-GDPR-2026#art-33].",
        )
        r_start = evaluate_case(
            store,
            "Who manages payouts?",
            "Stripe reserves 12% for marketplace commission [OPS-PROFIT-2026#sec-2.1].",
        )
        assert r_mid.verdict == Verdict.HALLUCINATION_BLOCKED
        assert "Oracle Cloud" in r_mid.unsupported_entities
        assert r_start.verdict == Verdict.HALLUCINATION_BLOCKED
        assert "Stripe" in r_start.unsupported_entities


def test_blocked_polarity_contradiction() -> None:
    with _seeded_store() as store:
        res = evaluate_case(
            store,
            "Are unencrypted exports allowed?",
            "Unencrypted exports are allowed under GDPR Article 33 [POL-GDPR-2026#art-33].",
        )
        assert res.verdict == Verdict.HALLUCINATION_BLOCKED
        assert any(v.code == "POLARITY_CONTRADICTION" for v in res.violations)


def test_blocked_low_lexical_support() -> None:
    with _seeded_store() as store:
        res = evaluate_case(
            store,
            "What does GDPR say?",
            "Refrigerated warehouse pallets undergo monthly inventory inspection [POL-GDPR-2026#art-33].",
        )
        assert res.verdict == Verdict.HALLUCINATION_BLOCKED
        assert any(v.code == "LOW_LEXICAL_SUPPORT" for v in res.violations)


def test_unicode_fullwidth_and_zero_width_normalization_bva() -> None:
    with _seeded_store() as store:
        # Fullwidth ７２ and zero-width space inside Supabase still normalize cleanly to PASS
        res = evaluate_case(
            store,
            "SLA?",
            "Under GDPR, Supa\u200bbase processors notify within ７２ hours [POL-GDPR-2026#art-33].",
        )
        assert res.verdict == Verdict.PASS


def test_mixed_script_homoglyph_spoofing_blocked() -> None:
    with _seeded_store() as store:
        # Cyrillic 'а' inside Supаbase
        res = evaluate_case(
            store,
            "SLA?",
            "Under GDPR, Sup\u0430base processors notify within 72 hours [POL-GDPR-2026#art-33].",
        )
        assert res.verdict == Verdict.HALLUCINATION_BLOCKED
        assert any(v.code == "HOMOGLYPH_SPOOFING" for v in res.violations)


def test_bva_extreme_64bit_number_supported_and_unsupported() -> None:
    with EvalCorpusStore(":memory:") as store:
        store.upsert_chunk("BVA-1", "s1", "Maximum signed 64-bit id is 9223372036854775807.")
        ok = evaluate_case(
            store,
            "Max id?",
            "Maximum signed id is 9223372036854775807 [BVA-1#s1].",
        )
        bad = evaluate_case(
            store,
            "Max id?",
            "Maximum signed id is 9223372036854775808 [BVA-1#s1].",
        )
        assert ok.verdict == Verdict.PASS
        assert bad.verdict == Verdict.HALLUCINATION_BLOCKED


@pytest.mark.parametrize(
    "lang,citation,mutation,expected",
    [
        ("en", "[POL-GDPR-2026#art-33]", "none", Verdict.PASS),
        ("en", "[POL-GDPR-2026#art-33]", "bad_number", Verdict.HALLUCINATION_BLOCKED),
        ("en", "[POL-GDPR-2026#art-33]", "bad_entity", Verdict.HALLUCINATION_BLOCKED),
        ("en", "[POL-GDPR-2026#art-99]", "none", Verdict.HALLUCINATION_BLOCKED),
        ("en", "", "none", Verdict.HALLUCINATION_BLOCKED),
        ("es", "[SLA-ES-2026#sec-1.1]", "none", Verdict.PASS),
        ("es", "[SLA-ES-2026#sec-1.1]", "bad_number", Verdict.HALLUCINATION_BLOCKED),
        ("es", "[SLA-ES-2026#sec-1.1]", "bad_norm", Verdict.HALLUCINATION_BLOCKED),
        ("es", "[SLA-ES-2026#sec-99]", "none", Verdict.HALLUCINATION_BLOCKED),
    ],
)
def test_pairwise_lang_citation_mutation_matrix(
    lang: str,
    citation: str,
    mutation: str,
    expected: Verdict,
) -> None:
    with _seeded_store() as store:
        if lang == "en":
            base = "Processors using Supabase must notify within 72 hours under GDPR"
            if mutation == "bad_number":
                base = "Processors using Supabase must notify within 48 hours under GDPR"
            elif mutation == "bad_entity":
                base = "Processors using Firebase must notify within 72 hours under GDPR"
        else:
            base = "Las incidencias críticas P1 en Madrid requieren respuesta en 15 minutos con RGPD"
            if mutation == "bad_number":
                base = "Las incidencias críticas P1 en Madrid requieren respuesta en 30 minutos con RGPD"
            elif mutation == "bad_norm":
                base = "Las incidencias críticas P1 en Madrid requieren respuesta en 15 minutos con HIPAA"

        answer = f"{base} {citation}.".strip()
        res = evaluate_case(store, "Policy check", answer)
        assert res.verdict == expected


def test_extractors_unit_sanity() -> None:
    cits, bad = extract_citations("See [DOC-1#sec-2] and [DOC-BAD].")
    assert cits == [("DOC-1", "sec-2")]
    assert bad == ["[DOC-BAD]"]
    assert ("1250.5", "eur", "1.250,50 EUR") in extract_numbers("Total 1.250,50 EUR on 2026-11-25.")
    assert "ISO27001" in extract_normative_tags("Compliant with ISO 27001 and CNC-402.")
    assert "Supabase" in extract_entities("Runs on Supabase and PostgreSQL.")


def test_null_byte_in_question_or_answer_rejected() -> None:
    with _seeded_store() as store:
        with pytest.raises(ValueError):
            evaluate_case(store, "q\x00", "a")
        with pytest.raises(ValueError):
            evaluate_case(store, "q", "a\x00")


def test_round1_adversarial_verifier_regressions() -> None:
    with _seeded_store() as store:
        store.upsert_chunk(
            "ARCH-1",
            "s1",
            "Microservices handle 1.25 EUR fees and 12% margin under GDPR.",
        )

        # 1. Abstention smuggling entity + normative tag
        r_abs = evaluate_case(
            store,
            "What is the breach SLA?",
            "INSUFFICIENT_EVIDENCE: However, Oracle Cloud requires HIPAA compliance.",
        )
        assert r_abs.verdict == Verdict.HALLUCINATION_BLOCKED
        assert r_abs.faithfulness_score == 0.0
        assert "Oracle Cloud" in r_abs.unsupported_entities
        assert "HIPAA" in r_abs.unsupported_norm_tags

        # 2. Negative sign mismatch (-12% != 12%)
        r_neg = evaluate_case(
            store,
            "Margin?",
            "ShopProfitLabs reserves -12% for marketplace commission [OPS-PROFIT-2026#sec-2.1].",
        )
        assert r_neg.verdict == Verdict.HALLUCINATION_BLOCKED
        assert any(v.code == "UNSUPPORTED_NUMBER" for v in r_neg.violations)

        # 3. EU thousands without decimals (1.000.000 and 1.250 != 1.25)
        r_eu_m = evaluate_case(
            store,
            "Limit?",
            "Microservices handle 1.000.000 EUR transfers under GDPR [ARCH-1#s1].",
        )
        r_eu_k = evaluate_case(
            store,
            "Fee?",
            "Microservices handle 1.250 EUR fees under GDPR [ARCH-1#s1].",
        )
        assert r_eu_m.verdict == Verdict.HALLUCINATION_BLOCKED
        assert r_eu_k.verdict == Verdict.HALLUCINATION_BLOCKED
        assert ("1000000", "eur", "1.000.000 EUR") in extract_numbers("1.000.000 EUR")
        assert ("1250", "eur", "1.250 EUR") in extract_numbers("1.250 EUR")

        # 4. All-Cyrillic homoglyph token blocked unless in cited chunk
        r_cyr = evaluate_case(
            store,
            "SLA?",
            "Processors notify within 72 hours under GDPR [POL-GDPR-2026#art-33]. \u0421\u0406\u0410",
        )
        assert r_cyr.verdict == Verdict.HALLUCINATION_BLOCKED
        assert any(v.code == "HOMOGLYPH_SPOOFING" for v in r_cyr.violations)

        # 5. No 4-char sentence-start stem collision (Microsoft != Microservices)
        r_stem = evaluate_case(
            store,
            "Margin?",
            "Microsoft handles 1.25 EUR fees under GDPR [ARCH-1#s1].",
        )
        assert r_stem.verdict == Verdict.HALLUCINATION_BLOCKED
        assert "Microsoft" in r_stem.unsupported_entities

        # 6. Lowercase second sentence cannot bypass grounding
        r_lower = evaluate_case(
            store,
            "SLA?",
            "Processors must notify within 72 hours under GDPR [POL-GDPR-2026#art-33]. fabricated ungrounded statement here.",
        )
        assert r_lower.verdict == Verdict.HALLUCINATION_BLOCKED
        assert any(v.code == "UNGROUNDED_SENTENCE" for v in r_lower.violations)

        # 7. Multi-word entity deduplication ("Oracle Cloud" only, not "Oracle", "Cloud")
        r_dedup = evaluate_case(
            store,
            "DB?",
            "Processors using Oracle Cloud must notify within 72 hours [POL-GDPR-2026#art-33].",
        )
        assert r_dedup.unsupported_entities == ("Oracle Cloud",)

        # 8. Unicode MINUS SIGN (U+2212) normalized to ASCII '-' for signed numeric claims
        assert ("-12", "percent", "-12%") in extract_numbers("\u221212%")
        r_uminus = evaluate_case(
            store,
            "Commission?",
            "ShopProfitLabs reserves \u221212% for marketplace commission [OPS-PROFIT-2026#sec-2.1].",
        )
        assert r_uminus.verdict == Verdict.HALLUCINATION_BLOCKED
        assert "-12%" in r_uminus.unsupported_numbers


def test_leading_zero_eu_decimal_and_thousands_disambiguation() -> None:
    assert extract_numbers("0,125") == [("0.125", "plain", "0,125")]
    assert extract_numbers("-0,005") == [("-0.005", "plain", "-0,005")]
    assert extract_numbers("\u22120,005") == [("-0.005", "plain", "-0,005")]
    assert extract_numbers("0,125 EUR") == [("0.125", "eur", "0,125 EUR")]
    assert extract_numbers("1,2345") == [("1.2345", "plain", "1,2345")]
    assert extract_numbers("0,000") == [("0", "plain", "0,000")]
    assert extract_numbers("-0,000") == [("0", "plain", "-0,000")]
    assert extract_numbers("00,125") == [("0.125", "plain", "00,125")]
    assert extract_numbers("1.250,50") == [("1250.5", "plain", "1.250,50")]
    assert extract_numbers("12,500") == [("12500", "plain", "12,500")]
    assert extract_numbers("1,250.50") == [("1250.5", "plain", "1,250.50")]
    assert extract_numbers("0.125") == [("0.125", "plain", "0.125")]
    assert extract_numbers("1.250") == [("1250", "plain", "1.250")]
    assert extract_numbers("\u221212%") == [("-12", "percent", "-12%")]
    assert extract_numbers("1.000.000") == [("1000000", "plain", "1.000.000")]
    assert extract_numbers("100,000") == [("100000", "plain", "100,000")]

    with _seeded_store() as store:
        store.upsert_chunk(
            "FX-1",
            "s1",
            "Transfer fee is 0.125 EUR and tolerance is -0.005.",
        )
        store.upsert_chunk(
            "FX-2",
            "s1",
            "Transfer fee is 125 EUR.",
        )
        r_eu_ok = evaluate_case(
            store,
            "Fee?",
            "Transfer fee is 0,125 EUR with tolerance \u22120,005 [FX-1#s1].",
        )
        r_eu_vs_125 = evaluate_case(
            store,
            "Fee?",
            "Transfer fee is 0,125 EUR [FX-2#s1].",
        )
        r_neg_zero = evaluate_case(
            store,
            "Tolerance?",
            "Transfer fee tolerance is -0,005 [FX-1#s1].",
        )
        assert r_eu_ok.verdict == Verdict.PASS
        assert r_eu_vs_125.verdict == Verdict.HALLUCINATION_BLOCKED
        assert "0,125 EUR" in r_eu_vs_125.unsupported_numbers
        assert r_neg_zero.verdict == Verdict.PASS


def test_ambiguous_thousands_vs_decimal_resolved_by_locale_context() -> None:
    # No locale evidence: legacy thousands reading stays (backward compatible).
    assert extract_numbers("1,125 USD") == [("1125", "usd", "1,125 USD")]
    assert extract_numbers("1.125 USD") == [("1125", "usd", "1.125 USD")]
    # Unambiguous tokens in the same text pin the decimal separator.
    assert ("1.125", "usd", "1,125 USD") in extract_numbers("Fee 1,125 USD, minimum 0,50 USD.")
    assert ("1.125", "usd", "1.125 USD") in extract_numbers("Fee 1.125 USD, minimum 0.50 USD.")
    assert ("1125", "eur", "1.125 EUR") in extract_numbers("Fee 1.125 EUR, deposit 2.500,75 EUR.")
    assert ("1125", "usd", "1,125 USD") in extract_numbers("Fee 1,125 USD, deposit 2,500.75 USD.")
    # Bare section numbers like 2.1 are not locale evidence.
    assert ("1250", "eur", "1.250 EUR") in extract_numbers("Section 2.1: total 1.250 EUR.")
    # Conflicting evidence falls back to the legacy reading.
    assert ("1125", "plain", "1,125") in extract_numbers("0,5 and 0.5 then 1,125")

    with _seeded_store() as store:
        store.upsert_chunk("FX-US", "s1", "Transfer fee is 1.125 USD.")
        store.upsert_chunk("FX-US2", "s1", "Transfer fee is 1.125 USD and minimum is 0.50 USD.")
        store.upsert_chunk("FX-INT", "s1", "Transfer fee is 1125 USD.")
        # Cross-locale literals with no context: unverifiable -> blocked (fail closed).
        r_cross = evaluate_case(store, "Fee?", "Transfer fee is 1,125 USD [FX-US#s1].")
        # Same literal still passes.
        r_same = evaluate_case(store, "Fee?", "Transfer fee is 1.125 USD [FX-US#s1].")
        # Source pins dot-decimal (1.125), answer claims 1125: 1000x hallucination blocked.
        r_1000x = evaluate_case(store, "Fee?", "Transfer fee is 1125 USD [FX-US2#s1].")
        # Answer pins comma-decimal via its own context, matching the source value 1.125.
        r_eu_ok = evaluate_case(
            store, "Fee?", "Transfer fee is 1,125 USD and minimum is 0,50 USD [FX-US2#s1]."
        )
        # US thousands formatting against a plain integer source keeps passing.
        r_us_int = evaluate_case(store, "Fee?", "Transfer fee is 1,125 USD [FX-INT#s1].")
        assert r_cross.verdict == Verdict.HALLUCINATION_BLOCKED
        assert "1,125 USD" in r_cross.unsupported_numbers
        assert r_same.verdict == Verdict.PASS
        assert r_1000x.verdict == Verdict.HALLUCINATION_BLOCKED
        assert r_eu_ok.verdict == Verdict.PASS
        assert r_us_int.verdict == Verdict.PASS
