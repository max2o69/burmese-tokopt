"""Provider-aware compression policy router with strict non-expansion guarantee.

Selects:
    r* = argmin_{r in R_eligible} T_m(r)

Always includes the untouched original text in ``R_eligible``, guaranteeing that the
selected representation never consumes more tokens than the original under target model ``m``.
"""

from __future__ import annotations

from dataclasses import dataclass

from burmese_tokopt.alias import compress_aliases
from burmese_tokopt.normalize import LosslessMode, NormalizeConfig, normalize_text
from burmese_tokopt.romanize import romanize_burmese
from burmese_tokopt.selective import selective_translate
from burmese_tokopt.spans import SpanProtectConfig
from burmese_tokopt.tokenizers import TokenizerBackend, get_tokenizer
from burmese_tokopt.translators import TranslatorBackend


@dataclass(frozen=True, slots=True)
class CandidateReport:
    """Measured token metrics for one candidate representation."""

    strategy: str
    mode: LosslessMode
    eligible: bool
    text: str
    tokens: int
    tokens_saved: int
    savings_pct: float
    ratio_vs_english: float | None
    notes: str


@dataclass(frozen=True, slots=True)
class RouterResult:
    """Comparison of all evaluated candidates plus the provider-optimal eligible winner."""

    tokenizer: str
    requested_mode: LosslessMode
    original_tokens: int
    english_tokens: int | None
    winner: CandidateReport
    candidates: tuple[CandidateReport, ...]


def route_compression(
    text: str,
    *,
    mode: LosslessMode = LosslessMode.CANONICAL,
    tokenizer: str | TokenizerBackend = "o200k_base",
    translator: TranslatorBackend | None = None,
    protect_config: SpanProtectConfig | None = None,
    allow_full_mt: bool = False,
    include_exploratory_burglish: bool = True,
    keep_digits: bool = False,
    parallel_english: str | None = None,
) -> RouterResult:
    """Evaluate candidate compression strategies and pick the lowest-token eligible option."""
    backend = get_tokenizer(tokenizer) if isinstance(tokenizer, str) else tokenizer
    orig_tokens = backend.count_tokens(text)
    en_tokens = backend.count_tokens(parallel_english) if parallel_english else None

    def _make_report(
        strategy: str,
        cand_mode: LosslessMode,
        eligible: bool,
        cand_text: str,
        notes: str,
    ) -> CandidateReport:
        toks = backend.count_tokens(cand_text)
        saved = orig_tokens - toks
        pct = (100.0 * saved / orig_tokens) if orig_tokens > 0 else 0.0
        ratio = (toks / en_tokens) if (en_tokens and en_tokens > 0) else None
        return CandidateReport(
            strategy=strategy,
            mode=cand_mode,
            eligible=eligible,
            text=cand_text,
            tokens=toks,
            tokens_saved=saved,
            savings_pct=pct,
            ratio_vs_english=ratio,
            notes=notes,
        )

    candidates: list[CandidateReport] = []

    # 1. Original baseline (ALWAYS eligible -> guarantees T_m(r*) <= T_m(original))
    candidates.append(
        _make_report("original", LosslessMode.EXACT, True, text, "unchanged fallback")
    )

    # 2. Exact-mode repeated-span aliasing (eligible in exact, canonical, semantic)
    exact_alias = compress_aliases(text, tokenizer=backend)
    candidates.append(
        _make_report(
            "exact_alias",
            LosslessMode.EXACT,
            True,
            exact_alias.text,
            f"{len(exact_alias.entries)} aliases (byte-exact)"
            if exact_alias.applied
            else "no net gain",
        )
    )

    # 3. Canonical hygiene + aliasing (eligible in canonical & semantic)
    canon_eligible = mode in (LosslessMode.CANONICAL, LosslessMode.SEMANTIC)
    norm_res = normalize_text(
        text,
        NormalizeConfig(mode=LosslessMode.CANONICAL, normalize_digits=not keep_digits),
    )
    candidates.append(
        _make_report(
            "canonical_hygiene",
            LosslessMode.CANONICAL,
            canon_eligible,
            norm_res.text,
            ", ".join(norm_res.actions) if norm_res.actions else "already canonical",
        )
    )

    canon_alias = compress_aliases(norm_res.text, tokenizer=backend)
    candidates.append(
        _make_report(
            "canonical_alias",
            LosslessMode.CANONICAL,
            canon_eligible,
            canon_alias.text,
            f"{len(canon_alias.entries)} aliases" if canon_alias.applied else "no net gain",
        )
    )

    # 4. Exploratory Burglish ASCII Romanization (never auto-selected unless semantic + opted in;
    #    shown for transparent comparison so users see exact token vs. lossiness trade-off)
    if include_exploratory_burglish:
        burglish = romanize_burmese(norm_res.text)
        candidates.append(
            _make_report(
                "burglish_ascii",
                LosslessMode.SEMANTIC,
                False,  # exploratory baseline only; drops tones & homophones
                burglish,
                "exploratory lossy baseline (drops tones)",
            )
        )

    # 5. Semantic translation candidates (when a translator backend is supplied)
    if translator is not None:
        sem_eligible = mode == LosslessMode.SEMANTIC
        sel_res = selective_translate(
            norm_res.text,
            translator,
            protect_config=protect_config or SpanProtectConfig(),
            tokenizer=backend,
        )
        sel_note = (
            f"{len(sel_res.protected_spans)} protected spans; "
            f"{sel_res.translated_sentences}/{sel_res.total_sentences} sent MT"
            + (f" ({sel_res.fallback_sentences} fallback)" if sel_res.fallback_sentences else "")
        )
        candidates.append(
            _make_report(
                "selective_hybrid",
                LosslessMode.SEMANTIC,
                sem_eligible,
                sel_res.text,
                sel_note,
            )
        )

        # Layer exact-reversible repeated-span aliasing on top of protected Burmese entities
        sel_alias = compress_aliases(sel_res.text, tokenizer=backend)
        candidates.append(
            _make_report(
                "selective_alias",
                LosslessMode.SEMANTIC,
                sem_eligible,
                sel_alias.text,
                f"selective + {len(sel_alias.entries)} entity aliases"
                if sel_alias.applied
                else "no extra alias gain",
            )
        )

        # Full MT pivot baseline (protects nothing; eligible only if allow_full_mt=True)
        full_cfg = SpanProtectConfig(
            protect_quotes=False,
            protect_urls_ids=False,
            protect_dates_numbers=False,
            protect_entities=False,
        )
        full_res = selective_translate(
            norm_res.text,
            translator,
            protect_config=full_cfg,
            tokenizer=backend,
        )
        candidates.append(
            _make_report(
                "full_mt_pivot",
                LosslessMode.SEMANTIC,
                sem_eligible and allow_full_mt,
                full_res.text,
                f"full {translator.license_id} MT pivot (no span protection)",
            )
        )

    # Pick argmin_{r in R_eligible} T_m(r), preserving order on ties (favors safer/exact modes!)
    eligible_candidates = [c for c in candidates if c.eligible]
    winner = min(eligible_candidates, key=lambda c: c.tokens)

    return RouterResult(
        tokenizer=backend.name,
        requested_mode=mode,
        original_tokens=orig_tokens,
        english_tokens=en_tokens,
        winner=winner,
        candidates=tuple(candidates),
    )
