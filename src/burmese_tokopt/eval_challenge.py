"""Evaluator for the Burmese Minimal-Pair Compression Challenge Set."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from burmese_tokopt.normalize import LosslessMode
from burmese_tokopt.router import route_compression
from burmese_tokopt.tokenizers import TokenizerBackend, get_tokenizer
from burmese_tokopt.translators import TranslatorBackend

_MAP_HEADER_RE = re.compile(r"^\[Map: ([^\]]+)\]\n", re.MULTILINE)
_NEG_EN_CUE_RE = re.compile(
    r"\b(?:not|no|never|neither|nor|none|cannot|can't|won't|don't|doesn't|didn't|"
    r"isn't|aren't|wasn't|weren't|failed|fail|failing|unsuccessful|unable|without|refused)\b",
    re.IGNORECASE,
)
_BEFORE_EN_CUE_RE = re.compile(r"\b(?:before|prior to|prior)\b", re.IGNORECASE)
_AFTER_EN_CUE_RE = re.compile(r"\b(?:after|following)\b", re.IGNORECASE)
_HAS_BURMESE_RE = re.compile(r"[\u1000-\u103F\u104C-\u104F]")


@dataclass(frozen=True, slots=True)
class ChallengeItem:
    """Single item in the Burmese minimal-pair compression challenge set."""

    id: str
    pair_id: str
    category: str
    register: str
    text: str
    question: str
    expected_answer: str
    must_preserve: tuple[str, ...]
    polarity: str


@dataclass(frozen=True, slots=True)
class StrategyAudit:
    """Aggregate audit metrics for one compression strategy across the challenge set."""

    strategy: str
    total_original_tokens: int
    total_compressed_tokens: int
    savings_pct: float
    non_expansion_violations: int
    preserved_hits: int
    preserved_total: int
    entity_survival_pct: float
    polarity_passed: int
    polarity_total: int
    cousin_script_intact: int
    cousin_script_total: int


@dataclass(frozen=True, slots=True)
class ItemFailure:
    """Recorded entity-drop or polarity failure for transparent error analysis."""

    item_id: str
    category: str
    strategy: str
    reason: str
    original: str
    output: str


@dataclass(frozen=True, slots=True)
class ChallengeReport:
    """Full reproducible audit report for a tokenizer + optional translator run."""

    tokenizer: str
    translator: str
    item_count: int
    strategies: tuple[StrategyAudit, ...]
    category_savings: dict[str, dict[str, float]]
    failures: tuple[ItemFailure, ...]


def default_challenge_path() -> Path:
    """Locate the repository's bundled ``data/burmese_minimal_pairs.jsonl``."""
    return Path(__file__).resolve().parents[2] / "data" / "burmese_minimal_pairs.jsonl"


def load_challenge_set(path: Path | None = None) -> list[ChallengeItem]:
    """Load Burmese minimal-pair challenge items from a JSONL file."""
    target = path or default_challenge_path()
    items: list[ChallengeItem] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        items.append(
            ChallengeItem(
                id=str(raw["id"]),
                pair_id=str(raw["pair_id"]),
                category=str(raw["category"]),
                register=str(raw["register"]),
                text=str(raw["text"]),
                question=str(raw["question"]),
                expected_answer=str(raw["expected_answer"]),
                must_preserve=tuple(raw.get("must_preserve", ())),
                polarity=str(raw.get("polarity", "neutral")),
            )
        )
    return items


def expand_alias_header(text: str) -> str:
    """If ``text`` begins with a ``[Map: ...]`` glossary header, expand aliases back for audit."""
    m = _MAP_HEADER_RE.match(text)
    if not m:
        return text
    header_body = m.group(1)
    body = text[m.end() :]
    pairs: list[tuple[str, str]] = []
    for part in header_body.split("; "):
        if "=" in part:
            alias, orig = part.split("=", 1)
            pairs.append((alias, orig))
    out = body
    for alias, orig in reversed(pairs):
        out = out.replace(alias, orig)
    return out


def _check_polarity_preserved(polarity: str, output_text: str) -> bool:
    """Heuristic check that negation / before-after polarity cues survive English translation."""
    if polarity in ("neutral", "affirmative"):
        return True
    # If sentence remained primarily Burmese (e.g., exact/canonical/fallback), keep Burmese check
    if _HAS_BURMESE_RE.search(output_text) and len(re.findall(r"[A-Za-z]+", output_text)) < 4:
        return True
    if polarity == "negative":
        return bool(_NEG_EN_CUE_RE.search(output_text))
    if polarity == "before":
        return bool(_BEFORE_EN_CUE_RE.search(output_text))
    if polarity == "after":
        return bool(_AFTER_EN_CUE_RE.search(output_text))
    return True


def evaluate_challenge_set(
    items: list[ChallengeItem],
    *,
    tokenizer: str | TokenizerBackend = "o200k_base",
    translator: TranslatorBackend | None = None,
) -> ChallengeReport:
    """Run all strategies across the challenge set and measure savings + linguistic survival."""
    backend = get_tokenizer(tokenizer) if isinstance(tokenizer, str) else tokenizer
    mode = LosslessMode.SEMANTIC if translator is not None else LosslessMode.CANONICAL

    orig_tok_by_strat: dict[str, int] = defaultdict(int)
    comp_tok_by_strat: dict[str, int] = defaultdict(int)
    non_exp_viol: dict[str, int] = defaultdict(int)
    pres_hits: dict[str, int] = defaultdict(int)
    pres_tot: dict[str, int] = defaultdict(int)
    pol_pass: dict[str, int] = defaultdict(int)
    pol_tot: dict[str, int] = defaultdict(int)
    cousin_ok: dict[str, int] = defaultdict(int)
    cousin_tot: dict[str, int] = defaultdict(int)
    cat_orig: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    cat_comp: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    strat_order: list[str] = []
    failures: list[ItemFailure] = []

    for item in items:
        res = route_compression(
            item.text,
            mode=mode,
            tokenizer=backend,
            translator=translator,
            allow_full_mt=False,
            include_exploratory_burglish=True,
        )
        for cand in res.candidates:
            name = cand.strategy
            if name not in strat_order:
                strat_order.append(name)

            orig_tok_by_strat[name] += res.original_tokens
            comp_tok_by_strat[name] += cand.tokens
            cat_orig[item.category][name] += res.original_tokens
            cat_comp[item.category][name] += cand.tokens

            if cand.eligible and cand.tokens > res.original_tokens:
                non_exp_viol[name] += 1

            decoded = expand_alias_header(cand.text)

            # 1. Protected entity / exact substring survival
            for must in item.must_preserve:
                pres_tot[name] += 1
                if must in decoded:
                    pres_hits[name] += 1
                elif name in ("selective_hybrid", "selective_alias", "full_mt_pivot"):
                    failures.append(
                        ItemFailure(
                            item_id=item.id,
                            category=item.category,
                            strategy=name,
                            reason=f"missing '{must}'",
                            original=item.text,
                            output=cand.text,
                        )
                    )

            # 2. Negation / temporal polarity preservation check (on MT strategies)
            if item.polarity in ("negative", "before", "after") and name in (
                "selective_hybrid",
                "selective_alias",
                "full_mt_pivot",
            ):
                pol_tot[name] += 1
                if _check_polarity_preserved(item.polarity, decoded):
                    pol_pass[name] += 1
                else:
                    failures.append(
                        ItemFailure(
                            item_id=item.id,
                            category=item.category,
                            strategy=name,
                            reason=f"polarity cue lost ({item.polarity})",
                            original=item.text,
                            output=cand.text,
                        )
                    )

            # 3. Cousin-script guard check (Shan / Mon must remain untouched)
            if item.category == "cousin_script_guard":
                cousin_tot[name] += 1
                if decoded == item.text:
                    cousin_ok[name] += 1
                elif name != "burglish_ascii":
                    failures.append(
                        ItemFailure(
                            item_id=item.id,
                            category=item.category,
                            strategy=name,
                            reason="cousin-script text modified",
                            original=item.text,
                            output=cand.text,
                        )
                    )

    audits: list[StrategyAudit] = []
    for name in strat_order:
        ot = orig_tok_by_strat[name]
        ct = comp_tok_by_strat[name]
        sav = (100.0 * (ot - ct) / ot) if ot > 0 else 0.0
        pt = pres_tot[name]
        ph = pres_hits[name]
        audits.append(
            StrategyAudit(
                strategy=name,
                total_original_tokens=ot,
                total_compressed_tokens=ct,
                savings_pct=sav,
                non_expansion_violations=non_exp_viol[name],
                preserved_hits=ph,
                preserved_total=pt,
                entity_survival_pct=(100.0 * ph / pt) if pt > 0 else 100.0,
                polarity_passed=pol_pass[name],
                polarity_total=pol_tot[name],
                cousin_script_intact=cousin_ok[name],
                cousin_script_total=cousin_tot[name],
            )
        )

    cat_savings: dict[str, dict[str, float]] = {}
    for cat, by_strat in sorted(cat_orig.items()):
        cat_savings[cat] = {}
        for name in strat_order:
            ot = by_strat[name]
            ct = cat_comp[cat][name]
            cat_savings[cat][name] = (100.0 * (ot - ct) / ot) if ot > 0 else 0.0

    return ChallengeReport(
        tokenizer=backend.name,
        translator=translator.name if translator else "none",
        item_count=len(items),
        strategies=tuple(audits),
        category_savings=cat_savings,
        failures=tuple(failures),
    )


def render_markdown_report(report: ChallengeReport) -> str:
    """Render a clean GitHub-flavored Markdown summary table for README / paper inclusion."""
    lines: list[str] = [
        f"## Burmese Minimal-Pair Challenge Audit ({report.item_count} items)",
        f"- **Tokenizer:** `{report.tokenizer}`",
        f"- **Translator:** `{report.translator}`",
        "",
        "| Strategy | Orig Tok | Comp Tok | Savings | Entity Survival | Polarity Check | Cousin-Script Guard |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for st in report.strategies:
        pol_s = f"{st.polarity_passed}/{st.polarity_total}" if st.polarity_total else "-"
        cs_s = f"{st.cousin_script_intact}/{st.cousin_script_total}" if st.cousin_script_total else "-"
        lines.append(
            f"| `{st.strategy}` | {st.total_original_tokens} | {st.total_compressed_tokens} | "
            f"{-st.savings_pct:+.1f}% | {st.preserved_hits}/{st.preserved_total} ({st.entity_survival_pct:.1f}%) | "
            f"{pol_s} | {cs_s} |"
        )
    return "\n".join(lines)
