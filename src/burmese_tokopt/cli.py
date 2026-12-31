"""Interactive CLI for burmese-tokopt (``btok`` / ``burmese-tokopt``)."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from burmese_tokopt import __version__
from burmese_tokopt.alias import compress_aliases, decode_aliases
from burmese_tokopt.eval_challenge import (
    default_challenge_path,
    evaluate_challenge_set,
    load_challenge_set,
)
from burmese_tokopt.normalize import (
    LosslessMode,
    NormalizeConfig,
    detect_zawgyi_probability,
    has_cousin_script_chars,
    normalize_text,
)
from burmese_tokopt.router import RouterResult, route_compression
from burmese_tokopt.samples import (
    MESSY_ZAWGYI_SAMPLE,
    PARALLEL_EN,
    PARALLEL_MY,
    REPEATED_ENTITY_REPORT,
)
from burmese_tokopt.spans import SpanProtectConfig, detect_protected_spans
from burmese_tokopt.structured import build_indexed_prompt, measure_output_savings
from burmese_tokopt.sylbreak import burmese_syllables, count_burmese_syllables
from burmese_tokopt.tokenizers import DEFAULT_TIKTOKEN_MODELS, get_tokenizer, inspect_text
from burmese_tokopt.translators import TranslatorBackend, get_translator

# Ensure safe UTF-8 output on Windows PowerShell terminals
if hasattr(sys.stdout, "reconfigure"):
    with contextlib.suppress(OSError, ValueError):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

app = typer.Typer(
    name="btok",
    help="Burmese token-efficiency inspector & provider-aware compressor for frontier LLMs.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _load_input_text(text: str | None, file: Path | None) -> str:
    if text is not None and file is not None:
        raise typer.BadParameter("Provide either TEXT or --file, not both.")
    if file is not None:
        return file.read_text(encoding="utf-8")
    if text is not None:
        return text
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise typer.BadParameter("Provide input TEXT, --file PATH, or pipe text via stdin.")


def _load_optional_translator(name: str | None, device: str | None) -> TranslatorBackend | None:
    if not name or name.strip().lower() == "none":
        return None
    try:
        return get_translator(name, device=device)
    except (RuntimeError, ValueError) as exc:
        console.print(f"[bold red]Translator error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc


def _render_inspect_table(
    text: str,
    tokenizers: list[str],
    parallel_english: str | None = None,
    title: str = "Cross-Tokenizer Burmese Token Audit",
) -> None:
    stats_list = inspect_text(text, tokenizers=tokenizers, parallel_english=parallel_english)

    table = Table(title=title, show_lines=False)
    table.add_column("Tokenizer", style="cyan", no_wrap=True)
    table.add_column("Tokens", justify="right", style="bold magenta")
    table.add_column("Tok / Syl", justify="right", style="yellow")
    table.add_column("Bytes / Tok", justify="right", style="green")
    if parallel_english is not None:
        table.add_column("EN Tokens", justify="right")
        table.add_column("MY / EN Tax", justify="right", style="bold red")

    for st in stats_list:
        row = [
            st.tokenizer,
            str(st.tokens),
            f"{st.tokens_per_syllable:.2f}" if st.tokens_per_syllable is not None else "-",
            f"{st.bytes_per_token:.2f}" if st.bytes_per_token is not None else "-",
        ]
        if parallel_english is not None:
            row.append(str(st.english_tokens) if st.english_tokens is not None else "-")
            row.append(
                f"{st.burmese_to_english_ratio:.2f}x"
                if st.burmese_to_english_ratio is not None
                else "-"
            )
        table.add_row(*row)

    console.print(table)


def _render_router_table(res: RouterResult, title: str | None = None) -> None:
    table = Table(
        title=title
        or f"Provider-Aware Strategy Comparison ({res.tokenizer} | mode={res.requested_mode.value})"
    )
    table.add_column("Strategy", style="cyan", no_wrap=True)
    table.add_column("Mode", style="dim", no_wrap=True)
    table.add_column("Tokens", justify="right", style="bold")
    table.add_column("Saved", justify="right", style="green")
    if res.english_tokens is not None:
        table.add_column("vs. EN", justify="right", style="yellow")
    table.add_column("Status", justify="center", no_wrap=True)
    table.add_column("Notes")

    for cand in res.candidates:
        is_winner = cand.strategy == res.winner.strategy
        status = (
            "[bold green]WINNER[/bold green]"
            if is_winner
            else ("[dim]eligible[/dim]" if cand.eligible else "[yellow]ref only[/yellow]")
        )
        saved_str = (
            "-"
            if cand.strategy == "original"
            else f"{-cand.tokens_saved:+d} ({-cand.savings_pct:+.1f}%)"
        )
        row = [
            f"[bold]{cand.strategy}[/bold]" if is_winner else cand.strategy,
            cand.mode.value,
            str(cand.tokens),
            saved_str,
        ]
        if res.english_tokens is not None:
            row.append(
                f"{cand.ratio_vs_english:.2f}x" if cand.ratio_vs_english is not None else "-"
            )
        row.extend([status, cand.notes])
        table.add_row(*row)

    console.print(table)


@app.command()
def version() -> None:
    """Print burmese-tokopt version."""
    console.print(f"burmese-tokopt {__version__}")


@app.command()
def inspect(
    text: Annotated[str | None, typer.Argument(help="Burmese text to inspect.")] = None,
    file: Annotated[Path | None, typer.Option("--file", "-f", help="UTF-8 text file.")] = None,
    english: Annotated[
        str | None, typer.Option("--english", "-e", help="Parallel English sentence for MY/EN tax.")
    ] = None,
    tokenizer: Annotated[
        list[str] | None,
        typer.Option(
            "--tokenizer",
            "-t",
            help="Tokenizer name or alias (repeatable, e.g. o200k_base, cl100k_base, qwen3).",
        ),
    ] = None,
    show_syllables: Annotated[
        bool, typer.Option("--show-syllables", help="Display segmented Burmese syllables.")
    ] = False,
) -> None:
    """Inspect Burmese token consumption, syllables, and encoding health."""
    src = _load_input_text(text, file)
    tok_list = list(tokenizer) if tokenizer else list(DEFAULT_TIKTOKEN_MODELS)

    zg_prob = detect_zawgyi_probability(src)
    cousin = has_cousin_script_chars(src)
    syl_count = count_burmese_syllables(src)
    utf8_bytes = len(src.encode("utf-8"))

    console.print(
        Panel(
            f"[bold]Chars:[/bold] {len(src)}  |  "
            f"[bold]UTF-8 Bytes:[/bold] {utf8_bytes}  |  "
            f"[bold]Burmese Syllables:[/bold] {syl_count}\n"
            f"[bold]Zawgyi Prob:[/bold] {zg_prob:.4f}  |  "
            f"[bold]Cousin-Script Guard:[/bold] {'TRIGGERED (Shan/Mon/Ext)' if cousin else 'clear'}",
            title="Burmese Text Profile",
            border_style="blue",
        )
    )

    _render_inspect_table(src, tokenizers=tok_list, parallel_english=english)

    if show_syllables:
        syls = burmese_syllables(src)
        console.print(Panel(" | ".join(syls), title=f"Syllables ({len(syls)})", border_style="dim"))


@app.command()
def spans(
    text: Annotated[str | None, typer.Argument(help="Burmese text to analyze.")] = None,
    file: Annotated[Path | None, typer.Option("--file", "-f", help="UTF-8 text file.")] = None,
    protect: Annotated[
        list[str] | None,
        typer.Option("--protect", "-p", help="Extra literal term(s) to protect (repeatable)."),
    ] = None,
) -> None:
    """List protected Burmese spans (names, places, dates, quotes, IDs) kept intact during MT."""
    src = _load_input_text(text, file)
    cfg = SpanProtectConfig(custom_terms=tuple(protect or ()))
    found = detect_protected_spans(src, cfg)

    table = Table(title=f"Protected Burmese Spans ({len(found)} detected)")
    table.add_column("#", justify="right", style="dim")
    table.add_column("Category", style="yellow")
    table.add_column("Span Text", style="bold cyan")
    table.add_column("Offsets", justify="right", style="dim")

    for idx, sp in enumerate(found, start=1):
        table.add_row(str(idx), sp.category, sp.text, f"{sp.start}:{sp.end}")

    console.print(table)


@app.command()
def compare(
    text: Annotated[str | None, typer.Argument(help="Burmese text to compare strategies on.")] = None,
    file: Annotated[Path | None, typer.Option("--file", "-f", help="UTF-8 text file.")] = None,
    english: Annotated[
        str | None, typer.Option("--english", "-e", help="Parallel English reference for MY/EN ratio.")
    ] = None,
    mode: Annotated[
        LosslessMode,
        typer.Option("--mode", "-m", help="Eligibility mode: exact, canonical, or semantic."),
    ] = LosslessMode.SEMANTIC,
    target: Annotated[
        str, typer.Option("--target", "-t", help="Target tokenizer to optimize for.")
    ] = "o200k_base",
    translator: Annotated[
        str,
        typer.Option(
            "--translator",
            help="Local/Colab MT backend: none, m2m100 (MIT), or nllb (CC-BY-NC).",
        ),
    ] = "none",
    device: Annotated[
        str | None, typer.Option("--device", help="Force device for MT backend (cpu or cuda).")
    ] = None,
    protect: Annotated[
        list[str] | None,
        typer.Option("--protect", "-p", help="Extra literal term(s) to protect during selective MT."),
    ] = None,
    allow_full_mt: Annotated[
        bool, typer.Option("--allow-full-mt", help="Allow full MT pivot to win in semantic mode.")
    ] = False,
    show_outputs: Annotated[
        bool, typer.Option("--show-outputs", help="Print the text of each candidate strategy.")
    ] = False,
) -> None:
    """Compare all compression strategies side-by-side and pick the lowest-token eligible option."""
    src = _load_input_text(text, file)
    mt_backend = _load_optional_translator(translator, device)
    protect_cfg = SpanProtectConfig(custom_terms=tuple(protect or ()))

    res = route_compression(
        src,
        mode=mode,
        tokenizer=target,
        translator=mt_backend,
        protect_config=protect_cfg,
        allow_full_mt=allow_full_mt,
        include_exploratory_burglish=True,
        parallel_english=english,
    )
    _render_router_table(res)

    if show_outputs:
        for cand in res.candidates:
            if cand.strategy == "original":
                continue
            console.print(
                Panel(
                    cand.text,
                    title=f"{cand.strategy} ({cand.tokens} tok | {-cand.savings_pct:+.1f}%)",
                    border_style="green" if cand.strategy == res.winner.strategy else "dim",
                )
            )


@app.command()
def compress(
    text: Annotated[str | None, typer.Argument(help="Burmese text to compress.")] = None,
    file: Annotated[Path | None, typer.Option("--file", "-f", help="UTF-8 text file.")] = None,
    mode: Annotated[
        LosslessMode,
        typer.Option("--mode", "-m", help="Losslessness mode: exact, canonical, or semantic."),
    ] = LosslessMode.CANONICAL,
    target: Annotated[
        str, typer.Option("--target", "-t", help="Target tokenizer to optimize for.")
    ] = "o200k_base",
    translator: Annotated[
        str,
        typer.Option(
            "--translator",
            help="Translator backend for semantic mode: m2m100 (MIT) or nllb (CC-BY-NC).",
        ),
    ] = "m2m100",
    device: Annotated[
        str | None, typer.Option("--device", help="Force device for MT backend (cpu or cuda).")
    ] = None,
    protect: Annotated[
        list[str] | None,
        typer.Option("--protect", "-p", help="Extra literal term(s) to protect in semantic mode."),
    ] = None,
    allow_full_mt: Annotated[
        bool, typer.Option("--allow-full-mt", help="Allow unprotected full MT in semantic mode.")
    ] = False,
    keep_digits: Annotated[
        bool, typer.Option("--keep-digits", help="Keep Burmese numerals unchanged in canonical mode.")
    ] = False,
    no_alias: Annotated[
        bool, typer.Option("--no-alias", help="Skip repeated-span aliasing.")
    ] = False,
    show_text: Annotated[
        bool, typer.Option("--show-text", help="Print the compressed output text.")
    ] = False,
) -> None:
    """Compress Burmese text with explicit losslessness mode and non-expansion guarantee."""
    src = _load_input_text(text, file)

    if mode == LosslessMode.SEMANTIC:
        mt_backend = _load_optional_translator(translator, device)
        protect_cfg = SpanProtectConfig(custom_terms=tuple(protect or ()))
        router_res = route_compression(
            src,
            mode=LosslessMode.SEMANTIC,
            tokenizer=target,
            translator=mt_backend,
            protect_config=protect_cfg,
            allow_full_mt=allow_full_mt,
            include_exploratory_burglish=False,
            keep_digits=keep_digits,
        )
        _render_router_table(
            router_res,
            title=f"Semantic Compression ({router_res.tokenizer} | winner={router_res.winner.strategy})",
        )
        if show_text:
            console.print(
                Panel(
                    router_res.winner.text,
                    title=f"Winner Output: {router_res.winner.strategy}",
                    border_style="green",
                )
            )
        return

    backend = get_tokenizer(target)
    raw_tokens = backend.count_tokens(src)

    norm_res = normalize_text(
        src,
        NormalizeConfig(mode=mode, normalize_digits=not keep_digits),
    )
    after_norm_tokens = backend.count_tokens(norm_res.text)

    # Strict non-expansion guard even for canonical hygiene
    working_text = norm_res.text
    norm_reverted = False
    if after_norm_tokens > raw_tokens:
        working_text = src
        after_norm_tokens = raw_tokens
        norm_reverted = True

    if no_alias:
        final_text = working_text
        final_tokens = after_norm_tokens
        alias_res = None
        roundtrip_ok = True
    else:
        alias_res = compress_aliases(working_text, tokenizer=backend)
        final_text = alias_res.text
        final_tokens = alias_res.compressed_tokens
        roundtrip_ok = decode_aliases(alias_res.body, alias_res.mapping) == working_text

    saved = raw_tokens - final_tokens
    pct = (100.0 * saved / raw_tokens) if raw_tokens > 0 else 0.0

    summary = Table(title=f"Compression Summary ({backend.name} | mode={mode.value})")
    summary.add_column("Stage", style="cyan")
    summary.add_column("Tokens", justify="right", style="bold")
    summary.add_column("Delta", justify="right", style="green")
    summary.add_column("Notes")

    summary.add_row("1. Original", str(raw_tokens), "-", f"{len(src)} chars")
    norm_note = (
        "reverted (would expand)"
        if norm_reverted
        else (", ".join(norm_res.actions) if norm_res.actions else "unchanged")
    )
    summary.add_row(
        "2. Hygiene / Normalize",
        str(after_norm_tokens),
        f"{after_norm_tokens - raw_tokens:+d}",
        norm_note,
    )
    alias_note = (
        "disabled"
        if alias_res is None
        else (
            f"{len(alias_res.entries)} aliases (header={alias_res.header_tokens} tok)"
            if alias_res.applied
            else "unchanged (no net savings)"
        )
    )
    summary.add_row(
        "3. Repeated-Span Aliasing",
        str(final_tokens),
        f"{final_tokens - after_norm_tokens:+d}",
        alias_note,
    )
    summary.add_row(
        "[bold]Total[/bold]",
        f"[bold magenta]{final_tokens}[/bold magenta]",
        f"[bold green]-{saved} (-{pct:.1f}%)[/bold green]",
        f"Alias round-trip exact: {'PASS' if roundtrip_ok else 'FAIL'}",
    )
    console.print(summary)

    if alias_res and alias_res.entries:
        alias_table = Table(title="Selected Repeated-Span Aliases")
        alias_table.add_column("Alias", style="yellow")
        alias_table.add_column("Original Burmese Span", style="white")
        alias_table.add_column("Count", justify="right")
        alias_table.add_column("Orig Tok", justify="right")
        alias_table.add_column("Alias Tok", justify="right")
        for entry in alias_res.entries:
            alias_table.add_row(
                entry.alias,
                entry.original,
                str(entry.occurrences),
                str(entry.original_span_tokens),
                str(entry.alias_tokens),
            )
        console.print(alias_table)

    if show_text:
        console.print(Panel(final_text, title="Compressed Prompt", border_style="green"))


@app.command()
def demo(
    tokenizer: Annotated[
        list[str] | None,
        typer.Option(
            "--tokenizer",
            "-t",
            help="Tokenizers to include (default: o200k_base and cl100k_base).",
        ),
    ] = None,
    translator: Annotated[
        str,
        typer.Option(
            "--translator",
            help="Optional MT backend to include live selective translation: none, m2m100, nllb.",
        ),
    ] = "none",
    device: Annotated[
        str | None, typer.Option("--device", help="Force device for MT backend (cpu or cuda).")
    ] = None,
) -> None:
    """Run an instant multi-part Burmese token tax & compression demo ($0, offline)."""
    tok_list = list(tokenizer) if tokenizer else list(DEFAULT_TIKTOKEN_MODELS)
    primary = tok_list[0]
    mt_backend = _load_optional_translator(translator, device)

    console.rule("[bold cyan]1. Parallel Burmese vs. English Token Tax[/bold cyan]")
    _render_inspect_table(
        PARALLEL_MY,
        tokenizers=tok_list,
        parallel_english=PARALLEL_EN,
        title="Same Sentence: Burmese vs. English",
    )

    console.rule("[bold cyan]2. Messy Real-World Text (Zawgyi + ZWSP + Burmese Digits)[/bold cyan]")
    norm_res = normalize_text(MESSY_ZAWGYI_SAMPLE, NormalizeConfig(mode=LosslessMode.CANONICAL))
    hygiene_table = Table(title="Canonical Hygiene Impact")
    hygiene_table.add_column("Tokenizer", style="cyan")
    hygiene_table.add_column("Raw Messy", justify="right", style="red")
    hygiene_table.add_column("Canonical", justify="right", style="green")
    hygiene_table.add_column("Saved", justify="right", style="bold green")
    for tok_name in tok_list:
        b = get_tokenizer(tok_name)
        t_raw = b.count_tokens(MESSY_ZAWGYI_SAMPLE)
        t_clean = b.count_tokens(norm_res.text)
        diff = t_raw - t_clean
        hygiene_table.add_row(
            b.name,
            str(t_raw),
            str(t_clean),
            f"-{diff} (-{100.0 * diff / t_raw:.1f}%)" if t_raw else "0",
        )
    console.print(hygiene_table)
    console.print(
        f"[dim]Zawgyi prob: {norm_res.zawgyi_probability:.4f} | Actions: {', '.join(norm_res.actions)}[/dim]\n"
    )

    console.rule(
        f"[bold cyan]3. Exact-Reversible Repeated-Span Aliasing ({primary})[/bold cyan]"
    )
    report_norm = normalize_text(REPEATED_ENTITY_REPORT, NormalizeConfig(mode=LosslessMode.CANONICAL))
    exact_res = compress_aliases(REPEATED_ENTITY_REPORT, tokenizer=primary)
    canon_res = compress_aliases(report_norm.text, tokenizer=primary)
    backend = get_tokenizer(primary)
    raw_report_tok = backend.count_tokens(REPEATED_ENTITY_REPORT)

    rep_table = Table(title=f"Burmese Financial Report Savings ({backend.name})")
    rep_table.add_column("Pipeline", style="cyan")
    rep_table.add_column("Tokens", justify="right", style="bold")
    rep_table.add_column("Saved vs. Raw", justify="right", style="bold green")
    rep_table.add_column("Round-Trip Check", justify="center")

    exact_ok = decode_aliases(exact_res.body, exact_res.mapping) == REPEATED_ENTITY_REPORT
    canon_ok = decode_aliases(canon_res.body, canon_res.mapping) == report_norm.text
    canon_saved = raw_report_tok - canon_res.compressed_tokens

    rep_table.add_row("Raw Burmese Report", str(raw_report_tok), "-", "baseline")
    rep_table.add_row(
        f"Exact Mode (aliasing only, {len(exact_res.entries)} aliases)",
        str(exact_res.compressed_tokens),
        f"-{exact_res.tokens_saved} (-{exact_res.savings_pct:.1f}%)",
        "[green]BYTE-EXACT PASS[/green]" if exact_ok else "[red]FAIL[/red]",
    )
    rep_table.add_row(
        f"Canonical + Aliasing ({len(canon_res.entries)} aliases)",
        str(canon_res.compressed_tokens),
        f"-{canon_saved} (-{100.0 * canon_saved / raw_report_tok:.1f}%)",
        "[green]CANONICAL PASS[/green]" if canon_ok else "[red]FAIL[/red]",
    )
    console.print(rep_table)

    console.rule(
        f"[bold cyan]4. Strategy Ladder & Protected Spans ({primary})[/bold cyan]"
    )
    found_spans = detect_protected_spans(PARALLEL_MY)
    console.print(
        "[dim]Auto-protected spans on sample sentence: "
        + ", ".join(f"{s.text} ({s.category})" for s in found_spans)
        + "[/dim]"
    )
    router_res = route_compression(
        PARALLEL_MY,
        mode=LosslessMode.SEMANTIC if mt_backend else LosslessMode.CANONICAL,
        tokenizer=primary,
        translator=mt_backend,
        allow_full_mt=False,
        include_exploratory_burglish=True,
        parallel_english=PARALLEL_EN,
    )
    _render_router_table(
        router_res,
        title=f"Towards 1.0x English Efficiency ({primary})",
    )
    if mt_backend is None:
        console.print(
            "[dim]Tip: Pass --translator m2m100 (after `uv sync --extra translate`, or run "
            "notebooks/win2_colab_demo.ipynb on free Colab) to include live Selective Hybrid & Full MT Pivot.[/dim]"
        )


@app.command("eval-challenge")
def eval_challenge(
    dataset: Annotated[
        Path | None, typer.Option("--dataset", "-d", help="Path to minimal-pair JSONL file.")
    ] = None,
    target: Annotated[
        str, typer.Option("--target", "-t", help="Target tokenizer (e.g. o200k_base, cl100k_base).")
    ] = "o200k_base",
    translator: Annotated[
        str, typer.Option("--translator", help="Optional MT backend: none, nllb, m2m100.")
    ] = "none",
    device: Annotated[
        str | None, typer.Option("--device", help="Force device for MT backend (cpu or cuda).")
    ] = None,
    show_failures: Annotated[
        int, typer.Option("--show-failures", help="Max failure examples to display.")
    ] = 10,
) -> None:
    """Audit all strategies on the 40-item Burmese Minimal-Pair Challenge Set."""
    path = dataset or default_challenge_path()
    items = load_challenge_set(path)
    mt_backend = _load_optional_translator(translator, device)
    report = evaluate_challenge_set(items, tokenizer=target, translator=mt_backend)

    table = Table(
        title=f"Burmese Minimal-Pair Challenge Audit ({report.item_count} items | {report.tokenizer} | mt={report.translator})"
    )
    table.add_column("Strategy", style="cyan", no_wrap=True)
    table.add_column("Orig Tok", justify="right")
    table.add_column("Comp Tok", justify="right", style="bold")
    table.add_column("Savings", justify="right", style="bold green")
    table.add_column("Entity Survival", justify="right", style="yellow")
    table.add_column("Polarity", justify="center")
    table.add_column("Shan/Mon Guard", justify="center")

    for st in report.strategies:
        pol_s = f"{st.polarity_passed}/{st.polarity_total}" if st.polarity_total else "-"
        cs_s = f"{st.cousin_script_intact}/{st.cousin_script_total}" if st.cousin_script_total else "-"
        table.add_row(
            st.strategy,
            str(st.total_original_tokens),
            str(st.total_compressed_tokens),
            f"{-st.savings_pct:+.1f}%",
            f"{st.preserved_hits}/{st.preserved_total} ({st.entity_survival_pct:.1f}%)",
            pol_s,
            cs_s,
        )
    console.print(table)

    if report.failures and show_failures > 0:
        console.print(
            f"\n[bold yellow]Sample Detected Failures ({min(show_failures, len(report.failures))} of {len(report.failures)}):[/bold yellow]"
        )
        for fail in report.failures[:show_failures]:
            console.print(
                f"  - [{fail.strategy}] [cyan]{fail.item_id}[/cyan] ({fail.category}): "
                f"[red]{fail.reason}[/red]\n    out: {fail.output}"
            )


@app.command("output-demo")
def output_demo(
    target: Annotated[
        str, typer.Option("--target", "-t", help="Target tokenizer (e.g. o200k_base, cl100k_base).")
    ] = "o200k_base",
) -> None:
    """Demonstrate output-side token compression via indexed Burmese spans (offline, $0)."""
    sp = build_indexed_prompt(
        REPEATED_ENTITY_REPORT,
        fields=["issuer", "regions", "effective_date"],
    )
    compact_response = {
        "issuer": sp.text_to_id.get("မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်", "E1"),
        "regions": [
            sp.text_to_id.get("ရန်ကုန်တိုင်းဒေသကြီး", "E3"),
            sp.text_to_id.get("မန္တလေးတိုင်းဒေသကြီး", "E4"),
        ],
        "effective_date": sp.text_to_id.get("၂၀၂၆ ခုနှစ် ဒီဇင်ဘာလ ၁၅ ရက်နေ့", "E2"),
    }
    rep = measure_output_savings(compact_response, sp.id_to_text, tokenizer=target)

    table = Table(title=f"Output-Side Token Compression ({rep.tokenizer})")
    table.add_column("Output Format", style="cyan")
    table.add_column("Output Tokens", justify="right", style="bold")
    table.add_column("Saved", justify="right", style="bold green")
    table.add_row("Raw Burmese JSON Output", str(rep.burmese_output_tokens), "-")
    table.add_row(
        f"Indexed Span-ID JSON ({rep.ids_resolved} IDs resolved)",
        str(rep.compact_output_tokens),
        f"-{rep.tokens_saved} (-{rep.savings_pct:.1f}%)",
    )
    console.print(table)
    console.print(Panel(rep.compact_json, title="LLM Emits (Compact ASCII IDs)", border_style="yellow"))
    console.print(
        Panel(rep.reconstructed_json, title="Locally Reconstructed Exact Burmese", border_style="green")
    )


@app.command("train-tokenizer")
def train_tokenizer(
    corpus: Annotated[
        Path, typer.Option("--corpus", "-c", help="UTF-8 Burmese text file (one document per line).")
    ],
    out_dir: Annotated[
        Path, typer.Option("--out", "-o", help="Output directory for Hugging Face tokenizer package.")
    ],
    base_model: Annotated[
        str, typer.Option("--base", "-b", help="Base Hugging Face model ID (e.g. Qwen/Qwen3-4B-Base).")
    ] = "Qwen/Qwen3-4B-Base",
    added: Annotated[
        int, typer.Option("--added", "-n", help="Number of Burmese tokens to add (e.g. 4096, 8192).")
    ] = 4096,
    mode: Annotated[
        str,
        typer.Option("--mode", "-m", help="Surgery mode: two_stage_superbpe, syllable_only, unconstrained."),
    ] = "two_stage_superbpe",
    min_freq: Annotated[
        int, typer.Option("--min-freq", help="Minimum token/merge frequency.")
    ] = 2,
) -> None:
    """Extend a Qwen3 ByteLevel BPE tokenizer with native Burmese tokens and export HF package."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        console.print("[bold red]Requires optional HF dependencies:[/bold red] uv sync --extra hf")
        raise typer.Exit(code=2) from exc

    from burmese_tokopt.corpus_cleaner import clean_burmese_corpus
    from burmese_tokopt.tokenizer_surgery import export_hf_tokenizer, extend_qwen_tokenizer

    raw_lines = corpus.read_text(encoding="utf-8").splitlines()
    clean_docs, cstats = clean_burmese_corpus(raw_lines, min_chars=20, min_burmese_ratio=0.35)
    console.print(
        f"[cyan]Cleaned corpus:[/cyan] kept {cstats.kept_docs}/{cstats.seen_docs} docs "
        f"({cstats.total_chars:,} chars)"
    )
    if not clean_docs:
        console.print("[bold red]No valid Burmese documents remained after cleaning.[/bold red]")
        raise typer.Exit(code=2)

    base_tok_path = Path(hf_hub_download(base_model, "tokenizer.json"))
    base_cfg_path = Path(hf_hub_download(base_model, "tokenizer_config.json"))
    sres = extend_qwen_tokenizer(
        base_tok_path,
        clean_docs,
        base_tokenizer_config_path=base_cfg_path,
        mode=mode,  # type: ignore[arg-type]
        target_added_tokens=added,
        min_frequency=min_freq,
    )
    exported = export_hf_tokenizer(
        sres,
        out_dir,
        base_model_id=base_model,
        base_tokenizer_config_path=base_cfg_path,
    )
    console.print(
        Panel(
            f"[bold green]Exported Hugging Face tokenizer to:[/bold green] {exported}\n"
            f"Base: {base_model} ({sres.base_vocab_size:,} tokens)\n"
            f"Added: +{sres.actual_added_tokens:,} ({sres.mode}) -> {sres.extended_vocab_size:,} total\n"
            f"First new token ID: {sres.first_new_token_id}",
            title="Burmese Tokenizer Surgery Complete",
            border_style="green",
        )
    )


@app.command("hangul-demo")
def hangul_demo_cmd(
    text: Annotated[
        str | None,
        typer.Argument(help="Burmese text to decompose into lossless 7-slot Mymr-Jamo ('Burmese Hangul')."),
    ] = None,
) -> None:
    """Inspect Mymr-Jamo ('Burmese Hangul') 7-slot phonemic decomposition & exact round-trip."""
    import unicodedata

    from burmese_tokopt.mymr_jamo import (
        encode_syllable_to_jamo_str,
        jamo_decode,
        jamo_encode,
        parse_myanmar_syllables_in_chunk,
    )

    sample = text or "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။"
    nfc = unicodedata.normalize("NFC", sample)
    encoded = jamo_encode(nfc)
    decoded = jamo_decode(encoded)
    exact_ok = decoded == nfc

    table = Table(title="Mymr-Jamo ('Burmese Hangul') 7-Slot Decomposition")
    table.add_column("Syllable", style="bold cyan")
    table.add_column("Onset", justify="right")
    table.add_column("Asp", justify="right")
    table.add_column("Med", justify="right")
    table.add_column("Vowel", justify="right")
    table.add_column("Coda", justify="right")
    table.add_column("Tone", justify="right")
    table.add_column("Stack", justify="right")
    table.add_column("Jamo Len", justify="right", style="green")

    for sp in burmese_syllables(nfc):
        parsed = parse_myanmar_syllables_in_chunk(sp)
        if not parsed:
            table.add_row(sp, "-", "-", "-", "-", "-", "-", "-", "esc")
            continue
        for f in parsed:
            js = encode_syllable_to_jamo_str(f)
            table.add_row(
                sp,
                str(f.onset),
                str(f.aspirate),
                str(f.medial),
                str(f.vowel),
                str(f.coda),
                str(f.tone),
                str(f.stack),
                str(len(js)),
            )

    console.print(table)
    console.print(
        Panel(
            f"[bold]Input NFC chars:[/bold] {len(nfc)} ({len(nfc.encode('utf-8'))} UTF-8 bytes)\n"
            f"[bold]Mymr-Jamo symbols:[/bold] {len(encoded)}\n"
            f"[bold]Lossless round-trip:[/bold] {'[bold green]EXACT PASS[/bold green]' if exact_ok else '[bold red]MISMATCH[/bold red]'}",
            title="Burmese Hangul Bijection Check",
            border_style="green" if exact_ok else "red",
        )
    )


@app.command("train-jamo-tok")
def train_jamo_tok_cmd(
    corpus: Annotated[Path, typer.Argument(help="UTF-8 text file (one document per line).")],
    out_dir: Annotated[Path, typer.Option("--out", "-o", help="Output directory for tokenizer.")],
    vocab_size: Annotated[int, typer.Option("--vocab-size", "-v", help="Target vocab size.")] = 65536,
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            "-m",
            help="bilingual_freespace | monolingual_sov | morpheme_safe | syllable_precomposed",
        ),
    ] = "bilingual_freespace",
    min_freq: Annotated[int, typer.Option("--min-freq", help="Minimum BPE frequency.")] = 2,
) -> None:
    """Train and save a 100% lossless Mymr-Jamo ('Burmese Hangul') tokenizer."""
    from burmese_tokopt.dropin import train_mymr_jamo_tokenizer

    lines = [ln for ln in corpus.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        console.print("[bold red]Corpus file is empty.[/bold red]")
        raise typer.Exit(code=2)

    tok = train_mymr_jamo_tokenizer(
        lines,
        vocab_size=vocab_size,
        mode=mode,  # type: ignore[arg-type]
        min_frequency=min_freq,
    )
    tok.save(out_dir)
    console.print(
        Panel(
            f"[bold green]Saved Mymr-Jamo tokenizer to:[/bold green] {out_dir}\n"
            f"Mode: {mode} | Vocab size: {tok.vocab_size:,} | Lossless: 100%",
            title="Mymr-Jamo Tokenizer Ready",
            border_style="green",
        )
    )


if __name__ == "__main__":
    app()
