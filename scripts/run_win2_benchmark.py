"""End-to-end Win 2 live benchmark script for Google Colab (CPU or GPU) or local execution.

Usage:
    colab run -s burmese-win2 --timeout 0 scripts/run_win2_benchmark.py nllb
    colab run -s burmese-win2 --timeout 0 scripts/run_win2_benchmark.py m2m100

Installs ``burmese-tokopt[translate]`` from GitHub, loads the requested translator backend
(``nllb`` or ``m2m100``), caches batch translations across tokenizers for speed, and prints
exact token counts, MY/EN ratios, latency, and actual hybrid vs. full MT outputs.
"""

from __future__ import annotations

import subprocess
import sys
import time
from typing import Any


def _ensure_installed() -> None:
    print("Installing latest burmese-tokopt[translate] from GitHub...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--upgrade",
            "burmese-tokopt[translate] @ git+https://github.com/max2o69/burmese-tokopt.git",
        ],
        check=True,
    )


class _CachingTranslator:
    """In-memory batch cache so evaluating multiple tokenizers never repeats MT inference."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._cache: dict[tuple[str, str, str], str] = {}

    @property
    def name(self) -> str:
        return str(self._inner.name)

    @property
    def license_id(self) -> str:
        return str(self._inner.license_id)

    def translate_batch(
        self,
        texts: list[str],
        src_lang: str = "my",
        tgt_lang: str = "en",
    ) -> list[str]:
        missing: list[str] = []
        for t in texts:
            key = (src_lang, tgt_lang, t)
            if key not in self._cache and t not in missing:
                missing.append(t)
        if missing:
            translated = self._inner.translate_batch(missing, src_lang=src_lang, tgt_lang=tgt_lang)
            for src, tgt in zip(missing, translated, strict=True):
                self._cache[(src_lang, tgt_lang, src)] = tgt
        return [self._cache[(src_lang, tgt_lang, t)] for t in texts]


def main() -> None:
    backend_name = sys.argv[1] if len(sys.argv) > 1 else "nllb"
    _ensure_installed()

    import torch

    from burmese_tokopt import (
        LosslessMode,
        get_translator,
        route_compression,
    )
    from burmese_tokopt.samples import (
        MESSY_ZAWGYI_SAMPLE,
        PARALLEL_EN,
        PARALLEL_MY,
        REPEATED_ENTITY_REPORT,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Runtime: PyTorch {torch.__version__} | device={device} | backend={backend_name}", flush=True)

    t0 = time.perf_counter()
    translator = _CachingTranslator(get_translator(backend_name, device=device))
    print(f"Loaded {translator.name} ({translator.license_id}) in {time.perf_counter() - t0:.1f}s\n", flush=True)

    workloads: list[tuple[str, str, str | None]] = [
        ("1. Parallel Sentence (vs. English)", PARALLEL_MY, PARALLEL_EN),
        ("2. Messy Zawgyi + ZWSP + Digits", MESSY_ZAWGYI_SAMPLE, None),
        ("3. Multi-Paragraph Burmese Financial Report", REPEATED_ENTITY_REPORT, None),
    ]

    for label, text, en_ref in workloads:
        print("=" * 80, flush=True)
        print(f"WORKLOAD: {label}", flush=True)
        print("=" * 80, flush=True)

        outputs_printed = False
        for tok in ("o200k_base", "cl100k_base"):
            ts = time.perf_counter()
            res = route_compression(
                text,
                mode=LosslessMode.SEMANTIC,
                tokenizer=tok,
                translator=translator,
                allow_full_mt=False,
                include_exploratory_burglish=True,
                parallel_english=en_ref,
            )
            dt = time.perf_counter() - ts

            header = f"{'Strategy':<19} {'Mode':<10} {'Tok':>5} {'Saved':>15} {'vs EN':>7}  Notes"
            print(f"\n[{tok} | {dt:.2f}s | winner={res.winner.strategy}]", flush=True)
            print(header, flush=True)
            print("-" * len(header), flush=True)
            for c in res.candidates:
                saved_s = "-" if c.strategy == "original" else f"{-c.tokens_saved:+d} ({-c.savings_pct:+.1f}%)"
                en_s = f"{c.ratio_vs_english:.2f}x" if c.ratio_vs_english is not None else "-"
                mark = "*" if c.strategy == res.winner.strategy else " "
                print(
                    f"{mark}{c.strategy:<18} {c.mode.value:<10} {c.tokens:>5} {saved_s:>15} {en_s:>7}  {c.notes}",
                    flush=True,
                )

            if not outputs_printed:
                outputs_printed = True
                print("\n--- Generated Representations ---", flush=True)
                for c in res.candidates:
                    if c.strategy in ("selective_hybrid", "selective_alias", "full_mt_pivot"):
                        print(f"\n[{c.strategy} ({c.tokens} tok on {tok})]:\n{c.text}", flush=True)


if __name__ == "__main__":
    main()
