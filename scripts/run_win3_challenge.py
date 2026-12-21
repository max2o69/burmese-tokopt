"""Run the 40-item Burmese Minimal-Pair Challenge Audit on Google Colab CPU (0 GPU units).

Usage:
    colab run -s burmese-win3 --timeout 0 scripts/run_win3_challenge.py nllb
"""

from __future__ import annotations

import importlib
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _ensure_installed() -> Path:
    repo_dir = Path("/content/burmese-tokopt")
    if not repo_dir.exists():
        print("Cloning max2o69/burmese-tokopt...", flush=True)
        subprocess.run(
            ["git", "clone", "-q", "https://github.com/max2o69/burmese-tokopt.git", str(repo_dir)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(repo_dir), "pull", "-q"], check=True)

    print("Installing burmese-tokopt[translate]...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", f"{repo_dir}[translate]"],
        check=True,
    )
    src_path = str(repo_dir / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    importlib.invalidate_caches()
    return repo_dir


class _CachingTranslator:
    """Cache sentence translations so evaluating multiple tokenizers runs MT only once."""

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
    repo_dir = _ensure_installed()

    import torch

    from burmese_tokopt import get_translator
    from burmese_tokopt.eval_challenge import (
        evaluate_challenge_set,
        load_challenge_set,
        render_markdown_report,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Runtime: PyTorch {torch.__version__} | device={device} | backend={backend_name}", flush=True)

    items = load_challenge_set(repo_dir / "data" / "burmese_minimal_pairs.jsonl")
    print(f"Loaded {len(items)} Burmese minimal-pair challenge items.", flush=True)

    t0 = time.perf_counter()
    translator = _CachingTranslator(get_translator(backend_name, device=device))
    print(f"Loaded {translator.name} in {time.perf_counter() - t0:.1f}s\n", flush=True)

    for tok in ("o200k_base", "cl100k_base"):
        ts = time.perf_counter()
        report = evaluate_challenge_set(items, tokenizer=tok, translator=translator)
        dt = time.perf_counter() - ts
        print(render_markdown_report(report), flush=True)
        print(f"(evaluated {tok} in {dt:.1f}s)\n", flush=True)

        if tok == "o200k_base":
            print("### Per-Category Savings on o200k_base (%)", flush=True)
            print("| Category | canonical_alias | selective_hybrid | selective_alias | full_mt_pivot |", flush=True)
            print("| :--- | ---: | ---: | ---: | ---: |", flush=True)
            for cat, strat_map in report.category_savings.items():
                print(
                    f"| `{cat}` | {-strat_map.get('canonical_alias', 0.0):+.1f}% | "
                    f"{-strat_map.get('selective_hybrid', 0.0):+.1f}% | "
                    f"{-strat_map.get('selective_alias', 0.0):+.1f}% | "
                    f"{-strat_map.get('full_mt_pivot', 0.0):+.1f}% |",
                    flush=True,
                )

            # Spotlight failures comparing selective_hybrid vs full_mt_pivot
            sel_fails = [f for f in report.failures if f.strategy == "selective_hybrid"]
            full_fails = [f for f in report.failures if f.strategy == "full_mt_pivot"]
            print(
                f"\n### Failure Breakdown: selective_hybrid={len(sel_fails)} vs full_mt_pivot={len(full_fails)}",
                flush=True,
            )
            if sel_fails:
                print("\n**selective_hybrid failures:**", flush=True)
                for f in sel_fails[:12]:
                    print(f"- `{f.item_id}` ({f.category}): {f.reason} -> {f.output}", flush=True)
            if full_fails:
                print("\n**Sample full_mt_pivot failures (first 10):**", flush=True)
                for f in full_fails[:10]:
                    print(f"- `{f.item_id}` ({f.category}): {f.reason} -> {f.output}", flush=True)
            print(flush=True)


if __name__ == "__main__":
    main()
