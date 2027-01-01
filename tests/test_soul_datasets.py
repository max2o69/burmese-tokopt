"""Validation tests for BLiMP-Myanmar-Spoken-120 and Myanmar-Soul-DPO-120 datasets."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from pathlib import Path

from burmese_tokopt.normalize import detect_zawgyi_probability

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_blimp_myanmar_spoken_120_integrity() -> None:
    path = REPO_ROOT / "data" / "blimp_myanmar_spoken_120.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 120
    cats = Counter(r["category"] for r in rows)
    assert len(cats) == 6
    assert all(cnt == 20 for cnt in cats.values()), f"Expected 20 per category, got {cats}"
    ids = {r["id"] for r in rows}
    assert len(ids) == 120
    for r in rows:
        g, b = r["sentence_good"], r["sentence_bad"]
        assert g != b
        assert unicodedata.normalize("NFC", g) == g
        assert unicodedata.normalize("NFC", b) == b
        # Guard against Zawgyi visual-order / Zawgyi-only codepoints (short spoken 'အဲ့' triggers ~0.69 myanmartools prior)
        assert detect_zawgyi_probability(g) < 0.90, f"Zawgyi detected in {r['id']} good"
        assert detect_zawgyi_probability(b) < 0.90, f"Zawgyi detected in {r['id']} bad"
        assert not any(0x1060 <= ord(c) <= 0x1097 for c in g + b), f"Zawgyi codepoint in {r['id']}"


def test_myanmar_soul_dpo_120_integrity() -> None:
    path = REPO_ROOT / "data" / "myanmar_soul_dpo_120.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 120
    ids = {r["id"] for r in rows}
    assert len(ids) == 120
    regs = Counter(r["register"] for r in rows)
    assert set(regs.keys()) == {"casual_ngar_nin", "casual_ngar_min", "polite_kinship", "pro_drop"}
    total_chosen_chars = 0
    total_rejected_chars = 0
    for r in rows:
        for field in ("user", "chosen", "rejected"):
            txt = r[field]
            assert txt.strip()
            assert unicodedata.normalize("NFC", txt) == txt
            assert detect_zawgyi_probability(txt) < 0.5, f"Zawgyi detected in {r['id']}.{field}"
        assert r["chosen"] != r["rejected"]
        # Soulful spoken replies should not contain stiff literary full stop ။
        assert "။" not in r["chosen"], f"Stiff full stop in chosen {r['id']}"
        total_chosen_chars += len(r["chosen"])
        total_rejected_chars += len(r["rejected"])
    # Natural spoken replies should be dramatically shorter than literary AI slop!
    assert total_chosen_chars < 0.55 * total_rejected_chars
