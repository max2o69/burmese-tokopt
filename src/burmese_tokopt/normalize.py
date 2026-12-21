"""Conservative Burmese text normalization with explicit losslessness modes.

Modes:
- ``exact``: Byte-exact preservation (never modifies characters).
- ``canonical``: Conservative Unicode hygiene (high-confidence Zawgyi->Unicode with
  cousin-script guards, zero-width noise cleanup, proven-safe UTN #11 mark pairs,
  and optional Burmese->ASCII digits).
- ``semantic``: Reserved for semantic compression pipelines (Win 2).
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from enum import Enum

import para

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from myanmartools import ZawgyiDetector

    _DETECTOR = ZawgyiDetector()

# Myanmar core block codepoints for length counting
_MYANMAR_CHAR_RE = re.compile(r"[\u1000-\u109F]")

# Codepoints specific to cousin scripts (Pali/Sanskrit/Mon U+1050..105F, Shan digits/symbols
# U+1098..109F, Myanmar Extended-A/B) that Zawgyi never repurposes.
# Note: Zawgyi repurposes U+1060..U+1097, so Shan/Karen text using those slots is guarded
# statistically by Google's ZawgyiDetector (e.g., Shan text scores ~1e-60 << 0.95).
_COUSIN_SCRIPT_RE = re.compile(r"[\u1050-\u105F\u1098-\u109F\uAA60-\uAA7F\uA9E0-\uA9FF]")

# Invisible noise characters safe to remove in canonical mode
_INVISIBLE_NOISE_RE = re.compile(r"[\u200B\uFEFF]")

# Horizontal whitespace runs (preserves newlines)
_MULTI_HSPACE_RE = re.compile(r"[ \t]{2,}")

# Burmese digits U+1040..U+1049 -> ASCII 0..9
_BURMESE_DIGIT_TRANS = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")


class LosslessMode(str, Enum):
    """Explicit fidelity contract for text transformations."""

    EXACT = "exact"
    CANONICAL = "canonical"
    SEMANTIC = "semantic"


@dataclass(frozen=True, slots=True)
class NormalizeConfig:
    """Configuration for conservative Burmese normalization."""

    mode: LosslessMode = LosslessMode.CANONICAL
    convert_zawgyi: bool = True
    zawgyi_threshold: float = 0.95
    min_myanmar_chars_for_zawgyi: int = 8
    guard_cousin_scripts: bool = True
    strip_invisible: bool = True
    fix_common_mark_order: bool = True
    normalize_digits: bool = True
    collapse_spaces: bool = True


@dataclass(frozen=True, slots=True)
class NormalizeResult:
    """Output and full audit trail of ``normalize_text``."""

    text: str
    original: str
    mode: LosslessMode
    changed: bool
    zawgyi_probability: float
    zawgyi_converted: bool
    has_cousin_script_chars: bool
    actions: tuple[str, ...]


def detect_zawgyi_probability(text: str) -> float:
    """Return Google Myanmar Tools statistical Zawgyi probability in [0.0, 1.0].

    Returns 0.0 for strings without Myanmar characters.
    """
    if not text or not _MYANMAR_CHAR_RE.search(text):
        return 0.0
    prob = float(_DETECTOR.get_zawgyi_probability(text))
    if math.isnan(prob):
        return 0.0
    return max(0.0, min(1.0, prob))


def has_cousin_script_chars(text: str) -> bool:
    """Return True if text contains Shan/Mon/Karen/Myanmar-Extended codepoints."""
    return bool(_COUSIN_SCRIPT_RE.search(text))


def normalize_text(text: str, config: NormalizeConfig | None = None) -> NormalizeResult:
    """Normalize Burmese text according to an explicit losslessness contract."""
    cfg = config or NormalizeConfig()
    zg_prob = detect_zawgyi_probability(text)
    cousin_present = has_cousin_script_chars(text)

    if cfg.mode == LosslessMode.EXACT or not text:
        return NormalizeResult(
            text=text,
            original=text,
            mode=cfg.mode,
            changed=False,
            zawgyi_probability=zg_prob,
            zawgyi_converted=False,
            has_cousin_script_chars=cousin_present,
            actions=(),
        )

    out = text
    actions: list[str] = []
    zawgyi_converted = False

    # 1. Strip zero-width space (U+200B) and BOM (U+FEFF) first so invisible noise
    # cannot interfere with downstream Zawgyi conversion or token merges.
    if cfg.strip_invisible:
        cleaned = _INVISIBLE_NOISE_RE.sub("", out)
        if cleaned != out:
            out = cleaned
            actions.append("strip_invisible")

    # 2. Conservative Zawgyi -> Unicode conversion
    myanmar_char_count = len(_MYANMAR_CHAR_RE.findall(out))
    if (
        cfg.convert_zawgyi
        and myanmar_char_count >= cfg.min_myanmar_chars_for_zawgyi
        and zg_prob >= cfg.zawgyi_threshold
        and not (cfg.guard_cousin_scripts and cousin_present)
    ):
        converted = para.zg_to_unicode(out)
        if converted != out:
            out = converted
            zawgyi_converted = True
            actions.append(f"zawgyi_to_unicode(p={zg_prob:.3f})")

    # 3. Proven-safe canonical mark fixes (never touch canonical forms like မင်္ဂလာပါ):
    # - Unicode NFC canonical combining order: dot-below (U+1037, ccc=7) before asat (U+103A, ccc=9)
    # - UTN #11 canonical storage order: lower vowel u (U+102F) before anusvara (U+1036)
    if cfg.fix_common_mark_order:
        fixed = out.replace("\u103a\u1037", "\u1037\u103a").replace("\u1036\u102f", "\u102f\u1036")
        if fixed != out:
            out = fixed
            actions.append("fix_utn11_mark_pairs")

    # 4. Burmese numerals -> ASCII digits
    if cfg.normalize_digits:
        digit_norm = out.translate(_BURMESE_DIGIT_TRANS)
        if digit_norm != out:
            out = digit_norm
            actions.append("burmese_digits_to_ascii")

    # 5. Collapse redundant horizontal whitespace (preserve line breaks)
    if cfg.collapse_spaces:
        collapsed = _MULTI_HSPACE_RE.sub(" ", out)
        if collapsed != out:
            out = collapsed
            actions.append("collapse_spaces")

    return NormalizeResult(
        text=out,
        original=text,
        mode=cfg.mode,
        changed=(out != text),
        zawgyi_probability=zg_prob,
        zawgyi_converted=zawgyi_converted,
        has_cousin_script_chars=cousin_present,
        actions=tuple(actions),
    )
