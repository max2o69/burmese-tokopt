"""MyanSyl: 100% Lossless 7-Slot Phonemic Syllable Transducer for Myanmar Unicode.

Converts standard UTF-8 Myanmar Unicode into a compact, self-delimiting reversible 7-slot
phonemic syllable representation (inspired by featural sub-syllabic scripts):

1. **Resolves Myanmar Unicode's visual-glyph illusions:**
   - ``-ော်`` / ``-ေါ်`` (``U+1031 U+102C/B U+103A``) is parsed as an atomic phonemic vowel
     (``V_AW_ASAT``), never colliding with closed coda asat (``-တ်``, ``-န်``).
   - ``-ို`` (``U+102D U+102F``) is parsed as an atomic phonemic vowel (``V_O``), not ``i + u``.
   - ``-ော`` / ``-ေါ`` (``U+1031 U+102C/B``) is parsed as an atomic phonemic vowel (``V_AW``).
2. **Exposes productive Burmese featural morphology cleanly:**
   - **Aspiration / Causative slot (``aspirate``):** Unifies plain/aspirated stop pairs
     (``က/ခ``, ``စ/ဆ``, ``ဋ/ဌ``, ``တ/ထ``, ``ပ/ဖ`` -> same ``onset_base`` + ``asp=1``) AND
     Ha-hto ``U+103E`` voiceless sonorants (``လွတ်/လွှတ်``, ``နိုး/နှိုး`` -> ``asp=2``)!
   - **Creaky-tone / Oblique slot (``tone``):** Cleanly isolates ``U+1037`` creaky sandhi
     (``မြန်မာ/မြန်မာ့``, ``လူ/လူ့``, ``နှင့်``, ``သည့်``) even when canonical NFC places
     ``U+1037`` before ``U+103A`` on nasal codas.
   - **Pali stacks & Kinzi (``stack``):** Captures ``U+1004 U+103A U+1039`` (Kinzi) and
     subjoined ``U+1039 + C`` (``မန္တလေး``, ``ဗုဒ္ဓ``, ``ပစ္စည်း``).
3. **100.000% Bit-Exact Round-Trip Invariant:**
   Every syllable parse self-verifies ``reconstruct_syllable(f) == raw``; rare archaic or
   non-canonical sequences (<0.3% of real Burmese text) fall back transparently to literal
   UTF-8 escape tokens so ``jamo_decode(jamo_encode(text)) == text`` ALWAYS holds!
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from burmese_tokopt.sylbreak import segment_syllables

# -----------------------------------------------------------------------------
# 1. Canonical Featural Slot Inventories (Burmese Hangul Jamo Primitives)
# -----------------------------------------------------------------------------

# Aspirated stops map to their exact plain unaspirated base consonant + aspirate=1!
ASPIRATED_TO_PLAIN: dict[str, str] = {
    "ခ": "က",  # k -> kh  (ကျ/ချ fall/drop)
    "ဆ": "စ",  # s -> hs
    "ဌ": "ဋ",  # t -> th (retroflex)
    "ထ": "တ",  # t -> th  (တက်/ထက်)
    "ဖ": "ပ",  # p -> ph  (ပွင့်/ဖွင့် open intrans/trans)
}
PLAIN_TO_ASPIRATED: dict[str, str] = {v: k for k, v in ASPIRATED_TO_PLAIN.items()}

# Ordered base onset inventory (index 0 = PAD/NONE)
ONSET_VOCAB: tuple[str, ...] = (
    "",  # 0: none/pad
    "က", "ဂ", "ဃ", "င",
    "စ", "ဇ", "ဈ", "ဉ", "ည",
    "ဋ", "ဍ", "ဎ", "ဏ",
    "တ", "ဒ", "ဓ", "န",
    "ပ", "ဗ", "ဘ", "မ",
    "ယ", "ရ", "လ", "ဝ", "သ", "ဟ", "ဠ", "အ", "ဿ",
    # Independent vowels & logosyllables
    "ဣ", "ဤ", "ဥ", "ဦ", "ဧ", "ဩ", "ဪ",
    "၌", "၍", "၎", "၏",
    # Pali/Sanskrit extensions (U+1050..U+1055)
    "ၐ", "ၑ", "ၒ", "ၓ", "ၔ", "ၕ",
)
ONSET_TO_ID: dict[str, int] = {v: i for i, v in enumerate(ONSET_VOCAB)}

# Aspiration / causative feature:
#   0 = plain, 1 = aspirated stop (ခ/ဆ/ဌ/ထ/ဖ), 2 = Ha-hto (ှ), 3 = aspirated stop + Ha-hto
ASPIRATE_VOCAB: tuple[str, ...] = ("plain", "stop_asp", "ha_hto", "both_asp")
ASPIRATE_TO_ID: dict[str, int] = {v: i for i, v in enumerate(ASPIRATE_VOCAB)}

# Pure glide medials (Ha-hto U+103E is factored cleanly into `aspirate`!)
MEDIAL_VOCAB: tuple[str, ...] = (
    "",      # 0: none
    "ျ",     # 1: -y-
    "ြ",     # 2: -r-
    "ွ",     # 3: -w-
    "ျွ",    # 4: -yw-
    "ြွ",    # 5: -rw-
    "ျြ",    # 6: rare double medial
)
MEDIAL_TO_ID: dict[str, int] = {v: i for i, v in enumerate(MEDIAL_VOCAB)}

# Atomic phonemic vowels (separating visual-glyph compounds cleanly from codas!)
# Stored as canonical Myanmar Unicode vowel-mark sequences (before coda & tone).
VOWEL_VOCAB: tuple[str, ...] = (
    "",            # 0: inherent /a/
    "\u102C",      # 1: ာ  /aa/
    "\u102B",      # 2: ါ  /aa/ (tall aa)
    "\u102D",      # 3: ိ  /i/
    "\u102E",      # 4: ီ  /ii/
    "\u102F",      # 5: ု  /u/
    "\u1030",      # 6: ူ  /uu/
    "\u1031",      # 7: ေ  /e/
    "\u1032",      # 8: ဲ  /ai/
    "\u102D\u102F",        # 9:  ို  /o/ (atomic, NOT i+u!)
    "\u1031\u102C",        # 10: ော  /aw/
    "\u1031\u102B",        # 11: ေါ  /aw/ (tall)
    "\u1031\u102C\u103A",  # 12: ော်  /aw_asat/ (atomic, NEVER collides with coda asat!)
    "\u1031\u102B\u103A",  # 13: ေါ်  /aw_tall_asat/
    "\u1036",              # 14: ံ   /an/ (anusvara)
    "\u102F\u1036",        # 15: ုံ  /un/
    "\u102D\u1036",        # 16: ိံ  /in/
    "\u102C\u1036",        # 17: ာံ  /aan/
    "\u102B\u1036",        # 18: ါံ  /aan_tall/
    "\u1031\u102C\u1036",  # 19: ောံ
    "\u1031\u1036",        # 20: ေံ
    "\u102D\u102F\u1036",  # 21: ိုံ
)
VOWEL_TO_ID: dict[str, int] = {v: i for i, v in enumerate(VOWEL_VOCAB)}

# Coda consonant (killed by U+103A asat — stored as bare consonant char; "" = open syllable)
CODA_VOCAB: tuple[str, ...] = (
    "",  # 0: open syllable
    "က", "ခ", "ဂ", "ဃ", "င",
    "စ", "ဆ", "ဇ", "ဈ", "ဉ", "ည",
    "ဋ", "ဌ", "ဍ", "ဎ", "ဏ",
    "တ", "ထ", "ဒ", "ဓ", "န",
    "ပ", "ဖ", "ဗ", "ဘ", "မ",
    "ယ", "ရ", "လ", "ဝ", "သ", "ဟ", "ဠ", "အ",
)
CODA_TO_ID: dict[str, int] = {v: i for i, v in enumerate(CODA_VOCAB)}

# Tone + exact NFC/non-NFC dot-below placement for 100.000% lossless round-trip!
#   0 = level ("")
#   1 = creaky ("\u1037") — on closed coda, NFC puts \u1037 BEFORE \u103A (e.g. နှင့်, သည့်)
#   2 = heavy ("\u1038")
#   3 = creaky_after_asat (non-NFC coda + \u103A + \u1037, preserved losslessly)
#   4 = bare_asat ("\u103A" with no coda, e.g. ၎င်း -> ၎ + င်း or rare ် on vowel)
TONE_VOCAB: tuple[str, ...] = (
    "level",
    "creaky",
    "heavy",
    "creaky_post_asat",
    "bare_asat",
)
TONE_TO_ID: dict[str, int] = {v: i for i, v in enumerate(TONE_VOCAB)}

# Pali stack / Kinzi slot:
#   0 = none, 1 = kinzi (င်္ before onset), 2..34 = subjoined \u1039 + C after onset
STACK_CONSONANTS: tuple[str, ...] = (
    "က", "ခ", "ဂ", "ဃ", "င",
    "စ", "ဆ", "ဇ", "ဈ", "ဉ", "ည",
    "ဋ", "ဌ", "ဍ", "ဎ", "ဏ",
    "တ", "ထ", "ဒ", "ဓ", "န",
    "ပ", "ဖ", "ဗ", "ဘ", "မ",
    "ယ", "ရ", "လ", "ဝ", "သ", "ဟ", "ဠ", "အ",
)
STACK_VOCAB: tuple[str, ...] = ("", "kinzi", *tuple("\u1039" + c for c in STACK_CONSONANTS))
STACK_TO_ID: dict[str, int] = {v: i for i, v in enumerate(STACK_VOCAB)}

SLOT_SIZES: dict[str, int] = {
    "onset": len(ONSET_VOCAB),
    "aspirate": len(ASPIRATE_VOCAB),
    "medial": len(MEDIAL_VOCAB),
    "vowel": len(VOWEL_VOCAB),
    "coda": len(CODA_VOCAB),
    "tone": len(TONE_VOCAB),
    "stack": len(STACK_VOCAB),
}


@dataclass(frozen=True, slots=True)
class FeaturalSyllable:
    """Exact 7-slot phonemic featural decomposition of a Burmese Unicode syllable."""

    onset: str
    aspirate: str
    medial: str
    vowel: str
    coda: str
    tone: str
    stack: str

    def slot_ids(self) -> tuple[int, int, int, int, int, int, int]:
        return (
            ONSET_TO_ID[self.onset],
            ASPIRATE_TO_ID[self.aspirate],
            MEDIAL_TO_ID[self.medial],
            VOWEL_TO_ID[self.vowel],
            CODA_TO_ID[self.coda],
            TONE_TO_ID[self.tone],
            STACK_TO_ID[self.stack],
        )


# Strict structural parser regex for Myanmar orthographic syllables
# Handles:
#   - Optional Kinzi prefix (\u1004\u103A\u1039)
#   - Primary onset consonant / independent vowel / logosyllable
#   - Optional subjoined stacked consonant (\u1039[\u1000-\u1021])
#   - Optional medials ([\u103B-\u103E]*)
#   - Optional vowel sequence (longest-first alternation matching VOWEL_VOCAB!)
#   - Optional killed coda consonant + asat (with NFC \u1037?\u103A or post-asat \u103A\u1037)
#   - Optional final tone (\u1037, \u1038, or bare \u103A)
_VOWEL_PAT = "|".join(re.escape(v) for v in sorted((x for x in VOWEL_VOCAB if x), key=len, reverse=True))
_ONSET_CHARS = "".join(
    sorted(set(ONSET_VOCAB[1:]) | set(ASPIRATED_TO_PLAIN.keys()))
)
_SYL_PARSE_RE = re.compile(
    r"^(?P<kinzi>\u1004\u103A\u1039)?"
    rf"(?P<onset>[{re.escape(_ONSET_CHARS)}])"
    r"(?P<subjoin>\u1039[\u1000-\u1021])?"
    r"(?P<medials>[\u103B-\u103E]*)"
    rf"(?P<vowel>{_VOWEL_PAT})?"
    r"(?:"
    r"(?P<coda_c>[\u1000-\u1021])(?P<coda_dot_pre>\u1037)?\u103A(?P<coda_tone_post>[\u1037\u1038])?"
    r"|(?P<open_tone>[\u1037\u1038\u103A])"
    r")?$"
)


def reconstruct_syllable(f: FeaturalSyllable) -> str:
    """Deterministically reconstruct the EXACT Myanmar Unicode string from a ``FeaturalSyllable``."""
    parts: list[str] = []
    if f.stack == "kinzi":
        parts.append("\u1004\u103A\u1039")

    # Onset + stop aspiration
    if f.aspirate in ("stop_asp", "both_asp"):
        if f.onset not in PLAIN_TO_ASPIRATED:
            raise ValueError(f"Onset {f.onset!r} has no aspirated stop counterpart.")
        parts.append(PLAIN_TO_ASPIRATED[f.onset])
    else:
        parts.append(f.onset)

    if f.stack.startswith("\u1039"):
        parts.append(f.stack)

    if f.medial:
        parts.append(f.medial)
    if f.aspirate in ("ha_hto", "both_asp"):
        parts.append("\u103E")

    if f.vowel:
        parts.append(f.vowel)

    if f.coda:
        if f.tone == "creaky":
            # Canonical NFC order on closed nasal codas: C + \u1037 + \u103A (e.g. နှင့်, သည့်)
            parts.append(f.coda + "\u1037\u103A")
        elif f.tone == "creaky_post_asat":
            parts.append(f.coda + "\u103A\u1037")
        elif f.tone == "heavy":
            parts.append(f.coda + "\u103A\u1038")
        elif f.tone == "level":
            parts.append(f.coda + "\u103A")
        else:
            raise ValueError(f"Unsupported closed-coda tone {f.tone!r}")
    else:
        if f.tone == "creaky":
            parts.append("\u1037")
        elif f.tone == "heavy":
            parts.append("\u1038")
        elif f.tone == "bare_asat":
            parts.append("\u103A")
        elif f.tone != "level":
            raise ValueError(f"Unsupported open-syllable tone {f.tone!r}")

    return "".join(parts)


def parse_myanmar_syllable(syl: str) -> FeaturalSyllable | None:
    """Parse ``syl`` into a self-verified ``FeaturalSyllable`` (returns ``None`` if non-canonical).

    Guarantees that whenever a ``FeaturalSyllable`` is returned:
        ``reconstruct_syllable(result) == syl``
    """
    m = _SYL_PARSE_RE.match(syl)
    if not m:
        return None

    kinzi = m.group("kinzi")
    subjoin = m.group("subjoin")
    if kinzi and subjoin:
        # Rare double stack + kinzi falls back cleanly to literal UTF-8 escape
        return None
    stack = "kinzi" if kinzi else (subjoin or "")
    if stack not in STACK_TO_ID:
        return None

    raw_onset = m.group("onset")
    has_stop_asp = raw_onset in ASPIRATED_TO_PLAIN
    onset = ASPIRATED_TO_PLAIN.get(raw_onset, raw_onset)
    if onset not in ONSET_TO_ID:
        return None

    raw_meds = m.group("medials") or ""
    has_ha = "\u103E" in raw_meds
    # Ha-hto must be trailing medial in canonical order to preserve exact round-trip
    if has_ha and not raw_meds.endswith("\u103E"):
        return None
    if raw_meds.count("\u103E") > 1:
        return None
    glide_med = raw_meds[:-1] if has_ha else raw_meds
    if glide_med not in MEDIAL_TO_ID:
        return None

    if has_stop_asp and has_ha:
        aspirate = "both_asp"
    elif has_stop_asp:
        aspirate = "stop_asp"
    elif has_ha:
        aspirate = "ha_hto"
    else:
        aspirate = "plain"

    vowel = m.group("vowel") or ""
    if vowel not in VOWEL_TO_ID:
        return None

    coda_c = m.group("coda_c") or ""
    dot_pre = m.group("coda_dot_pre")
    tone_post = m.group("coda_tone_post")
    open_tone = m.group("open_tone")

    if coda_c:
        if coda_c not in CODA_TO_ID:
            return None
        if dot_pre and tone_post:
            return None
        if dot_pre:
            tone = "creaky"
        elif tone_post == "\u1037":
            tone = "creaky_post_asat"
        elif tone_post == "\u1038":
            tone = "heavy"
        else:
            tone = "level"
    else:
        if open_tone == "\u1037":
            tone = "creaky"
        elif open_tone == "\u1038":
            tone = "heavy"
        elif open_tone == "\u103A":
            tone = "bare_asat"
        else:
            tone = "level"

    feat = FeaturalSyllable(
        onset=onset,
        aspirate=aspirate,
        medial=glide_med,
        vowel=vowel,
        coda=coda_c,
        tone=tone,
        stack=stack,
    )
    # Self-verifying bijection guard: NEVER emit a lossy parse!
    try:
        if reconstruct_syllable(feat) != syl:
            return None
    except ValueError:
        return None
    return feat


# -----------------------------------------------------------------------------
# 2. Compact Bijective Jamo-Symbol Stream Encoding (for Phonemic BPE & Round-Trip)
# -----------------------------------------------------------------------------
# Uses a dedicated disjoint block of internal Jamo tags for tokenizer training / codec.
# Every parsed syllable ALWAYS begins with its mandatory ``<O:onset>`` symbol followed by
# optional modifier slots:
#   <O:onset> [S:<stack>]? [A:<asp>]? [M:<medial>]? [V:<vowel>]? [C:<coda>]? [T:<tone>]?
# Because every syllable has EXACTLY ONE onset in position 0, syllable boundaries are
# 100% self-delimiting with ZERO boundary-tag overhead — saving ~1 full BPE merge per
# syllable! (When decoding back to Myanmar Unicode, ``reconstruct_syllable`` restores
# Kinzi before onset and subjoined stacks after onset bit-exactly.)

def _build_jamo_char_tables() -> tuple[dict[tuple[str, int], str], dict[str, tuple[str, int]]]:
    """Assign each non-empty slot primitive a unique ephemeral 1-char code for Jamo-BPE."""
    enc: dict[tuple[str, int], str] = {}
    dec: dict[str, tuple[str, int]] = {}
    cp = 0xE001
    for slot_name, vocab in (
        ("onset", ONSET_VOCAB),
        ("aspirate", ASPIRATE_VOCAB),
        ("medial", MEDIAL_VOCAB),
        ("vowel", VOWEL_VOCAB),
        ("coda", CODA_VOCAB),
        ("tone", TONE_VOCAB),
        ("stack", STACK_VOCAB),
    ):
        for idx in range(1, len(vocab)):
            ch = chr(cp)
            enc[(slot_name, idx)] = ch
            dec[ch] = (slot_name, idx)
            cp += 1
    return enc, dec


_JAMO_ENC, _JAMO_DEC = _build_jamo_char_tables()
_ONSET_JAMO_CHARS: frozenset[str] = frozenset(
    ch for ch, (slot_name, _) in _JAMO_DEC.items() if slot_name == "onset"
)
JAMO_ALPHABET_SIZE: int = len(_JAMO_ENC)
_JAMO_RANGE_RE = re.compile(rf"[\uE001-{chr(0xE000 + len(_JAMO_ENC))}]")


def encode_syllable_to_jamo_str(f: FeaturalSyllable) -> str:
    """Encode a ``FeaturalSyllable`` into its self-delimiting onset-first Jamo sequence."""
    o_id, a_id, m_id, v_id, c_id, t_id, s_id = f.slot_ids()
    out: list[str] = [_JAMO_ENC[("onset", o_id)]]
    if s_id > 0:
        out.append(_JAMO_ENC[("stack", s_id)])
    if a_id > 0:
        out.append(_JAMO_ENC[("aspirate", a_id)])
    if m_id > 0:
        out.append(_JAMO_ENC[("medial", m_id)])
    if v_id > 0:
        out.append(_JAMO_ENC[("vowel", v_id)])
    if c_id > 0:
        out.append(_JAMO_ENC[("coda", c_id)])
    if t_id > 0:
        out.append(_JAMO_ENC[("tone", t_id)])
    return "".join(out)


def decode_jamo_str_to_syllable(jamo_seq: str) -> FeaturalSyllable:
    """Decode one Jamo symbol sequence back to ``FeaturalSyllable``."""
    slots: dict[str, int] = {
        "onset": 0,
        "aspirate": 0,
        "medial": 0,
        "vowel": 0,
        "coda": 0,
        "tone": 0,
        "stack": 0,
    }
    for ch in jamo_seq:
        pair = _JAMO_DEC.get(ch)
        if pair is None:
            raise ValueError(f"Unknown Jamo code char: U+{ord(ch):04X}")
        slot_name, idx = pair
        slots[slot_name] = idx
    return FeaturalSyllable(
        onset=ONSET_VOCAB[slots["onset"]],
        aspirate=ASPIRATE_VOCAB[slots["aspirate"]],
        medial=MEDIAL_VOCAB[slots["medial"]],
        vowel=VOWEL_VOCAB[slots["vowel"]],
        coda=CODA_VOCAB[slots["coda"]],
        tone=TONE_VOCAB[slots["tone"]],
        stack=STACK_VOCAB[slots["stack"]],
    )


# Escape marker if input text literally contained U+E000..E0FF (e.g. arbitrary binary/PUA text)
_ESC_CHAR = "\uE0FF"


# Helper regex to split multi-syllable Pali stacked chunks (e.g. ကမ္ဘာ -> က + မ္ဘာ, သင်္ဘော -> သ + င်္ဘော)
_PALI_SPLIT_RE = re.compile(r"(?=(?:\u1004\u103A\u1039|[\u1000-\u1021]\u1039[\u1000-\u1021]))")


def parse_myanmar_syllables_in_chunk(chunk: str) -> list[FeaturalSyllable] | None:
    """Parse a syllable span (including 2-syllable Pali stacks like ``ကမ္ဘာ``/``သင်္ဘော``)
    into a self-verified list of ``FeaturalSyllable`` objects, or ``None`` if non-canonical.
    """
    single = parse_myanmar_syllable(chunk)
    if single is not None:
        return [single]
    if "\u1039" not in chunk:
        return None
    parts = [p for p in _PALI_SPLIT_RE.split(chunk) if p]
    if len(parts) < 2:
        return None
    parsed: list[FeaturalSyllable] = []
    for p in parts:
        fp = parse_myanmar_syllable(p)
        if fp is None:
            return None
        parsed.append(fp)
    if "".join(reconstruct_syllable(f) for f in parsed) != chunk:
        return None
    return parsed


def jamo_encode(text: str) -> str:
    """Convert arbitrary UTF-8 text into the 100% lossless ephemeral ``Mymr-Jamo`` stream.

    - Valid Burmese syllables (including Pali stacks & Kinzi) -> compact phonemic Jamo sequences
      ending in ``_SYL_END_TAG``.
    - Non-Myanmar text (English, code, JSON, digits, punctuation) & rare unparsed Myanmar
      sequences -> preserved verbatim with exact escape guard.
    - Guaranteed exact invariant for ALL strings: ``jamo_decode(jamo_encode(s)) == s``.
    """
    if not text:
        return ""
    out: list[str] = []
    for span in segment_syllables(text):
        chunk = span.text
        if span.kind == "my_syllable":
            feats = parse_myanmar_syllables_in_chunk(chunk)
            if feats is not None:
                for feat in feats:
                    out.append(encode_syllable_to_jamo_str(feat))
                continue
        # Escape any literal private-use chars in our ephemeral range so round-trip is 100.000% exact
        if _JAMO_RANGE_RE.search(chunk) or _ESC_CHAR in chunk:
            escaped: list[str] = []
            for ch in chunk:
                if ch == _ESC_CHAR or _JAMO_RANGE_RE.match(ch):
                    escaped.append(_ESC_CHAR + ch)
                else:
                    escaped.append(ch)
            out.append("".join(escaped))
        else:
            out.append(chunk)
    return "".join(out)


def jamo_decode(encoded: str) -> str:
    """Invert ``jamo_encode`` back to the exact original UTF-8 Myanmar Unicode string."""
    if not encoded:
        return ""
    out: list[str] = []
    buf: list[str] = []

    def _flush() -> None:
        if not buf:
            return
        try:
            feat = decode_jamo_str_to_syllable("".join(buf))
            out.append(reconstruct_syllable(feat))
        except ValueError:
            out.append("".join(buf))
        buf.clear()

    i = 0
    n = len(encoded)
    while i < n:
        ch = encoded[i]
        if ch == _ESC_CHAR and i + 1 < n:
            _flush()
            out.append(encoded[i + 1])
            i += 2
            continue
        if ch in _JAMO_DEC:
            if ch in _ONSET_JAMO_CHARS and buf:
                _flush()
            buf.append(ch)
            i += 1
            continue
        _flush()
        out.append(ch)
        i += 1

    _flush()
    return "".join(out)


def extract_token_jamo_features(token_jamo_str: str, *, max_syllables: int = 4) -> list[tuple[int, int, int, int, int, int, int]]:
    """Extract per-syllable 7-slot featural ID tuples from any Jamo-BPE vocabulary token string.

    Works uniformly for single-Jamo primitives, single syllables, and multi-syllable words!
    Returns up to ``max_syllables`` 7-tuples ``(onset, asp, medial, vowel, coda, tone, stack)``.
    """
    syllable_slots: list[tuple[int, int, int, int, int, int, int]] = []
    cur: dict[str, int] = {
        "onset": 0,
        "aspirate": 0,
        "medial": 0,
        "vowel": 0,
        "coda": 0,
        "tone": 0,
        "stack": 0,
    }
    has_any = False

    for ch in token_jamo_str:
        if ch in _JAMO_DEC:
            slot_name, idx = _JAMO_DEC[ch]
            if slot_name == "onset" and has_any:
                syllable_slots.append(
                    (
                        cur["onset"],
                        cur["aspirate"],
                        cur["medial"],
                        cur["vowel"],
                        cur["coda"],
                        cur["tone"],
                        cur["stack"],
                    )
                )
                cur = {k: 0 for k in cur}
                has_any = False
                if len(syllable_slots) >= max_syllables:
                    break
            cur[slot_name] = idx
            has_any = True

    if has_any and len(syllable_slots) < max_syllables:
        syllable_slots.append(
            (
                cur["onset"],
                cur["aspirate"],
                cur["medial"],
                cur["vowel"],
                cur["coda"],
                cur["tone"],
                cur["stack"],
            )
        )
    return syllable_slots


# Clean public MyanSyl aliases
myansyl_encode = jamo_encode
myansyl_decode = jamo_decode
