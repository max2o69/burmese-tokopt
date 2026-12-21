"""Exploratory deterministic Burmese-to-ASCII phonemic Romanizer ("Burglish" baseline).

NOTE: Plain ASCII Romanization drops Burmese tonal distinctions and merges homophones, so
it is strictly an exploratory, lossy baseline for research benchmarking (Token Savings vs.
Accuracy)—not a lossless codec.
"""

from __future__ import annotations

from burmese_tokopt.sylbreak import segment_syllables

_CONSONANTS: dict[str, str] = {
    "က": "k",
    "ခ": "kh",
    "ဂ": "g",
    "ဃ": "g",
    "င": "ng",
    "စ": "s",
    "ဆ": "hs",
    "ဇ": "z",
    "ဈ": "z",
    "ဉ": "ny",
    "ည": "ny",
    "ဋ": "t",
    "ဌ": "ht",
    "ဍ": "d",
    "ဎ": "d",
    "ဏ": "n",
    "တ": "t",
    "ထ": "ht",
    "ဒ": "d",
    "ဓ": "d",
    "န": "n",
    "ပ": "p",
    "ဖ": "ph",
    "ဗ": "b",
    "ဘ": "b",
    "မ": "m",
    "ယ": "y",
    "ရ": "y",
    "လ": "l",
    "ဝ": "w",
    "သ": "th",
    "ဟ": "h",
    "ဠ": "l",
    "အ": "a",
}

_INDEP_SYLLABLES: dict[str, str] = {
    "ဣ": "i",
    "ဤ": "i",
    "ဥ": "u",
    "ဦ": "u",
    "ဧ": "e",
    "ဩ": "aw",
    "ဪ": "aw",
    "၌": "hnaik",
    "၍": "ywe",
    "၎": "lagaung",
    "၏": "i",
}

# Common whole-syllable / particle readings for natural Burglish readability
_SPECIAL_SYLLABLES: dict[str, str] = {
    "သည်": "the",
    "နှင့်": "hnint",
    "တွင်": "twin",
    "၍": "ywe",
    "၌": "hnaik",
    "၏": "i",
    "၎င်း": "lagaung",
    "မြန်": "myan",
    "မာ": "mar",
    "နိုင်": "naing",
    "ငံ": "ngan",
    "မြို့": "myo",
    "ကျေး": "kyay",
    "ဇူး": "zu",
    "တယ်": "tal",
    "ပါ": "par",
    "မင်္ဂ": "minga",
    "မန္တ": "manda",
    "တက္က": "tekka",
    "သိုလ်": "tho",
    "ဖြစ်": "phyit",
    "ကြောင်း": "kyaung",
    "အတွက်": "atwet",
    "များ": "myar",
    "ကို": "ko",
    "မှ": "hma",
    "သို့": "tho",
    "သွား": "thwar",
    "ခဲ့": "khe",
}

_BURMESE_DIGIT_TRANS = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")


def _romanize_syllable(syl: str) -> str:
    """Convert a single Burmese orthographic syllable to approximate plain ASCII."""
    if syl in _SPECIAL_SYLLABLES:
        return _SPECIAL_SYLLABLES[syl]
    if len(syl) == 1 and syl in _INDEP_SYLLABLES:
        return _INDEP_SYLLABLES[syl]

    # Strip tone marks (visarga U+1038, dot below U+1037) for plain ASCII baseline
    core = syl.replace("\u1038", "").replace("\u1037", "")
    if not core:
        return ""

    # Detect coda consonant + asat (e.g., န်, င်, က်, တ်, ပ်, မ်, ယ်)
    coda = ""
    if len(core) >= 3 and core[-1] == "\u103a" and core[-2] in _CONSONANTS:
        coda = core[-2]
        core = core[:-2]

    # Extract onset consonant
    onset_char = core[0]
    if onset_char in _INDEP_SYLLABLES:
        onset = _INDEP_SYLLABLES[onset_char]
        rest = core[1:]
    else:
        onset = _CONSONANTS.get(onset_char, "")
        rest = core[1:]

    # Extract medials (ya U+103B, ra U+103C, wa U+103D, ha U+103E)
    medial = ""
    has_ha = "\u103e" in rest
    has_ya_ra = ("\u103b" in rest) or ("\u103c" in rest)
    has_wa = "\u103d" in rest
    if has_ha and onset in ("m", "n", "ng", "ny", "l", "w", "y"):
        onset = "h" + onset
    if has_ya_ra:
        # Palatalized k/kh/g + ya/ra -> ky/chy/gy; p/ph/b/m -> py/phy/by/my
        medial += "y"
    if has_wa:
        medial += "w"

    # Extract vowel signs & anusvara
    has_e = "\u1031" in rest
    has_aa = ("\u102c" in rest) or ("\u102b" in rest)
    has_i = "\u102d" in rest
    has_ii = "\u102e" in rest
    has_u = "\u102f" in rest
    has_uu = "\u1030" in rest
    has_ai = "\u1032" in rest
    has_an = "\u1036" in rest

    # Rhyme mapping
    if coda:
        if has_e and has_aa:
            rhyme = "aung" if coda == "င" else "auk"
        elif has_i and has_u:
            if coda in ("င", "န", "မ"):
                rhyme = "aing" if coda == "င" else "o"
            elif coda == "က":
                rhyme = "aik"
            else:
                rhyme = "o"
        elif has_i:
            rhyme = "ein" if coda in ("န", "မ", "င") else "eik"
        elif has_u:
            rhyme = "on" if coda in ("န", "မ", "င") else "ok"
        elif coda == "ယ":
            rhyme = "al"
        elif coda == "င":
            rhyme = "in"
        elif coda == "က":
            rhyme = "et"
        elif coda in ("န", "မ", "ဉ"):
            rhyme = "an"
        elif coda in ("တ", "ပ", "စ"):
            rhyme = "at"
        else:
            rhyme = "a" + _CONSONANTS.get(coda, "")
    elif has_an:
        rhyme = "on" if has_u else "an"
    elif has_e and has_aa:
        rhyme = "aw"
    elif has_i and has_u:
        rhyme = "o"
    elif has_e:
        rhyme = "ay"
    elif has_ai:
        rhyme = "e"
    elif has_ii or has_i:
        rhyme = "i"
    elif has_uu or has_u:
        rhyme = "u"
    elif has_aa:
        rhyme = "a"
    else:
        rhyme = "a" if onset != "a" else ""

    if onset == "a" and rhyme:
        return medial + rhyme
    return onset + medial + rhyme


def romanize_burmese(text: str) -> str:
    """Convert Burmese text into an approximate plain-ASCII Burglish baseline."""
    if not text:
        return ""

    spans = segment_syllables(text)
    out: list[str] = []
    prev_was_burmese = False

    for sp in spans:
        if sp.kind == "my_syllable":
            rom = _romanize_syllable(sp.text)
            if prev_was_burmese and rom:
                out.append(" ")
            out.append(rom)
            prev_was_burmese = True
        elif sp.kind == "my_digit":
            if prev_was_burmese:
                out.append(" ")
            out.append(sp.text.translate(_BURMESE_DIGIT_TRANS))
            prev_was_burmese = False
        elif sp.kind == "my_punct":
            out.append(", " if sp.text == "၊" else ". ")
            prev_was_burmese = False
        else:
            out.append(sp.text)
            prev_was_burmese = False

    # Tidy spacing around converted Burmese punctuation
    result = "".join(out)
    return result.replace(" . ", ". ").replace(" , ", ", ").strip() if text.strip() == text else result
