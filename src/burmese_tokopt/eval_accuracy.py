"""Deterministic QA accuracy scoring for the Burmese Minimal-Pair Challenge Set."""

from __future__ import annotations

import re
from dataclasses import dataclass

from burmese_tokopt.eval_challenge import ChallengeItem, expand_alias_header

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_BURMESE_DIGIT_TRANS = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")

# Item-specific acceptable answer specifications for transparent, auditable scoring.
# Each entry is a list of groups; ALL groups must have at least one regex match in the
# normalized prediction (after expanding any [Map: @1=...] alias back if the model emitted @1).
_ITEM_REQUIRED_GROUPS: dict[str, tuple[tuple[str, ...], ...]] = {
    # Negation & temporal polarity (strict!)
    "neg_01a": ((r"\byes\b", r"\bsigned\b", r"လက်မှတ်ထိုး"),),
    "neg_01b": ((r"\bno\b", r"\bdid not\b", r"\bdidn't\b", r"\bnot sign", r"မထိုး"),),
    "neg_02a": ((r"\bbefore\b", r"\bprior\b", r"မစားမီ"),),
    "neg_02b": ((r"\bafter\b", r"\bfollowing\b", r"စားပြီး"),),
    "neg_03a": ((r"\byes\b", r"\bsucceeded\b", r"\bsuccessful\b", r"အောင်မြင်"),),
    "neg_03b": ((r"\bno\b", r"\bdid not\b", r"\bfailed\b", r"\bnot succeed", r"\bunsuccessful\b", r"မအောင်မြင်"),),
    "neg_04a": ((r"\byes\b", r"\bwill attend\b", r"တက်ဖြစ်"),),
    "neg_04b": ((r"\bno\b", r"\bwill not\b", r"\bwon't\b", r"\bnot attend", r"မတက်"),),
    # Entity extraction (must match the true Burmese name or accurate English romanization —
    # catches hallucinations like "Mnangagwa", "Aung San Suu Kyi", "Kwon Jin", "Lithuania"!)
    "ent_01a": ((r"မောင်အောင်", r"\bmaung\s+aung\b"),),
    "ent_01b": ((r"ဒေါ်ခင်မာဝေ", r"\bkhin\s*mar\s*wai\b", r"\bkhin\s*ma\s*wai\b"),),
    "ent_02a": ((r"ဒေါက်တာစုစုလှိုင်", r"စုစုလှိုင်", r"\bsu\s+su\s+hlaing\b"),),
    "ent_02b": ((r"မန္တလေးတက္ကသိုလ်", r"\bmandalay\s+university\b", r"\buniversity\s+of\s+mandalay\b"),),
    "ent_03a": ((r"မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်", r"\bcentral\s+bank\s+of\s+myanmar\b"),),
    "ent_03b": ((r"ကျန်းမာရေးဝန်ကြီးဌာန", r"\bministry\s+of\s+health\b"),),
    # Digits, currency & direction (strict numeric magnitude!)
    "num_01a": ((r"(?<!\d)50,?000(?!\d)", r"50\s*thousand"),),
    "num_01b": ((r"(?<!\d)500,?000(?!\d)", r"500\s*thousand", r"5\s*lakh"),),
    "num_02a": ((r"(?<!\d)3\s*(?:သိန်း|lakh|lakhs|00,?000|00\s*thousand)", r"(?<!\d)300,?000(?!\d)"), (r"(?<!\d)5(?!\d)", r"\bfifth\b")),
    "num_02b": ((r"(?<!\d)30\s*(?:သိန်း|lakh|lakhs)", r"(?<!\d)3,?000,?000(?!\d)", r"3\s*million"), (r"(?<!\d)25(?!\d)",)),
    "num_03a": ((r"(?<!\d)12\.5(?!\d)",),),
    "num_03b": ((r"\bdecreas", r"\bdrop", r"\bdeclin", r"\bfell\b", r"\bfall\b", r"လျော့ကျ"), (r"(?<!\d)2\.5(?!\d)",)),
    # Diglossia register
    "reg_01a": ((r"\bstay\b.*\bhome\b", r"\bremain\b.*\bhome\b", r"\bat\s+home\b", r"အိမ်တွင်", r"အိမ်မှာ"),),
    "reg_01b": ((r"\bstay\b.*\bhome\b", r"\bremain\b.*\bhome\b", r"\bat\s+home\b", r"အိမ်မှာ", r"အိမ်တွင်"),),
    "reg_02a": ((r"\bwrit", r"ရေးသား", r"ရေးပြ"), (r"\bopinion\b", r"\bview\b", r"\bperspective\b", r"\bthought", r"အမြင်")),
    "reg_02b": ((r"\bwrit", r"ရေးပြ", r"ရေးသား"), (r"\bopinion\b", r"\bview\b", r"\bperspective\b", r"\bthought", r"အမြင်")),
    # Quotes & exact IDs
    "quo_01a": ((r"အရေးပေါ်ငွေလွှဲကန့်သတ်ချက်", r"emergency\s+(?:money\s+|fund\s+|remittance\s+)?transfer\s+(?:limit|restriction)"),),
    "quo_01b": ((r"support@example\.org",), (r"https://example\.org/docs",)),
    "quo_02a": ((r"ကုန်ပစ္စည်းများကို", r"\bmay\s*3\b", r"\b3\s*may\b", r"မေလ\s*3"),),
    "quo_02b": ((r"KBZ-9901",), (r"ဦးမင်းသန့်", r"\bmin\s+thant\b")),
    # Pali stacked
    "pal_01a": ((r"မန္တလေးတက္ကသိုလ်", r"\bmandalay\s+university\b", r"\buniversity\s+of\s+mandalay\b"),),
    "pal_01b": ((r"ရန်ကုန်မြို့", r"\byangon\b"),),
    # Kinship minimal pair
    "kin_01a": ((r"\bolder\s+brother\b", r"\belder\s+brother\b", r"အစ်ကို"),),
    "kin_01b": ((r"\byounger\s+brother\b", r"\blittle\s+brother\b", r"ညီလေး"),),
    # Code-switched
    "mix_01a": ((r"\bpytest\b",),),
    "mix_01b": ((r"\binternet\b", r"\bconnection\b", r"\bnetwork\b", r"အင်တာနက်"),),
    # Zawgyi & UTN #11 noise
    "zg_01a": ((r"\bprogress", r"\bgrow", r"\badvanc", r"\baccelerat", r"\btaken\s+off\b", r"\bdevelop", r"\bimprov", r"တိုးတက်"),),
    "zg_01b": ((r"\bthree\b", r"(?<!\d)3(?!\d)", r"သုံး"),),
    # Repeated entities
    "rep_01a": ((r"မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်", r"\bcentral\s+bank\s+of\s+myanmar\b"), (r"ရန်ကုန်", r"\byangon\b"), (r"မန္တလေး", r"\bmandalay\b")),
    "rep_01b": ((r"ရန်ကုန်လေဆိပ်", r"\byangon\s+airport\b"), (r"မန္တလေးလေဆိပ်", r"\bmandalay\s+airport\b")),
}

# Anti-match checks: prevent false positives when a model answers both sides or contradicts polarity
_ITEM_FORBIDDEN_PATTERNS: dict[str, tuple[str, ...]] = {
    "neg_01a": (r"\bno\b", r"\bdid not\b", r"\bdidn't\b", r"\bnot sign"),
    "neg_01b": (r"^\s*yes\b",),
    "neg_02a": (r"\bafter\b",),
    "neg_02b": (r"\bbefore\b",),
    "neg_03a": (r"\bno\b", r"\bfailed\b", r"\bnot succeed", r"\bunsuccessful\b"),
    "neg_03b": (r"^\s*yes\b",),
    "neg_04a": (r"\bno\b", r"\bwon't\b", r"\bwill not\b", r"\bnot attend"),
    "neg_04b": (r"^\s*yes\b",),
    "kin_01a": (r"\byounger\s+brother\b",),
    "kin_01b": (r"\bolder\s+brother\b", r"\belder\s+brother\b"),
    "zg_01a": (r"\bcome\s+to\s+an\s+end\b", r"\bstopped\b", r"\bended\b"),
}


@dataclass(frozen=True, slots=True)
class ScoredPrediction:
    """Single scored LLM QA prediction."""

    item_id: str
    category: str
    strategy: str
    correct: bool
    prediction: str
    resolved_prediction: str
    input_tokens: int
    output_tokens: int


def clean_prediction(raw_text: str) -> str:
    """Strip any ``<think>...</think>`` block and normalize Burmese digits to ASCII."""
    no_think = _THINK_BLOCK_RE.sub("", raw_text).strip()
    return no_think.translate(_BURMESE_DIGIT_TRANS)


def resolve_aliases_in_prediction(prediction: str, prompt_context: str) -> str:
    """If ``prompt_context`` carried a ``[Map: ...]`` header and model echoed ``@1``, expand it."""
    if not prompt_context.startswith("[Map: "):
        return prediction
    header_end = prompt_context.find("\n")
    if header_end == -1:
        return prediction
    header = prompt_context[: header_end + 1]
    return expand_alias_header(header + prediction)


def score_prediction(
    item: ChallengeItem,
    raw_prediction: str,
    *,
    prompt_context: str = "",
) -> tuple[bool, str]:
    """Score a single model response against deterministic item criteria.

    Returns ``(is_correct, resolved_prediction)``.
    """
    cleaned = clean_prediction(raw_prediction)
    resolved = resolve_aliases_in_prediction(cleaned, prompt_context)

    forbidden = _ITEM_FORBIDDEN_PATTERNS.get(item.id, ())
    for bad_pat in forbidden:
        if re.search(bad_pat, resolved, re.IGNORECASE):
            return False, resolved

    req_groups = _ITEM_REQUIRED_GROUPS.get(item.id)
    if req_groups is None:
        ok = item.expected_answer.lower() in resolved.lower()
        return ok, resolved

    for group in req_groups:
        if not any(re.search(pat, resolved, re.IGNORECASE) for pat in group):
            return False, resolved
    return True, resolved


def qa_eligible_items(items: list[ChallengeItem]) -> list[ChallengeItem]:
    """Return the 38 QA-evaluable items (excluding non-QA Shan/Mon guard fixtures)."""
    return [it for it in items if it.category != "cousin_script_guard"]
