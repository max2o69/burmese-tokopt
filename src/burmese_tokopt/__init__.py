"""burmese-tokopt: Burmese token-efficiency toolkit & cross-frontier benchmark for LLMs."""

from burmese_tokopt.alias import AliasResult, compress_aliases, decode_aliases
from burmese_tokopt.dropin import (
    CompHangulEmbedding,
    ControlledArmTokenizer,
    MymrJamoMode,
    apply_gemma4_zero_resize_surgery,
    jamo_decode,
    jamo_encode,
    load_mymr_jamo_tokenizer,
    train_mymr_jamo_tokenizer,
)
from burmese_tokopt.eval_accuracy import ScoredPrediction, qa_eligible_items, score_prediction
from burmese_tokopt.normalize import (
    LosslessMode,
    NormalizeConfig,
    NormalizeResult,
    detect_zawgyi_probability,
    normalize_text,
)
from burmese_tokopt.romanize import romanize_burmese
from burmese_tokopt.router import CandidateReport, RouterResult, route_compression
from burmese_tokopt.selective import SelectiveResult, selective_translate
from burmese_tokopt.spans import ProtectedSpan, SpanProtectConfig, detect_protected_spans
from burmese_tokopt.structured import (
    IndexedSpan,
    OutputSavingsReport,
    StructuredPrompt,
    build_indexed_prompt,
    build_span_index,
    measure_output_savings,
    reconstruct_structured_output,
)
from burmese_tokopt.sylbreak import SyllableSpan, count_burmese_syllables, segment_syllables
from burmese_tokopt.tokenizers import (
    TokenizerBackend,
    TokenStats,
    get_tokenizer,
    inspect_text,
)
from burmese_tokopt.translators import (
    M2M100Translator,
    NLLBTranslator,
    TranslatorBackend,
    get_translator,
)

__version__ = "0.3.0"

__all__ = [
    "AliasResult",
    "CandidateReport",
    "CompHangulEmbedding",
    "ControlledArmTokenizer",
    "IndexedSpan",
    "LosslessMode",
    "M2M100Translator",
    "MymrJamoMode",
    "NLLBTranslator",
    "NormalizeConfig",
    "NormalizeResult",
    "OutputSavingsReport",
    "ProtectedSpan",
    "RouterResult",
    "ScoredPrediction",
    "SelectiveResult",
    "SpanProtectConfig",
    "StructuredPrompt",
    "SyllableSpan",
    "TokenStats",
    "TokenizerBackend",
    "TranslatorBackend",
    "__version__",
    "apply_gemma4_zero_resize_surgery",
    "build_indexed_prompt",
    "build_span_index",
    "compress_aliases",
    "count_burmese_syllables",
    "decode_aliases",
    "detect_protected_spans",
    "detect_zawgyi_probability",
    "get_tokenizer",
    "get_translator",
    "inspect_text",
    "jamo_decode",
    "jamo_encode",
    "load_mymr_jamo_tokenizer",
    "measure_output_savings",
    "normalize_text",
    "qa_eligible_items",
    "reconstruct_structured_output",
    "romanize_burmese",
    "route_compression",
    "score_prediction",
    "segment_syllables",
    "selective_translate",
    "train_mymr_jamo_tokenizer",
]
