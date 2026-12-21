"""Interchangeable local/Colab machine translation backends (M2M100 MIT & NLLB-200)."""

from __future__ import annotations

from typing import ClassVar, Protocol


class TranslatorBackend(Protocol):
    """Minimal protocol for Burmese <-> English translation backends."""

    @property
    def name(self) -> str: ...

    @property
    def license_id(self) -> str: ...

    def translate_batch(
        self,
        texts: list[str],
        src_lang: str = "my",
        tgt_lang: str = "en",
    ) -> list[str]: ...


def _resolve_device(device: str | None) -> str:
    import torch

    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


class M2M100Translator:
    """MIT-licensed ``facebook/m2m100_418M`` local/Colab translation backend."""

    def __init__(
        self,
        model_id: str = "facebook/m2m100_418M",
        device: str | None = None,
        max_new_tokens: int = 384,
        batch_size: int = 8,
    ) -> None:
        try:
            import torch
            from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Local translation requires optional dependencies. "
                "Install with: uv sync --extra translate"
            ) from exc

        self._model_id = model_id
        self._device = _resolve_device(device)
        self._max_new_tokens = max_new_tokens
        self._batch_size = batch_size

        dtype = torch.float16 if self._device.startswith("cuda") else torch.float32
        self._tokenizer = M2M100Tokenizer.from_pretrained(model_id)
        self._model = M2M100ForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype)
        if getattr(self._model, "generation_config", None) is not None:
            self._model.generation_config.max_length = None
        self._model.to(self._device)
        self._model.eval()

    @property
    def name(self) -> str:
        return f"m2m100 ({self._model_id}, {self._device})"

    @property
    def license_id(self) -> str:
        return "MIT"

    def translate_batch(
        self,
        texts: list[str],
        src_lang: str = "my",
        tgt_lang: str = "en",
    ) -> list[str]:
        import torch

        if not texts:
            return []

        self._tokenizer.src_lang = src_lang
        forced_bos_id = self._tokenizer.get_lang_id(tgt_lang)
        outputs: list[str] = []

        with torch.inference_mode():
            for i in range(0, len(texts), self._batch_size):
                batch = texts[i : i + self._batch_size]
                encoded = self._tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                ).to(self._device)
                generated = self._model.generate(
                    **encoded,
                    forced_bos_token_id=forced_bos_id,
                    max_new_tokens=self._max_new_tokens,
                    num_beams=2,
                )
                decoded = self._tokenizer.batch_decode(generated, skip_special_tokens=True)
                outputs.extend(s.strip() for s in decoded)
        return outputs


class NLLBTranslator:
    """Research baseline ``facebook/nllb-200-distilled-600M`` (CC-BY-NC-4.0) backend."""

    _LANG_MAP: ClassVar[dict[str, str]] = {
        "my": "mya_Mymr",
        "en": "eng_Latn",
    }

    def __init__(
        self,
        model_id: str = "facebook/nllb-200-distilled-600M",
        device: str | None = None,
        max_new_tokens: int = 384,
        batch_size: int = 8,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Local translation requires optional dependencies. "
                "Install with: uv sync --extra translate"
            ) from exc

        self._model_id = model_id
        self._device = _resolve_device(device)
        self._max_new_tokens = max_new_tokens
        self._batch_size = batch_size

        dtype = torch.float16 if self._device.startswith("cuda") else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(model_id)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=dtype)
        if getattr(self._model, "generation_config", None) is not None:
            self._model.generation_config.max_length = None
        self._model.to(self._device)
        self._model.eval()

    @property
    def name(self) -> str:
        return f"nllb ({self._model_id}, {self._device})"

    @property
    def license_id(self) -> str:
        return "CC-BY-NC-4.0"

    def translate_batch(
        self,
        texts: list[str],
        src_lang: str = "my",
        tgt_lang: str = "en",
    ) -> list[str]:
        import torch

        if not texts:
            return []

        src_code = self._LANG_MAP.get(src_lang, src_lang)
        tgt_code = self._LANG_MAP.get(tgt_lang, tgt_lang)
        self._tokenizer.src_lang = src_code
        forced_bos_id = self._tokenizer.convert_tokens_to_ids(tgt_code)
        outputs: list[str] = []

        with torch.inference_mode():
            for i in range(0, len(texts), self._batch_size):
                batch = texts[i : i + self._batch_size]
                encoded = self._tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                ).to(self._device)
                generated = self._model.generate(
                    **encoded,
                    forced_bos_token_id=forced_bos_id,
                    max_new_tokens=self._max_new_tokens,
                    num_beams=2,
                )
                decoded = self._tokenizer.batch_decode(generated, skip_special_tokens=True)
                outputs.extend(s.strip() for s in decoded)
        return outputs


def get_translator(name: str = "m2m100", device: str | None = None) -> TranslatorBackend:
    """Instantiate a local/Colab translator backend by shorthand name."""
    key = name.strip().lower()
    if key in ("m2m100", "facebook/m2m100_418m"):
        return M2M100Translator(device=device)
    if key in ("nllb", "nllb-200", "facebook/nllb-200-distilled-600m"):
        return NLLBTranslator(device=device)
    raise ValueError(f"Unknown translator backend '{name}'. Supported: m2m100, nllb.")
