"""Unit tests for v3 Asymmetric Span-Boundary Distillation & qwen35 GGUF parity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from burmese_tokopt.span_distill import (
    align_teacher_student_spans,
    build_token_byte_lengths,
    build_vocab_partition_spec,
)
from burmese_tokopt.tokenizer_surgery import (
    QWEN35_PRETOKENIZER_REGEX,
    _str_to_bytelevel,
    extend_qwen_tokenizer,
    identify_myanmar_base_tokens,
)


def _build_mock_qwen3_tokenizer_file(tmp_path: Path) -> Path:
    """Create a realistic mini Qwen3 ByteLevel BPE tokenizer including 0xE1 0x80/0x81 prefixes."""
    tk = pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    alphabet = list(pre_tokenizers.ByteLevel.alphabet())
    vocab: dict[str, int] = {ch: idx for idx, ch in enumerate(alphabet)}
    merges: list[list[str]] = []

    def _add_merge(a: str, b: str) -> int:
        merged = a + b
        if merged not in vocab:
            vocab[merged] = len(vocab)
        merges.append([a, b])
        return vocab[merged]

    # Add space token ("Ġ" = 0x20) + common ASCII words
    b_e1 = _str_to_bytelevel("မ")[0]
    b_80 = _str_to_bytelevel("မ")[1]
    b_99 = _str_to_bytelevel("မ")[2]
    b_81 = _str_to_bytelevel("။")[1]
    # Dead partial Myanmar prefixes (like Qwen3's 24831 and 126180)
    _add_merge(b_e1, b_80)
    _add_merge(b_e1, b_81)
    # One complete base Myanmar char ('မ') like Qwen3's 146086
    _add_merge(b_e1 + b_80, b_99)

    qwen3_orig_regex = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[tuple(m) for m in merges]))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(tk.Regex(qwen3_orig_regex), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = tk.decoders.ByteLevel()
    tok.add_special_tokens(["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"])

    p = tmp_path / "base_qwen3_tok.json"
    p.write_text(tok.to_str(), encoding="utf-8")
    return p


def test_qwen35_regex_and_dead_prefix_identification(tmp_path: Path) -> None:
    tk = pytest.importorskip("tokenizers")
    base_path = _build_mock_qwen3_tokenizer_file(tmp_path)
    my_info = identify_myanmar_base_tokens(base_path)

    # Exactly 2 dead 2-byte prefixes (0xE1 0x80, 0xE1 0x81) and 1 valid base char ('မ')
    assert len(my_info["dead_prefix_ids"]) == 2
    assert len(my_info["valid_myanmar_base_ids"]) == 1
    assert len(my_info["all_myanmar_base_ids"]) == 3

    corpus = [
        "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ်သည် ၂၀၂၆ ခုနှစ်တွင် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။",
        "မန္တလေးတက္ကသိုလ်မှ ၎င်း၏ အတွေ့အကြုံများကို ရေးသားခဲ့၏။",
    ] * 15

    res = extend_qwen_tokenizer(
        base_path,
        corpus,
        mode="two_stage_superbpe",
        target_added_tokens=220,
        min_frequency=2,
    )
    ext_json = json.loads(res.tokenizer_json)
    assert ext_json["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] == QWEN35_PRETOKENIZER_REGEX

    # Verify ZERO dead prefixes across all 128 U+1000..U+107F codepoints
    ext_tok = tk.Tokenizer.from_str(res.tokenizer_json)
    dead_set = set(my_info["dead_prefix_ids"])
    for cp in range(0x1000, 0x1080):
        ids = ext_tok.encode(chr(cp), add_special_tokens=False).ids
        assert not (set(ids) & dead_set), f"Dead prefix leaked on U+{cp:04X}: {ids}"


def test_vocab_partition_spec_is_disjoint_and_exhaustive(tmp_path: Path) -> None:
    tk = pytest.importorskip("tokenizers")
    base_path = _build_mock_qwen3_tokenizer_file(tmp_path)
    corpus = [
        "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ် သည် ရန်ကုန်မြို့ တွင် ရှိသည်။",
        "မန္တလေးမြို့ နှင့် ရန်ကုန်မြို့ တို့သည် အရေးကြီးသော မြို့များဖြစ်သည်။",
    ] * 15
    res = extend_qwen_tokenizer(
        base_path, corpus, mode="two_stage_superbpe", target_added_tokens=240, min_frequency=2
    )
    ext_tok = tk.Tokenizer.from_str(res.tokenizer_json)
    spec = build_vocab_partition_spec(
        base_path.read_text(encoding="utf-8"),
        ext_tok,
        first_new_token_id=res.first_new_token_id,
        extended_vocab_size=res.extended_vocab_size,
    )

    keep_no_sp = set(range(spec.first_new_token_id)) - {spec.space_token_id} - set(spec.my_orig_ids)
    sp_fam = {spec.space_token_id} | set(spec.space_my_new_ids)
    ns_my = set(spec.valid_my_base_ids) | set(spec.nospace_my_new_ids)
    dead = set(spec.dead_prefix_ids)

    # Disjointness
    assert not (keep_no_sp & sp_fam)
    assert not (keep_no_sp & ns_my)
    assert not (keep_no_sp & dead)
    assert not (sp_fam & ns_my)
    assert not (sp_fam & dead)
    assert not (ns_my & dead)

    # Exhaustiveness over Student [0..extended_vocab_size-1]
    student_union = keep_no_sp | sp_fam | ns_my | dead
    assert student_union == set(range(spec.extended_vocab_size))
    # Exhaustiveness over Teacher [0..first_new_token_id-1]
    teacher_union = keep_no_sp | {spec.space_token_id} | set(spec.my_orig_ids)
    assert teacher_union == set(range(spec.first_new_token_id))
    # Should have learned at least one space-prefixed Burmese token & non-space tokens
    assert len(spec.space_my_new_ids) > 0
    assert len(spec.nospace_my_new_ids) > 0


def test_exact_utf8_byte_offset_span_alignment(tmp_path: Path) -> None:
    tk = pytest.importorskip("tokenizers")
    base_path = _build_mock_qwen3_tokenizer_file(tmp_path)
    corpus = [
        "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ် သည် ၂၀၂၆ ခုနှစ်တွင် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။",
        "မန္တလေးတက္ကသိုလ် တွင် ကျင်းပသော ညီလာခံ ၌ ၎င်း၏ အမြင်ကို တင်ပြခဲ့၏။",
    ] * 15
    res = extend_qwen_tokenizer(
        base_path, corpus, mode="two_stage_superbpe", target_added_tokens=240, min_frequency=2
    )
    base_tok = tk.Tokenizer.from_file(str(base_path))
    ext_tok = tk.Tokenizer.from_str(res.tokenizer_json)

    sample = (
        "<|im_start|>user\nမြန်မာနိုင်ငံတော်ဗဟိုဘဏ် ၂၀၂၆ ခုနှစ် အကြောင်း ရှင်းပြပါ။<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nLet's check မန္တလေးတက္ကသိုလ်.\n</think>\n"
        "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ် သည် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့၏။<|im_end|>"
    )
    al = align_teacher_student_spans(sample, base_tok, ext_tok)
    assert al.total_bytes == len(sample.encode("utf-8"))
    assert al.aligned_hid_count == len(al.student_ids)
    assert al.aligned_pred_count == len(al.student_ids) - 1

    # Verify byte-exact surface equality for EVERY aligned span!
    t_lens = build_token_byte_lengths(base_tok)
    s_lens = build_token_byte_lengths(ext_tok)
    for j in range(1, len(al.student_ids)):
        a, b = al.span_start[j], al.span_end[j]
        assert 1 <= a <= b < len(al.teacher_ids)
        t_bytes = sum(t_lens[tid] for tid in al.teacher_ids[a : b + 1])
        s_bytes = s_lens[al.student_ids[j]]
        assert t_bytes == s_bytes
        t_txt = base_tok.decode(al.teacher_ids[a : b + 1], skip_special_tokens=False)
        s_txt = ext_tok.decode([al.student_ids[j]], skip_special_tokens=False)
        assert t_txt == s_txt

    # Verify doc-aware CE start index aligns cleanly to assistant response start and disable flag
    asst_marker = "<|im_start|>assistant\n"
    asst_char = sample.index(asst_marker) + len(asst_marker)
    al_chat = align_teacher_student_spans(sample, base_tok, ext_tok, ce_start_char=asst_char)
    assert 1 < al_chat.ce_start_idx < len(al_chat.student_ids)
    # The token at ce_start_idx should be "<think>" (or start of assistant content)
    assert ext_tok.decode([al_chat.student_ids[al_chat.ce_start_idx]], skip_special_tokens=False).startswith("<think>")
    # Pure EN doc disables CE completely
    al_en = align_teacher_student_spans("Hello world from Yangon.", base_tok, ext_tok, enable_ce=False)
    assert al_en.ce_start_idx == -1


def test_compact_surgery_cai_and_distill_step_with_torch(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from torch import nn
    tk = pytest.importorskip("tokenizers")

    from burmese_tokopt.span_distill import (
        PartitionIndexCache,
        compute_norm_restored_inits,
        compute_span_distillation_step,
        install_compact_vocab_surgery,
        materialize_standard_hf_model,
        run_cai_initialization,
        teacher_forward_context,
    )

    base_path = _build_mock_qwen3_tokenizer_file(tmp_path)
    corpus = [
        "မြန်မာနိုင်ငံတော်ဗဟိုဘဏ် သည် ၂၀၂၆ ခုနှစ်တွင် ညွှန်ကြားချက်အသစ် ထုတ်ပြန်ခဲ့သည်။",
        "Hello world! မန္တလေးတက္ကသိုလ် ၌ ၎င်း၏ အမြင်ကို တင်ပြခဲ့၏။",
    ] * 15
    res = extend_qwen_tokenizer(
        base_path, corpus, mode="two_stage_superbpe", target_added_tokens=200, min_frequency=2
    )
    base_tok = tk.Tokenizer.from_file(str(base_path))
    ext_tok = tk.Tokenizer.from_str(res.tokenizer_json)
    spec = build_vocab_partition_spec(
        base_path.read_text(encoding="utf-8"),
        ext_tok,
        first_new_token_id=res.first_new_token_id,
        extended_vocab_size=res.extended_vocab_size,
    )

    # Minimal 4-layer causal LM matching Qwen3ForCausalLM interface
    class _MiniLayer(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.lin = nn.Linear(d, d, bias=False)

        def forward(self, x: Any) -> Any:
            return x + 0.1 * torch.tanh(self.lin(x))

    class _MiniBackbone(nn.Module):
        def __init__(self, v: int, d: int) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(v, d)
            self.layers = nn.ModuleList([_MiniLayer(d) for _ in range(4)])

        def forward(self, input_ids: Any, attention_mask: Any = None, use_cache: bool = False, return_dict: bool = True) -> Any:
            x = self.embed_tokens(input_ids)
            for layer in self.layers:
                x = layer(x)
            return type("Out", (), {"last_hidden_state": x})()

    class _MiniCausalLM(nn.Module):
        def __init__(self, v: int, d: int) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"vocab_size": v, "tie_word_embeddings": True})()
            self.model = _MiniBackbone(v, d)
            self.lm_head = nn.Linear(d, v, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight

        def get_input_embeddings(self) -> Any:
            return self.model.embed_tokens

        def set_input_embeddings(self, mod: Any) -> None:
            self.model.embed_tokens = mod

        def get_output_embeddings(self) -> Any:
            return self.lm_head

        def set_output_embeddings(self, mod: Any) -> None:
            self.lm_head = mod

        def forward(self, input_ids: Any) -> Any:
            h = self.model(input_ids).last_hidden_state
            return self.lm_head(h)

    torch.manual_seed(0)
    d = 32
    mdl = _MiniCausalLM(res.first_new_token_id + 16, d)
    orig_base_snap = mdl.get_input_embeddings().weight[: res.first_new_token_id].detach().clone()

    # Exact teacher reference logits before surgery
    test_t_ids = torch.tensor([[10, 20, 30, 40]])
    with torch.no_grad():
        ref_t_logits = mdl(test_t_ids)[:, :, : res.first_new_token_id].clone()

    e_in, w_out, avg_subs = compute_norm_restored_inits(
        orig_base_snap,
        base_tok,
        ext_tok,
        first_new_token_id=res.first_new_token_id,
        extended_vocab_size=res.extended_vocab_size,
    )
    assert avg_subs > 1.0
    handles = install_compact_vocab_surgery(mdl, spec=spec, e_in_init=e_in, w_out_init=w_out, tied=False)
    idx_cache = PartitionIndexCache(spec, device=torch.device("cpu"))

    # Teacher context must be 100% bit-identical to original model!
    with teacher_forward_context(mdl, handles):
        t_logits_check = mdl(test_t_ids)
    assert torch.allclose(ref_t_logits, t_logits_check, atol=1e-6)

    als = [align_teacher_student_spans(c, base_tok, ext_tok) for c in corpus[:4]]
    cai_stats = run_cai_initialization(
        mdl, handles, als, idx_cache, steps=15, batch_size=64, teacher_batch_size=2, pad_id=0
    )
    assert cai_stats["cai_boundaries"] > 0
    assert cai_stats["cai_final_loss"] <= cai_stats["cai_init_loss"]

    # Freeze backbone, train compact slices for 2 steps
    for p in mdl.parameters():
        p.requires_grad = False
    handles["input_module"].delta_in.requires_grad = True
    handles["output_module"].delta_out_new.requires_grad = True
    handles["output_module"].delta_out_base.requires_grad = True

    opt = torch.optim.AdamW(
        [
            handles["input_module"].delta_in,
            handles["output_module"].delta_out_new,
            handles["output_module"].delta_out_base,
        ],
        lr=1e-2,
    )
    for _ in range(2):
        opt.zero_grad()
        loss, metrics = compute_span_distillation_step(
            mdl,
            handles,
            als[:2],
            idx_cache,
            lambda_hid=1.0,
            hid_layer_weights=(1.0, 1.0, 0.2),
            topk_keep=16,
            factorized_xkl=True,
            within_family_weight=0.75,
            within_family_smooth=0.02,
            ce_weight=0.10,
            use_doc_ce_mask=True,
            pad_id=0,
        )
        assert torch.isfinite(loss)
        assert metrics["l_xkl"] >= 0.0
        assert metrics["l_wf"] >= 0.0
        loss.backward()
        opt.step()

    # Teacher mode STILL 100% bit-identical after training steps!
    with teacher_forward_context(mdl, handles):
        t_logits_after = mdl(test_t_ids)
    assert torch.allclose(ref_t_logits, t_logits_after, atol=1e-6)

    # Materialize standard HF model and verify 100% identical Student logits!
    test_s_ids = torch.tensor([als[0].student_ids[:8]])
    with torch.no_grad():
        compact_logits = mdl(test_s_ids)
    std_mdl = materialize_standard_hf_model(mdl, handles, spec=spec, pad_to_multiple_of=64)
    assert std_mdl.config.tie_word_embeddings is False
    with torch.no_grad():
        std_logits = std_mdl(test_s_ids)[:, :, : spec.extended_vocab_size]
    assert torch.allclose(compact_logits, std_logits, atol=1e-5, rtol=1e-5)
