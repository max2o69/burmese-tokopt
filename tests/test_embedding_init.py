"""Unit tests for v2 embedding initialization, padding-row handling, and gradient masking."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


class _TinyTiedLM(torch.nn.Module):
    """Minimal tied-embedding causal LM mimicking Qwen3's hidden padding rows."""

    def __init__(self, vocab_rows: int, dim: int) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"tie_word_embeddings": True})()
        self.embed = torch.nn.Embedding(vocab_rows, dim)
        self.head = torch.nn.Linear(dim, vocab_rows, bias=False)
        self.head.weight = self.embed.weight

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embed

    def get_output_embeddings(self) -> torch.nn.Linear:
        return self.head

    def tie_weights(self) -> None:
        self.head.weight = self.embed.weight

    def resize_token_embeddings(self, new_num: int, pad_to_multiple_of: int | None = None) -> None:
        if pad_to_multiple_of:
            rem = new_num % pad_to_multiple_of
            if rem:
                new_num += pad_to_multiple_of - rem
        dim = self.embed.weight.shape[1]
        old_w = self.embed.weight.detach()
        new_emb = torch.nn.Embedding(new_num, dim)
        with torch.no_grad():
            copy_n = min(old_w.shape[0], new_num)
            new_emb.weight[:copy_n].copy_(old_w[:copy_n])
        self.embed = new_emb
        self.head = torch.nn.Linear(dim, new_num, bias=False)
        self.tie_weights()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(input_ids))


def test_grad_mask_freezes_original_and_padding_rows_while_updating_new_ids() -> None:
    from burmese_tokopt.embedding_init import register_new_token_grad_mask

    # Simulate Qwen3: 100 original tokens, 20 hidden padding rows, 30 new Burmese tokens -> 130 total
    model = _TinyTiedLM(vocab_rows=120, dim=16)
    model.resize_token_embeddings(130, pad_to_multiple_of=64)  # -> 192 rows

    emb_w = model.get_input_embeddings().weight
    orig_before = emb_w[:100].detach().clone()
    tail_before = emb_w[130:].detach().clone()
    new_before = emb_w[100:130].detach().clone()

    hook = register_new_token_grad_mask(emb_w, first_new_token_id=100, extended_vocab_size=130)
    opt = torch.optim.SGD([emb_w], lr=0.1)

    inp = torch.tensor([[5, 100, 115, 129, 42]])
    logits = model(inp)
    loss = logits.pow(2).mean()
    loss.backward()

    assert float(emb_w.grad[:100].abs().max().item()) == 0.0
    assert float(emb_w.grad[130:].abs().max().item()) == 0.0
    assert float(emb_w.grad[100:130].abs().max().item()) > 0.0

    opt.step()
    hook.remove()

    assert torch.equal(emb_w[:100], orig_before)
    assert torch.equal(emb_w[130:], tail_before)
    assert not torch.equal(emb_w[100:130], new_before)
    assert model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
