import torch

from advanced_ai.model.transformer import GPTConfig, TransformerLanguageModel


def test_forward_loss_and_logits() -> None:
    config = GPTConfig(
        vocab_size=128,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=64,
        intermediate_size=128,
        dropout=0.0,
    )
    model = TransformerLanguageModel(config)
    input_ids = torch.randint(0, 128, (2, 16))
    labels = torch.randint(0, 128, (2, 16))
    output = model(input_ids=input_ids, labels=labels)

    assert output["logits"].shape == (2, 16, 128)
    assert output["loss"].shape == ()
    assert torch.isfinite(output["loss"])


def test_grouped_query_attention() -> None:
    config = GPTConfig(
        vocab_size=64,
        block_size=16,
        n_layer=1,
        n_head=8,
        n_kv_head=2,
        n_embd=64,
        intermediate_size=128,
    )
    model = TransformerLanguageModel(config)
    input_ids = torch.randint(0, 64, (1, 8))
    output = model(input_ids=input_ids)
    assert output["logits"].shape == (1, 8, 64)


def test_generation_is_capped_by_context() -> None:
    config = GPTConfig(
        vocab_size=32,
        block_size=8,
        n_layer=1,
        n_head=2,
        n_kv_head=1,
        n_embd=32,
        intermediate_size=64,
    )
    model = TransformerLanguageModel(config).eval()
    output = model.generate(
        torch.tensor([[1, 2, 3]]),
        max_new_tokens=5,
        temperature=0.8,
        top_k=10,
        top_p=0.95,
    )
    assert output.shape == (1, 8)
