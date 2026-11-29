"""Trainable embedder / reranker: registry, memory checks, LoRA vs full, and that their
outputs equal the project's inference classes (TorchEncoder, QwenReranker) on the same
weights. Tiny random Qwen3 models with the real Qwen3 tokenizer (cached), on CPU."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from retrieval_based_classification.training import (
    LocalStorage,
    ModelConfig,
    TrainableEmbedder,
    TrainableReranker,
    build_model,
    check_fits,
    estimate_memory_gb,
    hub_id,
)
from retrieval_based_classification.training.checkpoints import (
    load_weights,
    save_weights,
)

transformers = pytest.importorskip("transformers")
TITLES = ["Herren Wandersocken aus Merinowolle", "USB-C cable 2m", "Papaya"]
PATHS = ["Apparel & Accessories > Clothing > Socks", "Electronics > Electronics Accessories > Cables",
         "Food, Beverages & Tobacco > Food Items > Fruits & Vegetables"]


def _tokenizer(kind):
    try:
        return transformers.AutoTokenizer.from_pretrained(hub_id(kind, "0.6B"))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


def _tiny(kind, path):
    tok = _tokenizer(kind)
    cfg = transformers.Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                   tie_word_embeddings=True, max_position_embeddings=1024)
    torch.manual_seed(0)
    model = (transformers.Qwen3Model if kind == "embedding" else transformers.Qwen3ForCausalLM)(cfg)
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def tiny_embedding(tmp_path_factory):
    return _tiny("embedding", tmp_path_factory.mktemp("emb"))


@pytest.fixture(scope="module")
def tiny_reranker(tmp_path_factory):
    return _tiny("reranker", tmp_path_factory.mktemp("rr"))


def test_all_six_models_and_config_rules():
    assert [hub_id(k, s) for k in ("embedding", "reranker") for s in ("0.6B", "4B", "8B")] == [
        "Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-8B",
        "Qwen/Qwen3-Reranker-0.6B", "Qwen/Qwen3-Reranker-4B", "Qwen/Qwen3-Reranker-8B"]
    with pytest.raises(ValueError):
        hub_id("embedding", "1.7B")
    assert ModelConfig("reranker", "8B").checkpoint == "Qwen/Qwen3-Reranker-8B"
    assert ModelConfig("embedding").length == 128 and ModelConfig("reranker").length == 512
    assert ModelConfig("embedding", "0.6B").weight_dtype == torch.float32      # as the earlier runs
    assert ModelConfig("reranker", "4B").weight_dtype == torch.bfloat16        # LoRA on a big base
    assert ModelConfig("reranker", "4B", "full").weight_dtype == torch.float32
    for bad in ({"method": "full", "base_dtype": "bf16"}, {"method": "lora", "freeze_embeddings": True},
                {"method": "qlora"}):
        with pytest.raises(ValueError):
            ModelConfig("reranker", **bad)


def test_memory_estimates_and_fit_checks():
    full = {s: estimate_memory_gb(ModelConfig("reranker", s, "full")) for s in ("0.6B", "4B", "8B")}
    lora = {s: estimate_memory_gb(ModelConfig("reranker", s, "lora")) for s in ("0.6B", "4B", "8B")}
    assert 8 < full["0.6B"] < 10 and 55 < full["4B"] < 65 and full["8B"] > 115
    assert lora["0.6B"] < 3 and lora["4B"] < 9 and lora["8B"] < 18
    with pytest.raises(RuntimeError, match="use method='lora'"):
        check_fits(ModelConfig("embedding", "8B", "full"), 80)
    with pytest.warns(UserWarning, match="raise grad_accum"):
        check_fits(ModelConfig("reranker", "4B", "full"), 80)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_fits(ModelConfig("reranker", "8B", "lora"), 48)
        check_fits(ModelConfig("embedding", "0.6B", "full"), 24)


def test_lora_embedder_matches_the_inference_encoder(tiny_embedding):
    from retrieval_based_classification.encoders import EncoderConfig, load_encoder

    m = build_model(ModelConfig("embedding", model=tiny_embedding, method="lora"), device="cpu")
    assert isinstance(m, TrainableEmbedder) and "trainable" in m.summary()
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    assert m.backbone.get_base_model().is_activation_checkpointing
    m.eval()
    with torch.no_grad():
        q, p = m.queries(TITLES), m.passages(PATHS)
    assert q.shape == (3, 32) and torch.allclose(q.norm(dim=1), torch.ones(3))
    enc = load_encoder(EncoderConfig(model=tiny_embedding, pooling="last", query_prefix=m.cfg.query_prefix,
                                     max_length=128, device="cpu"))
    # LoRA starts as a no-op, so these are the base model's vectors: same as eval-retrieval's.
    assert np.allclose(q.numpy(), enc.encode(TITLES, kind="query"), atol=1e-5)
    assert np.allclose(p.numpy(), enc.encode(PATHS, kind="passage"), atol=1e-5)

    m.train()
    (m.queries(TITLES) @ m.passages(PATHS).T).trace().backward()  # through gradient checkpointing
    assert all(p.grad is not None for n, p in m.named_parameters() if p.requires_grad and "lora_B" in n)


def test_full_reranker_matches_qwen_reranker_and_freezes_embeddings(tiny_reranker):
    from retrieval_based_classification.reranker import QwenReranker, RerankerConfig

    m = build_model(ModelConfig("reranker", model=tiny_reranker, method="full", freeze_embeddings=True),
                    device="cpu")
    assert isinstance(m, TrainableReranker)
    emb = m.backbone.get_input_embeddings().weight
    assert not emb.requires_grad and any(p.requires_grad for p in m.parameters())
    m.eval()
    with torch.no_grad():
        s = m.scores(TITLES, PATHS)
    ref = QwenReranker(RerankerConfig(model=tiny_reranker, device="cpu", dtype="fp32")).score(TITLES, PATHS)
    assert np.allclose(torch.sigmoid(s).numpy(), ref, atol=1e-5)  # same P(yes) as eval-rerank

    m.train()
    torch.nn.functional.binary_cross_entropy_with_logits(m.scores(TITLES, PATHS), torch.tensor([1.0, 0, 0])).backward()
    assert emb.grad is None
    assert m.backbone.model.layers[0].mlp.up_proj.weight.grad is not None


def test_lora_on_a_bf16_base_keeps_fp32_adapters(tiny_reranker):
    m = build_model(ModelConfig("reranker", model=tiny_reranker, base_dtype="bf16"), device="cpu")
    dtypes = {p.dtype for n, p in m.named_parameters() if "lora_" in n}
    base = {p.dtype for n, p in m.named_parameters() if "lora_" not in n}
    assert dtypes == {torch.float32} and base == {torch.bfloat16}


def test_checkpoint_weights_round_trip_through_the_wrapper(tiny_reranker, tmp_path):
    for method, files in [("lora", {"adapter_model.safetensors", "adapter_config.json", "README.md"}),
                          ("full", {"model.safetensors", "config.json", "generation_config.json"})]:
        a = build_model(ModelConfig("reranker", model=tiny_reranker, method=method, grad_checkpointing=False),
                        device="cpu")
        with torch.no_grad():  # move the trainable weights away from their init
            for p in a.parameters():
                if p.requires_grad:
                    p.add_(0.01 * torch.randn_like(p))
        save_weights(a, tmp_path / method, LocalStorage())
        assert {f.name for f in (tmp_path / method).iterdir()} == files  # LoRA: adapter only
        b = build_model(ModelConfig("reranker", model=tiny_reranker, method=method, grad_checkpointing=False),
                        device="cpu")
        load_weights(b, tmp_path / method)
        a.eval(), b.eval()
        with torch.no_grad():
            assert torch.allclose(a.scores(TITLES, PATHS), b.scores(TITLES, PATHS), atol=1e-6)
