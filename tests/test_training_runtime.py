"""RunPod runtime checks: CUDA + bf16 required, volume required, HF_TOKEN required (and never
stored), Hugging Face cache on the volume. The GPU is faked; no network calls."""

from __future__ import annotations

import random
import types

import pytest
import torch

from retrieval_based_classification.training import runtime


@pytest.fixture
def gpu(monkeypatch):
    """A fake bf16-capable GPU; tests flip ``bf16`` / ``present``."""
    fake = types.SimpleNamespace(present=True, bf16=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: fake.present)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: fake.bf16)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "NVIDIA H100 80GB HBM3")
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda *a: types.SimpleNamespace(total_memory=80 * 2**30))
    return fake


@pytest.fixture
def pod(tmp_path, monkeypatch, gpu):
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "vol" / ".cache" / "huggingface"))
    from huggingface_hub import constants

    # Like a pod with HF_HOME in its environment: huggingface_hub already uses the volume cache.
    monkeypatch.setattr(constants, "HF_HOME", str(tmp_path / "vol" / ".cache" / "huggingface"))
    (tmp_path / "vol").mkdir()
    return tmp_path / "vol"


def test_setup_on_a_good_pod(pod):
    rt = runtime.setup(pod, seed=3, verify_token=False, tf32=False)
    assert rt.device == torch.device("cuda") and rt.gpu.startswith("NVIDIA H100") and rt.gpu_memory_gb == 80
    assert rt.volume == pod and rt.hf_home == pod / ".cache" / "huggingface" and rt.hf_home.is_dir()
    assert rt.path("retrieval-based-classification", "data") == pod / "retrieval-based-classification" / "data"
    assert "hf_secret_value" not in repr(rt) and "hf_secret_value" not in rt.summary()
    assert "bf16" in rt.summary()


def test_refuses_without_gpu_or_bf16(pod, gpu):
    gpu.bf16 = False
    with pytest.raises(RuntimeError, match="bf16"):
        runtime.setup(pod, verify_token=False, tf32=False)
    gpu.present = False
    with pytest.raises(RuntimeError, match="no CUDA GPU"):
        runtime.setup(pod, verify_token=False, tf32=False)


def test_refuses_without_volume_or_token(pod, monkeypatch):
    with pytest.raises(RuntimeError, match="attach the network volume"):
        runtime.setup(pod / "missing", verify_token=False, tf32=False)
    monkeypatch.setenv("HF_TOKEN", "  ")
    with pytest.raises(RuntimeError, match="RUNPOD_SECRET_HF_TOKEN"):
        runtime.setup(pod, verify_token=False, tf32=False)


def test_hf_cache_defaults_to_the_volume(pod, monkeypatch):
    from huggingface_hub import constants

    monkeypatch.delenv("HF_HOME")
    monkeypatch.setattr(constants, "HF_HOME", str(pod / ".cache" / "huggingface"))  # imported after setup
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert runtime.use_volume_hf_cache(pod) == pod / ".cache" / "huggingface"


def test_warns_if_huggingface_hub_already_uses_another_cache(pod, monkeypatch):
    from huggingface_hub import constants

    monkeypatch.delenv("HF_HOME")
    monkeypatch.setattr(constants, "HF_HOME", "/root/.cache/huggingface")  # imported before setup
    with pytest.warns(UserWarning, match="imported before setup"):
        runtime.use_volume_hf_cache(pod)


def test_existing_hf_home_is_respected(pod, monkeypatch, tmp_path):
    from huggingface_hub import constants

    other = tmp_path / "elsewhere"
    monkeypatch.setenv("HF_HOME", str(other))
    monkeypatch.setattr(constants, "HF_HOME", str(other))
    assert runtime.use_volume_hf_cache(pod) == other


def test_token_check_wraps_hub_errors(pod, monkeypatch):
    import huggingface_hub

    class Rejecting:
        def __init__(self, token):
            assert token == "hf_secret_value"

        def whoami(self):
            raise ValueError("401")

    monkeypatch.setattr(huggingface_hub, "HfApi", Rejecting)
    with pytest.raises(RuntimeError, match="rejected"):
        runtime.verify_hf_token()


def test_seed_everything_is_reproducible():
    runtime.seed_everything(7)
    a = (random.random(), torch.rand(2))
    runtime.seed_everything(7)
    b = (random.random(), torch.rand(2))
    assert a[0] == b[0] and torch.equal(a[1], b[1])
