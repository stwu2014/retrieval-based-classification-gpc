from .base import (
    QWEN3_QUERY_PREFIX,
    QWEN3_QUERY_PREFIX_TITLE_DESC,
    BaseEncoder,
    EncoderConfig,
    Kind,
    l2_normalize,
    pool,
)


def load_encoder(config: EncoderConfig) -> BaseEncoder:
    # Lazy import so importing the package (e.g. for EncoderConfig or pool) doesn't load torch.
    from .torch_backend import TorchEncoder

    return TorchEncoder(config)


__all__ = ["QWEN3_QUERY_PREFIX", "QWEN3_QUERY_PREFIX_TITLE_DESC", "BaseEncoder", "EncoderConfig", "Kind", "l2_normalize", "load_encoder", "pool"]
