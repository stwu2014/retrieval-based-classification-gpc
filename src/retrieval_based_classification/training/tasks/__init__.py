"""Training tasks for ``training.loop``: data, loss and validation per model kind."""

from .embedder import EmbedTask, EmbedTaskConfig
from .reranker import RerankTask, RerankTaskConfig

__all__ = ["EmbedTask", "EmbedTaskConfig", "RerankTask", "RerankTaskConfig"]
