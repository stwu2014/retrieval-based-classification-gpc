"""Dataset download and preparation. Dataset-specific loaders live in subpackages (e.g. ``data.shopify``)."""

from .base import DatasetConfig, download_dataset, read_dataset_csv
from .shopify import (
    SHOPIFY_CONFIG,
    download_shopify,
    load_shopify_config,
    read_shopify_csv,
)

__all__ = [
    "SHOPIFY_CONFIG",
    "DatasetConfig",
    "download_dataset",
    "download_shopify",
    "load_shopify_config",
    "read_dataset_csv",
    "read_shopify_csv",
]
