"""Loaders for the Shopify/product-catalogue dataset."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl

from ...paths import CONFIGS_DIR, DATA_RAW
from ..base import DatasetConfig, download_dataset, read_dataset_csv

SHOPIFY_CONFIG = CONFIGS_DIR / "data" / "shopify.yaml"


def load_shopify_config(path: str | Path = SHOPIFY_CONFIG) -> DatasetConfig:
    return DatasetConfig.from_yaml(path)


def download_shopify(splits: Sequence[str] | None = None, out_dir: Path = DATA_RAW) -> dict[str, Path]:
    return download_dataset(load_shopify_config(), splits=splits, out_dir=out_dir)


def read_shopify_csv(split: str, out_dir: Path = DATA_RAW) -> pl.DataFrame:
    return read_dataset_csv(load_shopify_config(), split, out_dir)
