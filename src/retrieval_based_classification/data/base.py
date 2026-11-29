"""Dataset download and preparation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import yaml

from ..paths import DATA_RAW


@dataclass(frozen=True)
class DatasetConfig:
    """A Hugging Face dataset to pull into data/raw/. Loaded from configs/data/*.yaml."""

    repo: str
    splits: tuple[str, ...]
    columns: tuple[str, ...]
    list_columns: tuple[str, ...] = ()
    file_pattern: str = "data/{split}-*.parquet"
    output_name: str = "{split}.csv"

    def __post_init__(self):
        missing = set(self.list_columns) - set(self.columns)
        if missing:
            raise ValueError(f"list_columns not in columns: {sorted(missing)}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> DatasetConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        # YAML gives lists; store tuples so the frozen config is fully immutable.
        for key in ("splits", "columns", "list_columns"):
            if key in raw:
                raw[key] = tuple(raw[key])
        return cls(**raw)  # unknown keys raise TypeError, which catches typos

    def parquet_url(self, split: str) -> str:
        return f"hf://datasets/{self.repo}/{self.file_pattern.format(split=split)}"

    def csv_path(self, split: str, out_dir: Path = DATA_RAW) -> Path:
        return out_dir / self.output_name.format(split=split)


def encode_list_columns(df: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    """CSV can't hold list columns; store them as JSON arrays (see ``read_dataset_csv``)."""
    return df.with_columns(
        pl.col(c).map_elements(
            lambda xs: json.dumps(list(xs), ensure_ascii=False),
            return_dtype=pl.String,
        )
        for c in columns
    )


def download_dataset(
    cfg: DatasetConfig,
    splits: Sequence[str] | None = None,
    out_dir: Path = DATA_RAW,
) -> dict[str, Path]:
    """Download the configured columns of each split and save them as CSV.

    Reads the parquet files straight from the Hub and selects columns before collecting,
    so only those columns are fetched (e.g. images are never downloaded).
    """
    splits = tuple(splits) if splits else cfg.splits
    unknown = set(splits) - set(cfg.splits)
    if unknown:
        raise ValueError(f"unknown split(s) {sorted(unknown)}, expected one of {cfg.splits}")

    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for split in splits:
        df = pl.scan_parquet(cfg.parquet_url(split)).select(cfg.columns).collect()

        df = encode_list_columns(df, cfg.list_columns)
        path = cfg.csv_path(split, out_dir)
        df.write_csv(path)  # fields with commas, quotes, or newlines get quoted
        written[split] = path

    return written


def read_dataset_csv(cfg: DatasetConfig, split: str, out_dir: Path = DATA_RAW) -> pl.DataFrame:
    """Load a saved split, decoding JSON list columns back into list[str]."""
    df = pl.read_csv(cfg.csv_path(split, out_dir))
    return df.with_columns(
        pl.col(c).str.json_decode(pl.List(pl.String)) for c in cfg.list_columns
    )
