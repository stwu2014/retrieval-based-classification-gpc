"""Reading secrets from .env. Uses temp files only, never the project's real .env."""

from __future__ import annotations

import pytest

from retrieval_based_classification.env import get_secret, read_env_file
from retrieval_based_classification.negatives.openai_client import openai_api_key


def write(tmp_path, text: str):
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_read_env_file_formats(tmp_path):
    path = write(
        tmp_path,
        "# comment\n"
        "\n"
        "PLAIN=abc123\n"
        "export EXPORTED=xyz\n"
        'DOUBLE="has spaces # not a comment"\n'
        "SINGLE='quoted'\n"
        "INLINE=value # trailing comment\n"
        "  SPACED  =  padded  \n"
        "EMPTY=\n"
        "not a pair\n",
    )
    assert read_env_file(path) == {
        "PLAIN": "abc123",
        "EXPORTED": "xyz",
        "DOUBLE": "has spaces # not a comment",
        "SINGLE": "quoted",
        "INLINE": "value",
        "SPACED": "padded",
        "EMPTY": "",
    }


def test_missing_file_is_empty(tmp_path):
    assert read_env_file(tmp_path / "nope.env") == {}


def test_environment_wins_over_file(tmp_path, monkeypatch):
    path = write(tmp_path, "OPENAI_API_KEY=from-file\n")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert get_secret("OPENAI_API_KEY", path) == "from-file"
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    assert get_secret("OPENAI_API_KEY", path) == "from-env"


def test_openai_api_key_required(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert openai_api_key(write(tmp_path, "OPENAI_API_KEY=sk-test\n")) == "sk-test"
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY not set"):
        openai_api_key(write(tmp_path, "OPENAI_API_KEY=\n"))
