"""Secrets from .env. Uses temp files only, never the project's real .env."""

from __future__ import annotations

import os

from retrieval_based_classification.env import get_secret, load_env_file, read_env_file


def write(tmp_path, text: str):
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_read_env_file_formats(tmp_path):
    path = write(
        tmp_path,
        "# comment\n\nPLAIN=abc123\nexport EXPORTED=xyz\n"
        'DOUBLE="has spaces # not a comment"\n'
        "SINGLE='quoted'\nINLINE=value # trailing comment\n  SPACED  =  padded  \nEMPTY=\nnot a pair\n",
    )
    assert read_env_file(path) == {"PLAIN": "abc123", "EXPORTED": "xyz", "DOUBLE": "has spaces # not a comment",
                                   "SINGLE": "quoted", "INLINE": "value", "SPACED": "padded", "EMPTY": ""}


def test_missing_file_is_empty(tmp_path):
    assert read_env_file(tmp_path / "nope.env") == {}
    assert load_env_file(tmp_path / "nope.env") == []


def test_environment_wins_over_file(tmp_path, monkeypatch):
    path = write(tmp_path, "RBC_TEST_KEY=from-file\n")
    monkeypatch.delenv("RBC_TEST_KEY", raising=False)
    assert get_secret("RBC_TEST_KEY", path) == "from-file"
    monkeypatch.setenv("RBC_TEST_KEY", "from-env")
    assert get_secret("RBC_TEST_KEY", path) == "from-env"


def test_load_env_file_sets_only_missing_keys(tmp_path, monkeypatch):
    path = write(tmp_path, "RBC_A=file-a\nRBC_B=file-b\nRBC_EMPTY=\n")
    monkeypatch.delenv("RBC_A", raising=False)
    monkeypatch.setenv("RBC_B", "shell-b")
    monkeypatch.delenv("RBC_EMPTY", raising=False)
    assert load_env_file(path) == ["RBC_A"]
    assert (os.environ["RBC_A"], os.environ["RBC_B"]) == ("file-a", "shell-b")   # the shell's value wins
    assert "RBC_EMPTY" not in os.environ                                          # empty values aren't set
    assert load_env_file(path, override=True) == ["RBC_A", "RBC_B"]
    assert os.environ["RBC_B"] == "file-b"
