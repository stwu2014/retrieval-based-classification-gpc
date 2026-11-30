"""Secrets from the environment or the project's ``.env`` file.

``load_env_file`` runs when the package is imported: keys in ``<project>/.env``
(``OPENAI_API_KEY``, ``HF_TOKEN``, ...) are copied into ``os.environ`` unless they are already
set, so a key exported in the shell or set as a RunPod secret wins over the file. Without a
``.env`` (e.g. on a pod: it's git-ignored) nothing happens.

Restored from the retired ``src/trash/env.py`` (``read_env_file`` / ``get_secret``), plus the
loading step: the notebooks and ``data.hf_data`` read ``os.environ`` directly.
"""

from __future__ import annotations

import os
from pathlib import Path

from .paths import PROJECT_ROOT

ENV_FILE = PROJECT_ROOT / ".env"


def read_env_file(path: str | Path = ENV_FILE) -> dict[str, str]:
    """Parse KEY=VALUE lines. Handles blank lines, # comments, an optional ``export``
    prefix, quoted values, and trailing `` # comments`` on unquoted values."""
    path = Path(path)
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        values[key] = value
    return values


def get_secret(name: str, env_file: str | Path = ENV_FILE) -> str | None:
    """``name`` from the environment, else from ``env_file``. None if unset or empty."""
    return os.environ.get(name) or read_env_file(env_file).get(name) or None


def load_env_file(path: str | Path = ENV_FILE, override: bool = False) -> list[str]:
    """Copy ``path``'s non-empty values into ``os.environ``; keys already set (and non-empty)
    are kept unless ``override``. Returns the keys it set (never their values)."""
    loaded = []
    for key, value in read_env_file(path).items():
        if value and (override or not os.environ.get(key)):
            os.environ[key] = value
            loaded.append(key)
    return loaded
