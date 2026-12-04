"""Read secrets from the environment or the project's .env file.

A real environment variable wins over .env, so a key exported in the shell (or set in
CI) overrides the file. Values are returned, not written into os.environ.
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
    if not path.exists():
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
