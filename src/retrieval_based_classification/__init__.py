"""Retrieval-based classification of Shopify products into the Google Product Taxonomy.

Importing the package loads the project's ``.env`` into the environment (keys already set
win; see ``env``)."""

from .env import load_env_file as _load_env_file

try:
    _load_env_file()
except OSError:  # an unreadable .env must not break imports
    pass
