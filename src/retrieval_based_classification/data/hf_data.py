"""Upload / download the project's generated datasets to a private Hugging Face dataset repo.

The LLM outputs (hard negatives, translations) cost money to recreate, so they're
kept in one private repo that any machine (e.g. a RunPod pod for fine-tuning) can pull
from. Which files, and where they go in the repo, is set in ``configs/hf_data.yaml``.

- ``upload``: one commit with every selected file that exists locally, plus a generated
  README (dataset card) listing them. Creates the repo (private) if needed and refuses
  to upload to a repo that is public while the config says private.
- ``download``: fetches selected files to their local paths. Existing files are kept
  unless ``overwrite``.

Auth: ``HF_TOKEN`` from the environment (the project's ``.env`` is loaded into it when the
package is imported, see ``env``); otherwise huggingface_hub falls back to the token saved by
``hf auth login``.
"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import yaml

from ..paths import CONFIGS_DIR, PROJECT_ROOT

HF_DATA_CONFIG = CONFIGS_DIR / "hf_data.yaml"
TOKEN_VAR = "HF_TOKEN"
REPO_TYPE = "dataset"


@dataclass(frozen=True)
class HFFile:
    name: str
    local: str  # relative to the project root
    remote: str  # path inside the repo


TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def check_tag(tag: str) -> str:
    if not isinstance(tag, str) or not TAG.fullmatch(tag):
        raise ValueError(f"tag must be a non-empty file-name word (like the notebooks' OUTPUT_TAG), got {tag!r}")
    return tag


@dataclass(frozen=True)
class HFDataConfig:
    repo_id: str | None
    private: bool
    files: tuple[HFFile, ...]
    tagged: tuple[HFFile, ...] = ()  # templates with {tag} in local / remote; name = the file's role

    @classmethod
    def from_yaml(cls, path: str | Path = HF_DATA_CONFIG) -> HFDataConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        files = tuple(HFFile(name, str(local), str(remote)) for name, (local, remote) in raw["files"].items())
        tagged = tuple(HFFile(role, str(local), str(remote)) for role, (local, remote) in (raw.get("tagged") or {}).items())
        return cls(repo_id=raw.get("repo_id"), private=bool(raw.get("private", True)), files=files, tagged=tagged)

    def for_tag(self, tag: str, roles: list[str] | None = None) -> list[HFFile]:
        """The tagged files (templates under ``tagged:``) for one ``tag``, e.g. the description
        notebooks' OUTPUT_TAG. ``roles`` picks some (all if None). Names come out as ``role[tag]``."""
        check_tag(tag)
        by_role = {f.name: f for f in self.tagged}
        unknown = [r for r in roles or () if r not in by_role]
        if unknown:
            raise ValueError(f"unknown tagged file role(s) {unknown}; choose from {sorted(by_role)}")
        filled = [HFFile(f"{f.name}[{tag}]", f.local.format(tag=tag), f.remote.format(tag=tag)) for f in self.tagged]
        fixed = {x for f in self.files for x in (f.local, f.remote)}
        clash = [f.local for f in filled if f.local in fixed or f.remote in fixed]
        if clash:
            raise ValueError(f"tag {tag!r} would name existing files {clash} (e.g. the title-only datasets): "
                             "pick another tag")
        chosen = set(roles) if roles else {f.name for f in self.tagged}
        return [g for f, g in zip(self.tagged, filled) if f.name in chosen]

    def resolve_repo(self, repo_id: str | None) -> str:
        repo = (repo_id or self.repo_id or "").strip()
        owner, _, name = repo.partition("/")
        if not owner or not name or "/" in name:
            raise ValueError(
                f"repo_id must be <user>/<name> (got {repo!r}); set it in configs/hf_data.yaml or pass repo_id="
            )
        return repo

    def select(self, names: list[str] | None, tag: str | None = None) -> list[HFFile]:
        """Files by name (all fixed files if None); with ``tag``, ``names`` are roles of the
        tagged files instead (all of that tag's files if None)."""
        if tag is not None:
            return self.for_tag(tag, names)
        if not names:
            return list(self.files)
        by_name = {f.name: f for f in self.files}
        unknown = [n for n in names if n not in by_name]
        if unknown:
            raise ValueError(f"unknown file name(s) {unknown}; choose from {sorted(by_name)}")
        return [by_name[n] for n in names]


def hf_token() -> str | None:
    """HF_TOKEN from the environment; None lets huggingface_hub use the `hf auth login` token."""
    return os.environ.get(TOKEN_VAR, "").strip() or None


def make_api(token: str | None = None):
    from huggingface_hub import HfApi

    return HfApi(token=token if token is not None else hf_token())


def dataset_card(repo_id: str, files: list[tuple[HFFile, int | None]]) -> str:
    """``files``: (file, size in bytes, or None if not part of this upload)."""
    lines = [
        "---",
        "license: other",
        "pretty_name: retrieval-based-classification data",
        "---",
        "",
        f"# {repo_id}",
        "",
        "Generated data for a retrieval-based product classification project (Google Product",
        "Taxonomy). Uploaded with `data.hf_data.upload_files()`; download with `data.hf_data.download_files()`.",
        "",
        "| file | size | local path |",
        "|---|---|---|",
        *(f"| `{f.remote}` | {f'{size / 1e6:.1f} MB' if size is not None else '-'} | `{f.local}` |" for f, size in files),
        "",
        f"Last upload: {datetime.now(UTC).isoformat(timespec='seconds')}",
        "",
    ]
    return "\n".join(lines)


def upload(
    cfg: HFDataConfig,
    names: list[str] | None = None,
    repo_id: str | None = None,
    root: Path = PROJECT_ROOT,
    message: str | None = None,
    api=None,
    tag: str | None = None,
) -> dict:
    """Upload the selected files that exist locally in one commit (``tag``: see ``select``).

    Returns ``{"repo": ..., "uploaded": [names], "missing": [names], "url": ...}``.
    """
    from huggingface_hub import CommitOperationAdd

    repo = cfg.resolve_repo(repo_id)
    present, missing = [], []
    for f in cfg.select(names, tag):
        path = root / f.local
        (present if path.is_file() else missing).append(f)
    if not present:
        raise FileNotFoundError(f"none of the selected files exist locally: {[f.local for f in missing]}")

    api = api or make_api()
    api.create_repo(repo, repo_type=REPO_TYPE, private=cfg.private, exist_ok=True)
    if cfg.private and not api.repo_info(repo, repo_type=REPO_TYPE).private:
        raise PermissionError(
            f"{repo} is public but configs/hf_data.yaml says private: true; make it private on the Hub "
            "(Settings) or set private: false"
        )

    sized = [(f, (root / f.local).stat().st_size) for f in present]
    # README lists every file in the repo's layout, so keep earlier uploads in it.
    try:
        existing = set(api.list_repo_files(repo, repo_type=REPO_TYPE))
    except Exception:  # noqa: BLE001 - listing is only for the card
        existing = set()
    uploaded_remotes = {f.remote for f in present}
    earlier = [(f, None) for f in cfg.files if f.remote in existing and f.remote not in uploaded_remotes]
    card_files = sorted(sized + earlier, key=lambda x: x[0].remote)

    ops = [CommitOperationAdd(path_in_repo=f.remote, path_or_fileobj=str(root / f.local)) for f in present]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=dataset_card(repo, card_files).encode()))
    info = api.create_commit(
        repo,
        ops,
        commit_message=message or "Upload " + ", ".join(f.name for f in present),
        repo_type=REPO_TYPE,
    )
    return {
        "repo": repo,
        "uploaded": [f.name for f in present],
        "missing": [f.name for f in missing],
        "url": getattr(info, "commit_url", None),
    }


def download(
    cfg: HFDataConfig,
    names: list[str] | None = None,
    repo_id: str | None = None,
    root: Path = PROJECT_ROOT,
    overwrite: bool = False,
    api=None,
    tag: str | None = None,
) -> dict:
    """Fetch the selected files to their local paths (``tag``: see ``select``).

    Returns ``{"repo": ..., "downloaded": [names], "skipped": [names already present]}``.
    """
    repo = cfg.resolve_repo(repo_id)
    api = api or make_api()
    downloaded, skipped = [], []
    for f in cfg.select(names, tag):
        dest = root / f.local
        if dest.exists() and not overwrite:
            skipped.append(f.name)
            continue
        cached = api.hf_hub_download(repo, f.remote, repo_type=REPO_TYPE)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        shutil.copyfile(cached, tmp)
        tmp.replace(dest)  # never leaves a half-copied file at the real path
        downloaded.append(f.name)
    return {"repo": repo, "downloaded": downloaded, "skipped": skipped}


# --- Notebook helpers -----------------------------------------------------------------------


def upload_files(names: list[str] | None = None, repo_id: str | None = None, message: str | None = None,
                 confirm: bool = True, root: Path = PROJECT_ROOT, config: str | Path = HF_DATA_CONFIG,
                 tag: str | None = None) -> dict:
    """Upload files listed in configs/hf_data.yaml (by name; all if None) to the private dataset
    repo. With ``tag`` (e.g. the description notebooks' OUTPUT_TAG), the tagged files of that tag
    instead, ``names`` being their roles (all if None). Prints what goes where and, with
    ``confirm``, asks before uploading."""
    cfg = HFDataConfig.from_yaml(config)
    repo = cfg.resolve_repo(repo_id)
    for f in cfg.select(names, tag):
        path = root / f.local
        size = f"{path.stat().st_size / 1e6:.1f} MB" if path.is_file() else "missing, skipped"
        print(f"  {f.name:<28} {f.local} -> {f.remote} ({size})")
    if confirm and input(f"Upload to {'private' if cfg.private else 'PUBLIC'} dataset repo {repo}? [y/N] ").strip().lower() != "y":
        print("cancelled")
        return {"repo": repo, "uploaded": [], "missing": []}
    result = upload(cfg, names, repo_id, root=root, message=message, tag=tag)
    print(f"uploaded {', '.join(result['uploaded']) or 'nothing'} -> https://huggingface.co/datasets/{repo}")
    if result["missing"]:
        print(f"skipped (not found locally): {', '.join(result['missing'])}")
    return result


def download_files(names: list[str] | None = None, repo_id: str | None = None, overwrite: bool = False,
                   root: Path = PROJECT_ROOT, config: str | Path = HF_DATA_CONFIG, tag: str | None = None) -> dict:
    """Download files listed in configs/hf_data.yaml (by name; all if None) to their local paths
    under ``root``; with ``tag``, that tag's tagged files (``names`` = roles). Files already present
    are skipped unless ``overwrite``."""
    result = download(HFDataConfig.from_yaml(config), names, repo_id, root=root, overwrite=overwrite, tag=tag)
    print(f"{result['repo']}: downloaded {', '.join(result['downloaded']) or 'nothing'}"
          + (f"; already present: {', '.join(result['skipped'])}" if result["skipped"] else ""))
    return result
