"""HF dataset upload/download with a fake Hub (no network, no token)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from retrieval_based_classification.data.hf_data import HF_DATA_CONFIG, HFDataConfig, HFFile, download, upload


class FakeApi:
    """In-memory stand-in for huggingface_hub.HfApi."""

    def __init__(self, tmp_path, public: bool = False):
        self.repos: dict[str, dict[str, bytes]] = {}
        self.private: dict[str, bool] = {}
        self.public = public
        self.commits: list[tuple[str, list[str], str]] = []
        self.cache = tmp_path / "hf-cache"
        self.cache.mkdir()

    def create_repo(self, repo, repo_type, private, exist_ok):
        assert repo_type == "dataset" and exist_ok
        if repo not in self.repos:
            self.repos[repo] = {}
            self.private[repo] = private and not self.public

    def repo_info(self, repo, repo_type):
        return SimpleNamespace(private=self.private[repo])

    def list_repo_files(self, repo, repo_type):
        return list(self.repos[repo])

    def create_commit(self, repo, ops, commit_message, repo_type):
        for op in ops:
            src = op.path_or_fileobj
            self.repos[repo][op.path_in_repo] = src if isinstance(src, bytes) else open(src, "rb").read()
        self.commits.append((repo, [op.path_in_repo for op in ops], commit_message))
        return SimpleNamespace(commit_url="https://example/commit")

    def hf_hub_download(self, repo, filename, repo_type):
        path = self.cache / filename.replace("/", "__")
        path.write_bytes(self.repos[repo][filename])
        return str(path)


@pytest.fixture
def cfg():
    return HFDataConfig(
        repo_id="me/rbc-data",
        private=True,
        files=(
            HFFile("train_negatives", "data/processed/negatives/train_negatives.jsonl", "negatives/train_negatives.jsonl"),
            HFFile("rerank_train", "data/processed/rerank/train_groups.jsonl", "rerank/train_groups.jsonl"),
            HFFile("taxonomy", "data/raw/google_product_taxonomy.txt", "taxonomy/google_product_taxonomy.txt"),
        ),
    )


@pytest.fixture
def mac(tmp_path):
    root = tmp_path / "mac"
    (root / "data/processed/negatives").mkdir(parents=True)
    (root / "data/raw").mkdir(parents=True)
    (root / "data/processed/negatives/train_negatives.jsonl").write_text('{"row_id": 0}\n')
    (root / "data/raw/google_product_taxonomy.txt").write_text("1 - Animals\n")
    return root  # no rerank groups on this machine


def test_repo_config_loads():
    cfg = HFDataConfig.from_yaml(HF_DATA_CONFIG)
    assert cfg.private is True
    names = {f.name for f in cfg.files}
    assert "train_negatives" in names


def test_repo_id_required(cfg):
    unset = HFDataConfig(repo_id=None, private=True, files=cfg.files)
    with pytest.raises(ValueError, match="repo_id"):
        unset.resolve_repo(None)
    assert unset.resolve_repo("me/other") == "me/other"
    for bad in ("me/", "/name", "me", "me/a/b"):
        with pytest.raises(ValueError, match="<user>/<name>"):
            unset.resolve_repo(bad)
    with pytest.raises(ValueError, match="unknown file"):
        cfg.select(["nope"])


def test_upload_then_download_roundtrip(tmp_path, cfg, mac):
    api = FakeApi(tmp_path)
    result = upload(cfg, root=mac, api=api)
    assert result["uploaded"] == ["train_negatives", "taxonomy"] and result["missing"] == ["rerank_train"]
    [(repo, paths, message)] = api.commits  # one commit
    assert repo == "me/rbc-data" and api.private[repo] is True
    assert set(paths) == {"negatives/train_negatives.jsonl", "taxonomy/google_product_taxonomy.txt", "README.md"}
    assert "Upload train_negatives, taxonomy" == message
    card = api.repos[repo]["README.md"].decode()
    assert "`negatives/train_negatives.jsonl`" in card and "rerank" not in card

    pod = tmp_path / "pod"
    got = download(cfg, ["train_negatives", "taxonomy"], root=pod, api=api)
    assert got["downloaded"] == ["train_negatives", "taxonomy"]
    assert (pod / "data/processed/negatives/train_negatives.jsonl").read_text() == '{"row_id": 0}\n'
    assert not list(pod.rglob("*.part"))

    (pod / "data/raw/google_product_taxonomy.txt").write_text("local edit")
    again = download(cfg, ["taxonomy"], root=pod, api=api)
    assert again["skipped"] == ["taxonomy"] and (pod / "data/raw/google_product_taxonomy.txt").read_text() == "local edit"
    download(cfg, ["taxonomy"], root=pod, api=api, overwrite=True)
    assert (pod / "data/raw/google_product_taxonomy.txt").read_text() == "1 - Animals\n"


def test_card_keeps_files_from_earlier_uploads(tmp_path, cfg, mac):
    api = FakeApi(tmp_path)
    upload(cfg, ["train_negatives"], root=mac, api=api)
    upload(cfg, ["taxonomy"], root=mac, api=api)
    card = api.repos["me/rbc-data"]["README.md"].decode()
    assert "`negatives/train_negatives.jsonl` | - |" in card  # listed, size unknown this time
    assert "`taxonomy/google_product_taxonomy.txt`" in card


def test_refuses_public_repo(tmp_path, cfg, mac):
    with pytest.raises(PermissionError, match="public"):
        upload(cfg, root=mac, api=FakeApi(tmp_path, public=True))


def test_nothing_to_upload(tmp_path, cfg, mac):
    with pytest.raises(FileNotFoundError):
        upload(cfg, ["rerank_train"], root=mac, api=FakeApi(tmp_path))


def test_tagged_files_roundtrip_per_tag(tmp_path, mac):
    cfg = HFDataConfig.from_yaml(HF_DATA_CONFIG)  # the real templates
    neg = mac / "data/processed/negatives"
    (neg / "train_negatives_desc_v2_en.jsonl").write_text('{"row_id": 1}\n')
    (neg / "train_raw_desc_v2.jsonl").write_text('{"text": "paid"}\n')
    (neg / "train_negatives_desc_en.jsonl").write_text('{"row_id": 2}\n')  # another tag: not part of the upload
    api = FakeApi(tmp_path)
    result = upload(cfg, None, "me/rbc-data", root=mac, api=api, tag="desc_v2")
    assert result["uploaded"] == ["negatives_en_train[desc_v2]", "raw_negatives_train[desc_v2]"]
    assert {"negatives/train_negatives_desc_v2_en.jsonl", "raw/train_raw_desc_v2.jsonl"} <= set(api.repos["me/rbc-data"])
    assert "negatives/train_negatives_desc_en.jsonl" not in api.repos["me/rbc-data"]

    pod = tmp_path / "pod"
    got = download(cfg, ["negatives_en_train"], "me/rbc-data", root=pod, api=api, tag="desc_v2")
    assert got["downloaded"] == ["negatives_en_train[desc_v2]"]
    assert (pod / "data/processed/negatives/train_negatives_desc_v2_en.jsonl").read_text() == '{"row_id": 1}\n'
    with pytest.raises(ValueError, match="role"):
        cfg.select(["train_negatives"], tag="desc")  # with a tag, names are roles
    with pytest.raises(ValueError, match="tag"):
        cfg.select(None, tag="desc v2")
