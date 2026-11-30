"""Shared fake HF transport for disposable news stores."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub.errors import EntryNotFoundError

from brain_api.news import sync


@pytest.fixture
def shared_hub(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_NEWS_SENTIMENT_REPO", "test/shared-news")

    class Hub:
        def __init__(self):
            self.sha = "initial"
            self.tree = {}

        def create_repo(self, *args, **kwargs):
            assert kwargs["private"]

        def repo_info(self, *args, **kwargs):
            return SimpleNamespace(private=True, sha=self.sha)

        def create_commit(self, repo, *, operations, parent_commit, **kwargs):
            assert parent_commit == self.sha
            for operation in operations:
                data = operation.path_or_fileobj
                self.tree[operation.path_in_repo] = (
                    data if isinstance(data, bytes) else Path(data).read_bytes()
                )
            self.sha = str(len(self.tree))
            return SimpleNamespace(oid=self.sha)

    hub = Hub()

    def download(repo, revision, name, token):
        if name not in hub.tree:
            raise EntryNotFoundError(name)
        path = tmp_path / "download" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(hub.tree[name])
        return path

    monkeypatch.setattr(sync, "HfApi", lambda **kwargs: hub)
    monkeypatch.setattr(sync, "_download", download)
    return hub
