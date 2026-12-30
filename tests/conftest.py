"""Shared pytest fixtures: repository-relative paths and isolated config caches."""

import os
from pathlib import Path

# tests never read a developer's .env, which may hold real keys
os.environ["MERIDIAN_ENV_FILE"] = os.devnull

import pytest  # noqa: E402

from meridian.common import config as config_module  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures"


@pytest.fixture(autouse=True)
def _clear_config_caches():
    """Clear cached config accessors so a test that patches configs cannot leak."""
    config_module.clear_config_caches()
    yield
    config_module.clear_config_caches()


@pytest.fixture
def repo_root() -> Path:
    """Return the repository root."""
    return REPO_ROOT


@pytest.fixture
def fixture_dir() -> Path:
    """Return the test fixture directory."""
    return FIXTURE_DIR


# ============= Contract review =============
# the modules are imported here, so that the other tests start without them


@pytest.fixture
def playbook(repo_root):
    """Return the sample playbook."""
    from meridian.contracts.playbook import Playbook

    return config_module.load_config(Playbook, repo_root / "configs" / "playbook.yaml")


@pytest.fixture
def open_client(tmp_path, playbook):
    """Return a function that starts the server with a model; every server is stopped again."""
    from fastapi.testclient import TestClient

    from meridian.contracts.app import create_app
    from meridian.contracts.service import ContractService
    from meridian.contracts.store import ContractStore
    from tests.contract_fakes import CLAUSE_LIST, RELEASE, RULE_DICT, FakeClauseModel

    config = config_module.ContractsConfig.model_validate(
        {
            "version": 1,
            "clauses": CLAUSE_LIST,
            "playbook": "playbook.yaml",
            "model_threads": 1,
            "limits": {"upload_megabytes": 1, "characters": 100_000, "pdf_pages": 10},
            "change_author": "Ana Reviewer",
            "allowed_hosts": ["localhost"],
        }
    )
    open_list = []

    def start(model=None, load_model=None, book=playbook) -> TestClient:
        fake = model or FakeClauseModel(RULE_DICT)
        service = ContractService(
            config,
            book,
            ContractStore(tmp_path / "contracts"),
            load_model or (lambda: fake),
            list(RELEASE["questions"]),
        )
        client = TestClient(create_app(service), base_url="http://localhost")
        client.__enter__()
        open_list.append(client)
        return client

    yield start
    for client in open_list:
        client.__exit__(None, None, None)
