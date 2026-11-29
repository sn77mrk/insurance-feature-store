import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from insfs.data import DataConfig, generate  # noqa: E402
from insfs.store import apply_definitions, open_store, prepare_repo  # noqa: E402


@pytest.fixture(scope="session")
def tables():
    return generate(DataConfig(n_customers=300, n_months=20, seed=3))


@pytest.fixture(scope="session")
def store_and_repo(tables, tmp_path_factory):
    work = tmp_path_factory.mktemp("fs")
    repo = prepare_repo(work, tables)
    store = open_store(repo)
    apply_definitions(repo, store)
    return store, repo
