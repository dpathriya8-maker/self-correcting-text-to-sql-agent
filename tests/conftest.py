"""Shared pytest fixtures: a fresh toy database for every test session."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                    # so `import src...` works when running `pytest`

from src.toy_db import build_toy_shop            # noqa: E402


@pytest.fixture(scope="session")
def toy_db(tmp_path_factory):
    """Path to a freshly built toy_shop.db (built once per test run)."""
    return build_toy_shop(tmp_path_factory.mktemp("data") / "toy_shop.db")
