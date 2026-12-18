import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_wrapping  # noqa: E402
from flake_fixtures import FakeGitHub  # noqa: E402


@pytest.fixture(autouse=True)
def github(monkeypatch):
    """check_wrapping.py asks GitHub about kernel-builder commits; the tests ask a
    stand-in, so they run offline and the same everywhere."""
    fake = FakeGitHub()
    monkeypatch.setattr(check_wrapping, "_kernel_builder_api", fake)
    return fake
