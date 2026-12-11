import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.memory.store import HashEmbedder, MemoryStore, NumpyIndex  # noqa: E402


@pytest.fixture
def store(tmp_path):
    return MemoryStore(tmp_path / "t.sqlite", HashEmbedder(), NumpyIndex())
