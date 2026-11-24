import os
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

# Datasets come from the local Hugging Face cache only.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"


@pytest.fixture
def no_network(monkeypatch):
    """Fail any test that opens a network connection."""
    def refuse(*args, **kwargs):
        raise OSError("network access in a $0 test")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="session")
def conds():
    from utils.matrix import main_run_conditions
    return main_run_conditions()
