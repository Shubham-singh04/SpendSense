"""Makes `import src...` work when pytest runs from the project root, and keeps tests off the network."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(autouse=True)
def no_network_for_market_data(monkeypatch):
    """Live price lookups always fail in tests, so the sample fallback is used and results are repeatable."""
    def offline(symbol, period):
        raise OSError("network disabled in tests")
    monkeypatch.setattr("src.market._yf_history", offline)
