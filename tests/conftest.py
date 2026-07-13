import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from api.main import FEATURE_COLS, app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    # `with` runs the lifespan handler, which loads the model
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def cycles():
    """20 real cycles from the bundled sample data."""
    df = pd.read_csv(ROOT / "app" / "sample_data.csv")
    return df[FEATURE_COLS].head(20).to_dict("records")
