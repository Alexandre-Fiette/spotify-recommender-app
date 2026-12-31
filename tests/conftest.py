import pytest

from sidetrack import catalog
from sidetrack.search import SearchIndex


@pytest.fixture(scope="session")
def cat():
    return catalog.load()


@pytest.fixture(scope="session")
def index(cat):
    return SearchIndex(cat.tracks)
