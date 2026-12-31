import pytest


def names(cat, found, column="artist"):
    return [cat.tracks.at[i, column] for i in found]


@pytest.mark.parametrize("query, artist", [
    ("queen", "Queen"), ("pink", "P!nk"), ("p!nk", "P!nk"), ("Beyonce", "Beyoncé"), ("angele", "Angèle"), ("jul", "JuL"), ("daft pnuk", "Daft Punk"),
    ("radiohed", "Radiohead"),
])
def test_exact_artist_comes_first(cat, index, query, artist):
    assert names(cat, index.search(query, 3))[0].lower() == artist.lower()


@pytest.mark.parametrize("query", ["(", "[", "*", "?", "+", "\\", ".", "$", "   ", "", "<script>"])
def test_special_characters_never_crash(index, query):
    assert isinstance(index.search(query), list)


def test_title_and_artist_together(cat, index):
    best = index.search("creep radiohead", 1)[0]
    assert (cat.tracks.at[best, "title"], cat.tracks.at[best, "artist"]) == ("Creep", "Radiohead")


def test_nonsense_finds_nothing(index):
    assert index.search("xqzptt wvvk") == []
