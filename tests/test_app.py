"""Ouvre chaque page comme un visiteur et vérifie qu'aucune erreur n'apparaît."""
import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture()
def app():
    return AppTest.from_file("../app.py", default_timeout=60).run()


def test_home_has_a_ready_example(app):
    assert not app.exception
    assert sum(b.label == "Partir de ce titre" for b in app.button) == 10


@pytest.mark.parametrize("page", ["Carte", "Trajet", "Méthode"])
def test_pages_open(app, page):
    app.session_state["page"] = page
    assert not app.run().exception


@pytest.mark.parametrize("query", ["(", "beyonce", "xqzptt", "<b>"])
def test_search_box(app, query):
    app.text_input(key="q_seed").set_value(query)
    assert not app.run().exception


def test_choosing_a_song_replaces_the_example(app):
    app.text_input(key="q_seed").set_value("creep radiohead").run()
    next(b for b in app.button if b.key.startswith("seed_") and b.label.startswith("Creep")).click()
    app.run()
    assert not app.exception and len(app.session_state["seeds"]) == 1
