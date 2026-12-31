"""Ouvre chaque page comme un visiteur et vérifie qu'aucune erreur n'apparaît."""
import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture()
def app():
    return AppTest.from_file("../app.py", default_timeout=60).run()


def test_home_has_a_ready_example(app):
    assert not app.exception
    assert sum((b.key or "").startswith("bub_") for b in app.button) == 9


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
    assert not app.exception and len(app.session_state["seeds"]) == 1 and not app.session_state["example"]


def test_bubble_then_mix(app):
    bubble = next(b for b in app.button if (b.key or "").startswith("bub_") and b.key != "bub_center")
    track = int(bubble.key.removeprefix("bub_"))
    bubble.click().run()
    assert not app.exception and app.session_state["picked"] == track
    app.button(key="add").click().run()
    assert not app.exception and app.session_state["seeds"][-1] == track and len(app.session_state["seeds"]) == 2


@pytest.mark.parametrize("page, key", [("Découvrir", "lucky"), ("Trajet", "lucky_path")])
def test_surprise(app, page, key):
    app.session_state["page"] = page
    app.run()
    app.button(key=key).click().run()
    assert not app.exception


def test_without_the_same_artist_stays_on(app):
    app.toggle(key="others").set_value(True).run()
    assert not app.exception and app.toggle(key="others").label == "Sans Daft Punk"
    assert not any("Daft Punk" in b.label for b in app.button if (b.key or "").startswith("bub_") and b.key != "bub_center")
    app.button(key="lucky").click().run()
    assert app.toggle(key="others").value and not app.exception


def test_map_leads_back_to_songs(app):
    app.session_state["page"] = "Carte"
    app.session_state["map_artist"] = 2
    app.run()
    app.button(key="map_go").click().run()
    assert not app.exception and app.session_state["page"] == "Découvrir"
    assert "Radiohead" in app.button(key="bub_center").label
