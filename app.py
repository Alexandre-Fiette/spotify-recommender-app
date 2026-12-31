"""Sidetrack : point d'entrée Streamlit."""
import streamlit as st

from sidetrack import catalog, color
from sidetrack.search import SearchIndex
from sidetrack.ui import chart_map, discover, journey, method
from sidetrack.ui.style import CSS, LOGO

st.set_page_config(page_title="Sidetrack, la voie d’à côté", page_icon="static/icon.png", layout="centered",
                   initial_sidebar_state="collapsed")


@st.cache_resource(show_spinner="Ouverture du catalogue…")
def load():
    cat = catalog.load()
    cat.tracks["color"] = color.of_tracks(cat)
    cat.artists["color"] = color.of_artists(cat.artists)
    return cat, SearchIndex(cat.tracks)


cat, index = load()
PAGES = {"Découvrir": discover, "Carte": chart_map, "Trajet": journey, "Méthode": method}


def first(query: str) -> int:
    return (index.search(query, 1) or [0])[0]


if "seeds" not in st.session_state:
    wanted = st.query_params.get("t", "").split(",")[: discover.MAX_SEEDS]
    shared = [int(i) for i in cat.tracks.index[cat.tracks["mbid"].isin(wanted)]]
    st.session_state["seeds"] = shared or [first("Get Lucky Daft Punk")]
    st.session_state["example"] = not shared
    st.session_state["start"] = first("Djadja Aya Nakamura")
    st.session_state["end"] = first("Enter Sandman Metallica")

st.html(CSS)
st.html(f'<div class="brand">{LOGO}<span>Sidetrack</span></div>')
page = st.segmented_control("Pages", list(PAGES), default="Découvrir", key="page", label_visibility="collapsed", required=True)
PAGES[page].render(cat, index)

# L'adresse de la page suit les titres choisis : on peut la partager.
if st.session_state["seeds"] and not st.session_state["example"]:
    st.query_params["t"] = ",".join(cat.tracks.loc[st.session_state["seeds"], "mbid"])
elif "t" in st.query_params:
    del st.query_params["t"]

st.html('<div class="foot">Sidetrack, un projet d’Alexandre Fiette. Données libres de ListenBrainz et MusicBrainz.</div>')
