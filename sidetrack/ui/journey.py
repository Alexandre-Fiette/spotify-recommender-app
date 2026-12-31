"""Trajet : une suite de titres pour passer d'une chanson à une autre."""
from __future__ import annotations

import streamlit as st

from ..recommend import path
from . import parts


def _set(name: str):
    def setter(i: int) -> None:
        st.session_state[name], st.session_state[f"q_{name}"] = i, ""
    return setter


def render(cat, index) -> None:
    st.header("Le trajet", anchor=False)
    st.write("Choisis un départ et une arrivée. Sidetrack relie les deux par des titres voisins, étape par étape.")
    for column, name, text in zip(st.columns(2), ("start", "end"), ("Départ", "Arrivée")):
        with column:
            parts.picker(cat, index, name, text, "Titre ou artiste", _set(name), limit=4)
            st.markdown(f"**{parts.plain(parts.label(cat, st.session_state[name]))}**")
    start, end = st.session_state["start"], st.session_state["end"]
    if start == end:
        st.info("Le départ et l’arrivée sont le même titre. Change l’un des deux.")
        return
    steps = path(cat, start, end)
    if not steps:
        st.warning("Aucun chemin entre ces deux titres : l’un d’eux a trop peu de voisins dans les données.")
        return
    st.subheader(f"{len(steps)} titres, du départ à l’arrivée", anchor=False)
    st.html('<ol class="steps">' + "".join(f"<li>{parts.song(cat, i)}</li>" for i in steps) + "</ol>")
    text = "\n".join(parts.label(cat, i).replace(" — ", " - ") for i in steps)
    st.code(text, language=None, wrap_lines=True)
