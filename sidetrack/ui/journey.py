"""Trajet : une suite de titres pour passer d'une chanson à une autre."""
from __future__ import annotations

from html import escape

import streamlit as st

from ..recommend import link, path
from . import parts


def _set(name: str):
    def setter(i: int) -> None:
        st.session_state[name], st.session_state[f"q_{name}"] = i, ""
    return setter


def _shuffle(cat) -> None:
    """Tire deux titres jusqu'à trouver un vrai trajet."""
    for _ in range(12):
        start, end = parts.surprise(cat), parts.surprise(cat)
        if start != end and len(path(cat, start, end)) >= 4:
            st.session_state.update(start=start, end=end, q_start="", q_end="")
            return


def render(cat, index) -> None:
    st.header("D’un titre à l’autre", anchor=False)
    st.write("Choisis deux titres qui n’ont rien à voir. Sidetrack trouve le chemin.")
    for column, name, text in zip(st.columns(2), ("start", "end"), ("Départ", "Arrivée")):
        with column:
            parts.picker(cat, index, name, f"{text} : **{parts.plain(parts.label(cat, st.session_state[name]))}**", "Changer de titre", _set(name), limit=4)
    st.button("Surprends-moi", key="lucky_path", icon=":material/shuffle:", on_click=_shuffle, args=(cat,))
    start, end = st.session_state["start"], st.session_state["end"]
    if start == end:
        st.info("Choisis deux titres différents.")
        return
    steps = path(cat, start, end)
    if not steps:
        st.warning("Pas de chemin entre ces deux titres. Change l’un des deux.")
        return
    items = []
    for k, i in enumerate(steps):
        t = cat.tracks.loc[i]
        after = cat.tracks.at[steps[min(k + 1, len(steps) - 1)], "color"]
        together = ""
        if k + 1 < len(steps):
            lit, total = parts.odds(link(cat, i, steps[k + 1])[1] / t["users"])
            verb = "écoute" if lit == 1 else "écoutent"
            together = f'<div class="hop"><b>{lit} sur {total}</b> {verb} aussi le suivant</div>'
        items.append(f'<li style="--c:{t["color"]};--n:{after};--w:{k * 140}ms"><i>{k + 1}</i><div><div class="t">{escape(t["title"])}</div>'
                     f'<div class="a">{escape(t["artist"])}</div><details><summary>Écouter</summary>'
                     f'{parts.listen_links(t["title"], t["artist"])}</details>{together}</div></li>')
    st.html('<ol class="line">' + "".join(items) + "</ol>")
    with st.expander("Copier la liste", icon=":material/content_copy:"):
        st.code("\n".join(parts.label(cat, i).replace(" — ", " - ") for i in steps), language=None, wrap_lines=True)
