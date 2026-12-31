"""Page d'accueil : un ou plusieurs titres de départ, dix recommandations expliquées."""
from __future__ import annotations

import streamlit as st

from ..recommend import recommend
from . import parts

MAX_SEEDS = 5
LEVELS = {"Les plus proches": 0.0, "Un peu moins connus": 0.35, "Moins connus": 0.7, "Les moins connus": 1.0}


def _add(i: int) -> None:
    seeds = [] if st.session_state.get("example") else list(st.session_state["seeds"])
    st.session_state["example"] = False
    st.session_state["seeds"] = (seeds + [i] if i not in seeds else seeds)[-MAX_SEEDS:]
    st.session_state["q_seed"] = ""


def _restart(i: int) -> None:
    st.session_state["seeds"], st.session_state["example"] = [i], False


def _remove(i: int) -> None:
    st.session_state["seeds"] = [s for s in st.session_state["seeds"] if s != i]
    st.session_state["example"] = False


def render(cat, index) -> None:
    meta = cat.meta
    st.html(
        f"""<div class="hero"><h1>Pars d’un titre que tu aimes.<br>Prends la voie d’à côté.</h1>
        <p>Sidetrack propose des morceaux à partir de ce que de vraies personnes écoutent, pas à partir d’un genre collé sur une pochette.</p>
        <div class="facts"><span><b>{parts.number(meta["listeners"])}</b>auditeurs</span>
        <span><b>{parts.number(meta["tracks"])}</b>titres</span><span><b>{parts.number(meta["artists"])}</b>artistes</span></div></div>"""
    )
    parts.picker(cat, index, "seed", "Ton titre ou ton artiste", "Stromae, Billie Jean, Radiohead…", _add)
    seeds = st.session_state["seeds"]
    if not seeds:
        st.info("Cherche un premier titre pour voir des recommandations.")
        return

    example = st.session_state.get("example")
    st.subheader("Exemple, à partir de" if example else "À partir de", anchor=False)
    with st.container(key="seeds", horizontal=True, gap="small"):
        for s in seeds:
            st.button(parts.plain(parts.label(cat, s)), key=f"seed_{s}", icon=":material/close:", on_click=_remove,
                      args=(s,), help="Retirer ce titre")
    if not example and len(seeds) < MAX_SEEDS:
        st.caption("Ajoute d’autres titres avec la recherche pour affiner.")

    level = st.select_slider("Envie de découverte", list(LEVELS), key="level")
    recs = recommend(cat, seeds, n=10, discovery=LEVELS[level])
    if not recs:
        st.warning("Trop peu d’auditeurs communs pour recommander quoi que ce soit d’honnête à partir de ce titre. Ajoutes-en un autre.")
        return
    for row in range(0, len(recs), 2):
        for column, rec in zip(st.columns(2), recs[row:row + 2]):
            with column, st.container(key=f"card_{rec.track}"):
                st.html(parts.song(cat, rec.track, parts.reason(cat, rec), rec.share))
                st.button("Partir de ce titre", key=f"go_{rec.track}", icon=":material/alt_route:", on_click=_restart,
                          args=(rec.track,), type="tertiary")

    st.subheader("Emporter la liste", anchor=False)
    text = "\n".join(parts.label(cat, r.track).replace(" — ", " - ") for r in recs)
    st.caption("Copie-la dans ta messagerie ou dans un outil d’import de playlist.")
    st.code(text, language=None, wrap_lines=True)
    st.download_button("Télécharger la liste", text, "sidetrack.txt", icon=":material/download:")
