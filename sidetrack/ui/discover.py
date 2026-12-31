"""Page d'accueil : un titre au centre, huit titres proches autour. On touche une bulle pour en savoir plus."""
from __future__ import annotations

from html import escape

import streamlit as st

from ..recommend import lead_artist, recommend
from . import parts
from .style import INK

MAX_SEEDS = 5
LEVELS = {"Tous": 0.0, "Moins connus": 0.8}
# Place de chaque bulle (% de la largeur, % de la hauteur), de la plus proche à la moins proche.
SPOTS = [(83, 45), (17, 54), (52, 14), (47, 86), (83, 14), (17, 86), (17, 21), (83, 79)]
SIZES = [104, 102, 98, 96, 92, 90, 88, 86]


def _choose(i: int) -> None:
    st.session_state.update(seeds=[i], example=False, picked=None, q_seed="")


def _mix(i: int) -> None:
    seeds = st.session_state["seeds"]
    if i not in seeds:
        st.session_state["seeds"] = (seeds + [i])[-MAX_SEEDS:]
    st.session_state.update(example=False, picked=None, q_mix="")


def _remove(i: int) -> None:
    st.session_state.update(seeds=[s for s in st.session_state["seeds"] if s != i], example=False, picked=None)


def _select(i: int) -> None:
    st.session_state.update(picked=i, tapped=True)


def _show_map(artist_id: int) -> None:
    st.session_state.update(map_artist=artist_id, page="Carte")


def _address(cat, seeds) -> str:
    """Adresse de cette découverte, sans le détour interne de Streamlit Cloud (« /~/+/ »)."""
    base = (st.context.url or "").split("?")[0].split("/~/")[0].rstrip("/")
    return f"{base}/?t={','.join(cat.tracks.loc[seeds, 'mbid'])}"


def _on_phone() -> bool:
    """Sur téléphone, la fiche s'ouvre par-dessus : sous les bulles, elle serait hors de l'écran."""
    return "Mobi" in (st.context.headers.get("User-Agent") or "")


def _bubble_text(title: str, artist: str) -> str:
    return f"{parts.plain(parts.short(title, 26))} *{parts.plain(parts.short(artist, 16))}*"


def _orbit(cat, seeds, recs, picked) -> None:
    rules = []

    def bubble(key, x, y, size, color, order, extra=""):
        rules.append(f".st-key-{key} {{ --x:{x}%; --y:{y}%; --s:{size}px; --c:{color}; --w:{order * 60}ms; {extra} }}")

    with st.container(key="orbit"):
        first = cat.tracks.loc[seeds[0]]
        more = f"+ {len(seeds) - 1} autre{'s' if len(seeds) > 2 else ''}" if len(seeds) > 1 else first["artist"]
        bubble("bub_center", 50, 50, 104, INK, 0)
        st.button(_bubble_text(first["title"], more), key="bub_center")
        for order, (rec, (x, y), size) in enumerate(zip(recs, SPOTS, SIZES), 1):
            t = cat.tracks.loc[rec.track]
            bubble(f"bub_{rec.track}", x, y, size, t["color"], order)
            if rec.track == picked:
                rules.append(f".st-key-bub_{rec.track} button {{ box-shadow: 0 0 0 3px #15121F, 0 0 0 6px {INK}; }}")
            st.button(_bubble_text(t["title"], t["artist"]), key=f"bub_{rec.track}", on_click=_select, args=(rec.track,))
    st.html(f"<style>{' '.join(rules)}</style>")


def _panel(cat, rec) -> None:
    t, seed = cat.tracks.loc[rec.track], cat.tracks.at[rec.because, "title"]
    lit, total = parts.odds(rec.share)
    verb = "écoute" if lit == 1 else "écoutent"
    with st.container(key="panel"):
        st.html(f"""<div class="panel" style="--c:{t["color"]}"><div class="t">{escape(t["title"])}</div><div class="a">{escape(t["artist"])}</div>
            {parts.crowd(lit, total, t["color"])}
            <div class="say">Sur {total} personnes qui écoutent « {escape(parts.short(seed, 40))} », <b>{lit} {verb} aussi ce titre</b>.</div>
            {parts.listen_links(t["title"], t["artist"])}</div>""")
        with st.container(horizontal=True, gap="small"):
            go = st.button("Partir de ce titre", key="go", icon=":material/alt_route:", on_click=_choose, args=(rec.track,), type="primary")
            add = st.button("Combiner avec mon titre", key="add", icon=":material/add:", on_click=_mix, args=(rec.track,))
    if go or add:
        st.rerun()  # referme la fiche du téléphone


@st.dialog("Pourquoi ce titre ?")
def _sheet(cat, rec) -> None:
    _panel(cat, rec)


def render(cat, index) -> None:
    st.html('<div class="hero"><h1>Un titre que tu aimes, huit à découvrir.</h1>'
            "<p>Ceux que les mêmes personnes écoutent aussi.</p></div>")
    parts.picker(cat, index, "seed", "Ton titre ou ton artiste", "Stromae, Billie Jean, Radiohead…", _choose)
    with st.container(key="controls", horizontal=True, gap="small", vertical_alignment="center"):
        st.button("Hasard", key="lucky", icon=":material/shuffle:", on_click=lambda: _choose(parts.surprise(cat)))
        level = st.segmented_control("Quels titres ?", list(LEVELS), default="Tous", key="level", required=True,
                                     label_visibility="collapsed")
    seeds = st.session_state["seeds"]
    if not seeds:
        st.info("Cherche un titre pour commencer.")
        return
    names = list(dict.fromkeys(lead_artist(cat, s) for s in seeds))
    others = st.toggle(f"Sans {parts.plain(parts.short(names[0], 28))}" if len(names) == 1 else "Sans ces artistes", key="others")
    recs = recommend(cat, seeds, n=8, discovery=LEVELS[level], other_artists=others)
    if not recs:
        st.warning("Pas assez de monde écoute ce titre. Essaies-en un autre.")
        return
    picked = next((r for r in recs if r.track == st.session_state.get("picked")), recs[0])
    phone, tapped = _on_phone(), st.session_state.pop("tapped", False)
    left, right = (st.container(), None) if phone else st.columns([3, 2], vertical_alignment="center")
    with left:
        _orbit(cat, seeds, recs, None if phone else picked.track)
        st.caption("Touche une bulle. Grosse bulle : titre très proche. Même couleur : publics qui se ressemblent.", text_alignment="center")
        with st.container(horizontal=True, horizontal_alignment="center"):
            st.button("Voir ces couleurs sur la carte", key="to_map", type="tertiary", icon=":material/map:", on_click=_show_map,
                      args=(int(cat.tracks.at[seeds[0], "artist_id"]),))
    if right:
        with right:
            _panel(cat, picked)
    elif tapped:
        _sheet(cat, picked)

    with st.expander("Combiner plusieurs titres", icon=":material/library_add:", expanded=len(seeds) > 1):
        with st.container(key="seeds", horizontal=True, gap="small"):
            for s in seeds:
                st.button(parts.plain(parts.label(cat, s)), key=f"seed_{s}", icon=":material/close:", on_click=_remove, args=(s,), help="Retirer")
        if len(seeds) < MAX_SEEDS:
            parts.picker(cat, index, "mix", "Ajouter un titre", "Titre ou artiste", _mix, limit=4)
    with st.expander("Partager", icon=":material/ios_share:"):
        st.write("Le lien vers cette découverte :")
        st.code(_address(cat, seeds), language=None, wrap_lines=True)
        st.write("La liste des titres :")
        st.code("\n".join(parts.label(cat, r.track).replace(" — ", " - ") for r in recs), language=None, wrap_lines=True)
