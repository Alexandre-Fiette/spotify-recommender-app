"""Éléments d'interface partagés par les pages."""
from __future__ import annotations

from html import escape
from urllib.parse import quote

import streamlit as st

from ..recommend import Recommendation


def number(value: float) -> str:
    return f"{value:,.0f}".replace(",", "\u202f")


def label(cat, i: int) -> str:
    return f"{cat.tracks.at[i, 'title']} — {cat.tracks.at[i, 'artist']}"


def plain(text: str) -> str:
    """Neutralise le Markdown dans les libellés de boutons : « M*A*S*H » reste « M*A*S*H »."""
    return "".join("\\" + c if c in "\\`*_{}[]<>()#+-.!|~$:" else c for c in text)


def listen_links(title: str, artist: str) -> str:
    query = quote(f"{title} {artist}", safe="")
    sites = {
        "Spotify": f"https://open.spotify.com/search/{query}",
        "Deezer": f"https://www.deezer.com/search/{query}",
        "YouTube": f"https://www.youtube.com/results?search_query={query}",
    }
    links = "".join(f'<a href="{url}" target="_blank" rel="noopener">{name}</a>' for name, url in sites.items())
    return f'<div class="listen" aria-label="Écouter ailleurs">{links}</div>'


def reason(cat, rec: Recommendation) -> str:
    """Phrase d'explication, en langage courant."""
    seed = escape(cat.tracks.at[rec.because, "title"])
    share = max(1, round(rec.share * 100))
    text = f"<b>{share} %</b> des auditeurs de « {seed} » écoutent aussi ce titre"
    if rec.lift >= 2:
        text += f", {number(rec.lift)} fois plus que la moyenne"
    text += "."
    a, b = cat.tracks.at[rec.because, "bpm"], cat.tracks.at[rec.track, "bpm"]
    if a == a and b == b and abs(a / b - 1) < 0.05:
        text += f" Tempo proche : {b:.0f} battements par minute."
    return text


def song(cat, i: int, why: str = "", share: float | None = None) -> str:
    t = cat.tracks.loc[i]
    html = f'<div class="song"><div class="t">{escape(t["title"])}</div><div class="a">{escape(t["artist"])}</div>'
    if why:
        html += f'<div class="why">{why}</div>'
    if share is not None:
        html += f'<div class="bar" aria-hidden="true"><i style="width:{min(100, share * 100):.0f}%"></i></div>'
    return html + listen_links(t["title"], t["artist"]) + "</div>"


def picker(cat, index, key: str, text: str, placeholder: str, on_pick, limit=6) -> None:
    """Champ de recherche suivi des titres trouvés. `on_pick` reçoit la position du titre choisi."""
    query = st.text_input(text, key=f"q_{key}", placeholder=placeholder)
    if not query.strip():
        return
    found = index.search(query, limit)
    if not found:
        st.info(f"Rien trouvé pour « {plain(query)} ». Le catalogue garde les titres assez écoutés pour être comparés : "
                "essaie un autre titre, ou le nom de l'artiste.")
        return
    with st.container(key=f"pick_{key}", gap="small"):
        for i in found:
            st.button(plain(label(cat, i)), key=f"{key}_{i}", width="stretch", on_click=on_pick, args=(i,))
