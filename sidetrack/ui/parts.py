"""Éléments d'interface partagés par les pages."""
from __future__ import annotations

import random
import re
from urllib.parse import quote

import streamlit as st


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


def short(text: str, size: int) -> str:
    """Titre sans parenthèse ni invité, coupé proprement : assez court pour tenir dans une bulle."""
    base = re.split(r"\s+(?:\(|\[|feat\.?\s|ft\.?\s|featuring\s)", text)[0] or text
    if len(base) <= size:
        return base
    cut = base[: size - 1]
    return (cut.rsplit(" ", 1)[0] if " " in cut else cut).rstrip(" ,-") + "…"


def odds(share: float) -> tuple[int, int]:
    """Traduit une part en personnes : 0,39 devient 8 sur 20, 0,02 devient 1 sur 50."""
    return (round(share * 20), 20) if share >= 0.075 else (1, min(200, round(1 / max(share, 0.005))))


def crowd(lit: int, total: int, color: str) -> str:
    """Une foule où les personnes concernées sont en couleur."""
    people = "".join(f'<i class="{"on" if k < lit else ""}" style="--d:{k * 25}ms"></i>' for k in range(total))
    size = "" if total <= 20 else " small"
    return f'<div class="crowd{size}" style="--c:{color}" role="img" aria-label="{lit} sur {total}">{people}</div>'


def picker(cat, index, key: str, text: str, placeholder: str, on_pick, limit=6) -> None:
    """Champ de recherche suivi des titres trouvés. `on_pick` reçoit la position du titre choisi."""
    query = st.text_input(text, key=f"q_{key}", placeholder=placeholder)
    if not query.strip():
        return
    found = index.search(query, limit)
    if not found:
        st.info(f"Rien trouvé pour « {plain(query)} ». Essaie un autre titre, ou un artiste.")
        return
    with st.container(key=f"pick_{key}", gap="small"):
        for i in found:
            st.button(plain(label(cat, i)), key=f"{key}_{i}", width="stretch", on_click=on_pick, args=(i,))


def surprise(cat) -> int:
    """Un titre au hasard parmi les plus connus, hors chants de Noël."""
    known = cat.tracks[~cat.tracks["festive"]].nlargest(1200, "users").index
    return int(random.choice(known))
