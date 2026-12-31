"""Carte : les artistes les plus écoutés, proches quand ils partagent leurs auditeurs."""
from __future__ import annotations

from html import escape

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from . import parts
from .style import AMBER, BG, CORAL, INK, MUTED

HALO = ", ".join([f"0 0 3px {BG}"] * 4)
HOVER = "<b>%{customdata}</b><extra></extra>"


def _pick(cat):
    def pick(i: int) -> None:
        st.session_state["map_artist"] = int(cat.tracks.at[i, "artist_id"])
        st.session_state["q_map"] = ""
    return pick


def _reset() -> None:
    st.session_state["map_artist"] = None


def spread_labels(a, x0, x1, y0, y1, limit: int, gap_x: float, gap_y: float, first: tuple | None = None) -> list[int]:
    """Choisit les plus grands noms sans que deux étiquettes se touchent."""
    kept: list[int] = []
    inside = a[a["x"].between(x0, x1) & a["y"].between(y0, y1)].sort_values("reach", ascending=False)
    spots: list[tuple[float, float]] = []
    if first is not None:
        spots.append(((first[0] - x0) / (x1 - x0), (first[1] - y0) / (y1 - y0)))
    for i, x, y in zip(inside.index, (inside["x"] - x0) / (x1 - x0), (inside["y"] - y0) / (y1 - y0)):
        if 0.1 < x < 0.9 and all(abs(x - p) > gap_x or abs(y - q) > gap_y for p, q in spots):
            kept.append(i)
            spots.append((x, y))
            if len(kept) == limit:
                break
    return kept


def figure(cat, focus: int | None) -> go.Figure:
    a = cat.artists
    x0, x1, y0, y1 = -0.06, 1.06, -0.06, 1.06
    near: list[int] = []
    if focus is not None:
        me = a.loc[focus]
        near = a.index[a["artist_id"].isin(me["near"])].tolist()
        group = a.loc[[focus, *near]]
        half = float(np.clip(max(np.ptp(group["x"]), np.ptp(group["y"])) * .7, .02, .5))
        mid_x, mid_y = (group["x"].min() + group["x"].max()) / 2, (group["y"].min() + group["y"].max()) / 2
        x0, x1, y0, y1 = mid_x - half, mid_x + half, mid_y - half, mid_y + half
    size = (4 if focus is None else 6) + 16 * np.sqrt(a["reach"] / a["reach"].max())
    fig = go.Figure(go.Scatter(x=a["x"], y=a["y"], mode="markers", customdata=a["artist"].map(escape), hovertemplate=HOVER,
                               marker=dict(size=size, color="#8F83AD", opacity=.5, line=dict(width=0))))

    def names(index, color, weight=500):
        part = a.loc[index]
        fig.add_scatter(x=part["x"], y=part["y"], mode="markers+text", marker=dict(size=14, opacity=0), text=part["artist"].str.slice(0, 22).map(escape),
                        textposition="top center", textfont=dict(size=13, color=color, weight=weight, shadow=HALO), hoverinfo="skip")

    if focus is None:
        names(spread_labels(a, x0, x1, y0, y1, 22, .24, .05), INK)
    else:
        part = a.loc[near]
        fig.add_scatter(x=part["x"], y=part["y"], mode="markers", customdata=part["artist"].map(escape), hovertemplate=HOVER,
                        marker=dict(size=13, color=CORAL, line=dict(width=2, color=BG)))
        fig.add_scatter(x=[a.at[focus, "x"]], y=[a.at[focus, "y"]], mode="markers", customdata=[escape(a.at[focus, "artist"])],
                        hovertemplate=HOVER, marker=dict(size=19, color=AMBER, line=dict(width=2, color=BG)))
        names(spread_labels(part, x0, x1, y0, y1, 8, .28, .05, (a.at[focus, "x"], a.at[focus, "y"])), INK)
        names([focus], AMBER, 700)
    axis = dict(visible=False, fixedrange=True)
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      showlegend=False, dragmode=False, hovermode="closest", font=dict(family="Instrument Sans, sans-serif"),
                      hoverlabel=dict(bgcolor="#2B2440", font=dict(color=INK, size=15), bordercolor=MUTED),
                      xaxis=axis | dict(range=[x0, x1]), yaxis=axis | dict(range=[y0, y1]))
    return fig


def render(cat, index) -> None:
    st.header("La carte des artistes", anchor=False)
    st.write(f"Chaque point est l’un des {parts.number(len(cat.artists))} artistes les plus écoutés. Deux points proches "
             "partagent souvent les mêmes auditeurs. Touche un point pour voir son nom.")
    parts.picker(cat, index, "map", "Zoomer sur un artiste", "Daft Punk, Angèle, Nirvana…", _pick(cat))
    wanted = st.session_state.get("map_artist")
    spot = cat.artists.index[cat.artists["artist_id"] == wanted] if wanted is not None else []
    if wanted is not None and not len(spot):
        st.info("Cet artiste n’est pas assez écouté pour figurer sur la carte. Tu peux quand même partir de lui dans « Découvrir ».")
    focus = int(spot[0]) if len(spot) else None
    st.plotly_chart(figure(cat, focus), width="stretch", key="map", config={"displayModeBar": False, "scrollZoom": False})
    if focus is not None:
        me = cat.artists.loc[focus]
        close = cat.artists.set_index("artist_id")["artist"].reindex(me["near"]).dropna()
        st.markdown(f"**Les plus proches de {parts.plain(me['artist'])} :** {parts.plain(', '.join(close))}.")
        st.button("Revoir toute la carte", on_click=_reset, icon=":material/zoom_out_map:")
    st.caption("Une carte plate déforme forcément les distances : elle donne une impression d’ensemble, pas une mesure exacte. "
               "La liste des plus proches, elle, vient du calcul complet.")
