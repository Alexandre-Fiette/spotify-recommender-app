"""Carte : les artistes les plus écoutés, proches quand ils partagent leurs auditeurs."""
from __future__ import annotations

from html import escape

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from . import parts
from .style import BG, INK, MUTED

HALO = ", ".join([f"0 0 3px {BG}"] * 4)
HOVER = "<b>%{customdata}</b><extra></extra>"


def _pick(cat):
    def pick(i: int) -> None:
        st.session_state["map_artist"] = int(cat.tracks.at[i, "artist_id"])
        st.session_state["q_map"] = ""
    return pick


def _discover(cat, artist_id: int) -> None:
    """Ouvre « Découvrir » sur le titre le plus écouté de cet artiste."""
    best = int(cat.tracks.loc[cat.tracks["artist_id"] == artist_id, "users"].idxmax())
    st.session_state.update(seeds=[best], example=False, picked=None, page="Découvrir")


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
        if 0.14 < x < 0.86 and y < 0.93 and all(abs(x - p) > gap_x or abs(y - q) > gap_y for p, q in spots):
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
                               marker=dict(size=size, color=a["color"], opacity=.75 if focus is None else .35, line=dict(width=0))))

    def names(index, color, weight=500, dot=20):
        part = a.loc[index]
        fig.add_scatter(x=part["x"], y=part["y"], mode="markers+text", marker=dict(size=dot, opacity=0), text=part["artist"].str.slice(0, 22).map(escape),
                        textposition="top center", textfont=dict(size=13, color=color, weight=weight, shadow=HALO), hoverinfo="skip")

    if focus is None:
        names(spread_labels(a, x0, x1, y0, y1, 20, .26, .055), INK, dot=8)
    else:
        part = a.loc[near]
        fig.add_scatter(x=part["x"], y=part["y"], mode="markers", customdata=part["artist"].map(escape), hovertemplate=HOVER,
                        marker=dict(size=20, color=part["color"], line=dict(width=2, color=BG)))
        fig.add_scatter(x=[a.at[focus, "x"]], y=[a.at[focus, "y"]], mode="markers", customdata=[escape(a.at[focus, "artist"])],
                        hovertemplate=HOVER, marker=dict(size=34, color=INK, line=dict(width=5, color=a.at[focus, "color"])))
        names(spread_labels(part, x0, x1, y0, y1, 8, .28, .05, (a.at[focus, "x"], a.at[focus, "y"])), INK)
        names([focus], INK, 700, 36)
    axis = dict(visible=False, fixedrange=True)
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      showlegend=False, dragmode=False, hovermode="closest", font=dict(family="Instrument Sans, sans-serif"),
                      hoverlabel=dict(bgcolor="#2B2440", font=dict(color=INK, size=15), bordercolor=MUTED),
                      xaxis=axis | dict(range=[x0, x1]), yaxis=axis | dict(range=[y0, y1]))
    return fig


def _tap(cat) -> None:
    """Toucher un point recentre la carte sur cet artiste."""
    points = st.session_state["map"]["selection"]["points"]
    if points:
        row = cat.artists.index[(cat.artists["x"] == points[0]["x"]) & (cat.artists["y"] == points[0]["y"])]
        if len(row):
            st.session_state["map_artist"] = int(cat.artists.at[row[0], "artist_id"])


def render(cat, index) -> None:
    st.header("La carte des artistes", anchor=False)
    st.write("Plus deux artistes sont proches, plus ils ont le même public. **Touche un point.**")
    parts.picker(cat, index, "map", "Trouver un artiste", "Daft Punk, Angèle, Nirvana…", _pick(cat))
    wanted = st.session_state.get("map_artist")
    spot = cat.artists.index[cat.artists["artist_id"] == wanted] if wanted is not None else []
    if wanted is not None and not len(spot):
        st.info("Cet artiste n’est pas assez écouté pour être sur la carte.")
    focus = int(spot[0]) if len(spot) else None
    if focus is not None:
        me = cat.artists.loc[focus]
        close = cat.artists.set_index("artist_id")["artist"].reindex(me["near"]).dropna()
        st.markdown(f"Le public de **{parts.plain(me['artist'])}** écoute aussi {parts.plain(', '.join(close[:5]))}.")
        with st.container(horizontal=True, gap="small"):
            st.button("Partir de cet artiste", key="map_go", on_click=_discover, args=(cat, int(me["artist_id"])), icon=":material/alt_route:")
            st.button("Toute la carte", on_click=_reset, icon=":material/zoom_out_map:")
    st.plotly_chart(figure(cat, focus), width="stretch", key="map", config={"displayModeBar": False, "scrollZoom": False},
                    on_select=lambda: _tap(cat), selection_mode="points")
